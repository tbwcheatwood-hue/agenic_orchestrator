"""Swarm Engine: DAG pipelines, Judge consensus, shared state, MCP integration."""
from __future__ import annotations

import asyncio
import logging
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from openai import AsyncOpenAI

from config import get_config, NodeConfig
from circuit_breaker import CircuitBreaker, get_circuit_breaker
from mcp_router import MCPRouter, ToolCall, get_mcp_router
from router import Router, get_telemetry
from shared_state import Artifact, SharedState, get_shared_state
from telemetry import TelemetryAggregator

logger = logging.getLogger(__name__)


class SwarmType(str, Enum):
    DAG = "dag"
    JUDGE = "judge"


class NodeStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class SwarmNode:
    id: str
    agent: str
    model: str
    system_prompt: str | None = None
    prompt_template: str = "{{input}}"
    depends_on: list[str] = field(default_factory=list)
    output_key: str | None = None
    node_preference: str | None = None  # Preferred worker node
    tools: list[str] = field(default_factory=list)
    temperature: float = 0.7
    max_tokens: int | None = None
    status: NodeStatus = NodeStatus.PENDING
    result: Any = None
    error: str | None = None
    artifact_id: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None


@dataclass
class JudgeConfig:
    judges: list[SwarmNode]
    synthesizer: SwarmNode
    consensus: dict = field(default_factory=dict)
    prompt_template: str = "{{user_prompt}}"


@dataclass
class SwarmDefinition:
    name: str
    description: str
    type: SwarmType
    nodes: list[SwarmNode] = field(default_factory=list)
    judge: JudgeConfig | None = None
    entry_point: str | None = None
    output: str | None = None  # e.g. "synthesizer.final_review"


@dataclass
class SwarmExecution:
    swarm: SwarmDefinition
    execution_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    input_data: dict = field(default_factory=dict)
    node_results: dict[str, Any] = field(default_factory=dict)
    artifacts: dict[str, Artifact] = field(default_factory=dict)
    status: NodeStatus = NodeStatus.PENDING
    started_at: datetime | None = None
    completed_at: datetime | None = None
    error: str | None = None


class Agent:
    """Individual agent that executes on a specific model via the router."""

    def __init__(
        self,
        node: SwarmNode,
        router: Router,
        shared_state: SharedState,
        mcp_router: MCPRouter,
        circuit_breaker: CircuitBreaker,
        telemetry: TelemetryAggregator,
    ):
        self.node = node
        self.router = router
        self.shared_state = shared_state
        self.mcp_router = mcp_router
        self.circuit_breaker = circuit_breaker
        self.telemetry = telemetry
        self.agent_id = f"{node.id}-{uuid.uuid4().hex[:8]}"
        self._cb_state = circuit_breaker.register_agent(
            self.agent_id, node.model, "", ""
        )

    async def execute(
        self,
        input_data: dict,
        context: dict[str, Any],
    ) -> tuple[Any, str | None]:
        """Execute agent, return (result, artifact_id)."""
        self._cb_state.started_at = datetime.utcnow().timestamp()
        self.node.status = NodeStatus.RUNNING
        self.node.started_at = datetime.utcnow()

        # Resolve prompt template
        prompt = self._render_template(self.node.prompt_template, input_data, context)

        messages = []
        if self.node.system_prompt:
            messages.append({"role": "system", "content": self.node.system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Execute with circuit breaker monitoring
        try:
            # Route request
            decision = await self.router.route_request(
                self.node.model,
                prefer_node=self.node.node_preference,
            )
            self._cb_state.node_id = decision.node_id
            self._cb_state.gpu_id = decision.gpu_id

            # Get GPU metrics for thermal/power checks
            metrics = self.telemetry.get_metrics(decision.node_id)
            gpu_metrics = metrics.gpus.get(decision.gpu_id) if metrics else None
            gpu_temp = gpu_metrics.temperature_c if gpu_metrics else None
            gpu_power = gpu_metrics.power_watts if gpu_metrics else None

            # Execute chat completion
            response = await self.router.execute_chat_completion(
                self.node.model,
                messages,
                temperature=self.node.temperature,
                max_tokens=self.node.max_tokens,
            )

            result = response["choices"][0]["message"]["content"]
            token_count = response.get("usage", {}).get("total_tokens", 0)

            # Check circuit breakers
            should_continue, reason = self.circuit_breaker.check_and_record(
                self.agent_id,
                result,
                token_count,
                gpu_temp,
                gpu_power,
            )

            if not should_continue:
                self.node.status = NodeStatus.FAILED
                self.node.error = f"Circuit breaker: {reason}"
                return None, None

            # Execute tools if any
            if self.node.tools:
                tool_results = await self._execute_tools(result, context)
                result = self._merge_tool_results(result, tool_results)

            # Store result as artifact
            artifact = await self.shared_state.put(
                key=self.node.output_key or self.node.id,
                value=result,
                artifact_type="text",
                metadata={
                    "agent": self.node.agent,
                    "model": self.node.model,
                    "node": decision.node_id,
                    "gpu": decision.gpu_id,
                    "tokens": token_count,
                },
                tags=[self.node.agent, "swarm-result"],
            )
            self.node.artifact_id = artifact.id
            self.node.result = result
            self.node.status = NodeStatus.COMPLETED
            self.node.completed_at = datetime.utcnow()

            return result, artifact.id

        except Exception as e:
            logger.error(f"Agent {self.node.id} failed: {e}")
            self.node.status = NodeStatus.FAILED
            self.node.error = str(e)
            return None, None

    def _render_template(self, template: str, input_data: dict, context: dict) -> str:
        """Simple template rendering with {{key}} substitution."""
        result = template
        all_vars = {**input_data, **context}
        for key, value in all_vars.items():
            if isinstance(value, (dict, list)):
                import json
                value = json.dumps(value, indent=2)
            result = result.replace(f"{{{{{key}}}}}", str(value))
        return result

    async def _execute_tools(self, prompt_result: str, context: dict) -> list[Any]:
        """Execute MCP tools based on agent's tool list."""
        calls = []
        for tool_name in self.node.tools:
            # In production, agent would specify tool args via structured output
            # For now, pass the result as context
            calls.append(ToolCall(
                tool=tool_name,
                arguments={"input": prompt_result, "context": context},
            ))

        if calls:
            return await self.mcp_router.execute_batch(calls)
        return []

    def _merge_tool_results(self, original: str, tool_results: list[Any]) -> str:
        """Merge tool results into agent output."""
        merged = [original]
        for r in tool_results:
            if r.success:
                merged.append(f"\n--- Tool {r.call_id} result ---\n{r.result}")
            else:
                merged.append(f"\n--- Tool {r.call_id} ERROR ---\n{r.error}")
        return "\n".join(merged)


class SwarmEngine:
    """Main swarm orchestration engine."""

    def __init__(self):
        self.config = get_config()
        self.router: Router | None = None
        self.shared_state: SharedState | None = None
        self.mcp_router: MCPRouter | None = None
        self.circuit_breaker: CircuitBreaker | None = None
        self.telemetry: TelemetryAggregator | None = None
        self._swarms: dict[str, SwarmDefinition] = {}

    async def initialize(self):
        self.router = Router()
        await self.router.start()

        self.shared_state = await get_shared_state()
        self.mcp_router = get_mcp_router()
        self.circuit_breaker = get_circuit_breaker()
        self.telemetry = await get_telemetry()

        # Load swarm definitions
        await self._load_swarms()

    async def close(self):
        if self.router:
            await self.router.stop()
        if self.shared_state:
            await close_shared_state()
        if self.mcp_router:
            await close_mcp_router()

    async def _load_swarms(self):
        swarm_dir = Path("config/swarms")
        if not swarm_dir.exists():
            return

        for yaml_file in swarm_dir.glob("*.yaml"):
            try:
                with open(yaml_file) as f:
                    data = yaml.safe_load(f)

                swarm = self._parse_swarm(data)
                self._swarms[swarm.name] = swarm
                logger.info(f"Loaded swarm: {swarm.name} ({swarm.type.value})")
            except Exception as e:
                logger.error(f"Failed to load swarm {yaml_file}: {e}")

    def _load_swarms_sync(self):
        """Synchronous version for CLI list command."""
        import yaml
        from pathlib import Path
        swarm_dir = Path("config/swarms")
        if not swarm_dir.exists():
            return

        for yaml_file in swarm_dir.glob("*.yaml"):
            try:
                with open(yaml_file) as f:
                    data = yaml.safe_load(f)

                swarm = self._parse_swarm(data)
                self._swarms[swarm.name] = swarm
            except Exception as e:
                logger.error(f"Failed to load swarm {yaml_file}: {e}")

    def _parse_swarm(self, data: dict) -> SwarmDefinition:
        swarm_type = SwarmType(data.get("type", "dag"))

        nodes = []
        for n in data.get("nodes", []):
            nodes.append(SwarmNode(
                id=n["id"],
                agent=n["agent"],
                model=n["model"],
                system_prompt=n.get("system_prompt"),
                prompt_template=n.get("prompt_template", "{{input}}"),
                depends_on=n.get("depends_on", []),
                output_key=n.get("output_key"),
                node_preference=n.get("node_preference"),
                tools=n.get("tools", []),
                temperature=n.get("temperature", 0.7),
                max_tokens=n.get("max_tokens"),
            ))

        judge = None
        if swarm_type == SwarmType.JUDGE:
            judge_data = data.get("judge", {})
            judges = []
            for j in judge_data.get("judges", []):
                judges.append(SwarmNode(
                    id=j["id"],
                    agent=j["agent"],
                    model=j["model"],
                    system_prompt=j.get("system_prompt"),
                    prompt_template=judge_data.get("prompt_template", "{{user_prompt}}"),
                    node_preference=j.get("node_preference"),
                ))
            synth_data = judge_data.get("synthesizer", {})
            synthesizer = SwarmNode(
                id=synth_data.get("id", "synthesizer"),
                agent=synth_data.get("agent", "synthesizer"),
                model=synth_data.get("model"),
                system_prompt=synth_data.get("system_prompt"),
                prompt_template=synth_data.get("prompt_template", "Merge reviews: {{judge1}}\n{{judge2}}\n{{judge3}}"),
            )
            judge = JudgeConfig(
                judges=judges,
                synthesizer=synthesizer,
                consensus=judge_data.get("consensus", {}),
                prompt_template=judge_data.get("prompt_template", "{{user_prompt}}"),
            )

        return SwarmDefinition(
            name=data["name"],
            description=data.get("description", ""),
            type=swarm_type,
            nodes=nodes,
            judge=judge,
            entry_point=data.get("entry_point"),
            output=data.get("output"),
        )

    def get_swarm(self, name: str) -> SwarmDefinition | None:
        return self._swarms.get(name)

    def list_swarms(self) -> list[SwarmDefinition]:
        return list(self._swarms.values())

    async def run(
        self,
        swarm_name: str,
        input_data: dict | None = None,
        prompt: str | None = None,
    ) -> SwarmExecution:
        """Execute a swarm."""
        swarm = self.get_swarm(swarm_name)
        if not swarm:
            raise ValueError(f"Swarm not found: {swarm_name}")

        execution = SwarmExecution(
            swarm=swarm,
            input_data=input_data or {},
        )
        if prompt:
            execution.input_data["user_prompt"] = prompt
            execution.input_data["input"] = prompt

        execution.status = NodeStatus.RUNNING
        execution.started_at = datetime.utcnow()

        try:
            if swarm.type == SwarmType.DAG:
                await self._run_dag(execution)
            elif swarm.type == SwarmType.JUDGE:
                await self._run_judge(execution)

            execution.status = NodeStatus.COMPLETED
        except Exception as e:
            logger.error(f"Swarm {swarm_name} failed: {e}")
            execution.status = NodeStatus.FAILED
            execution.error = str(e)
        finally:
            execution.completed_at = datetime.utcnow()

        return execution

    async def _run_dag(self, execution: SwarmExecution):
        """Execute DAG pipeline with dependency resolution."""
        swarm = execution.swarm
        completed: set[str] = set()
        node_map = {n.id: n for n in swarm.nodes}

        # Topological sort with parallel execution where possible
        pending = {n.id for n in swarm.nodes}

        while pending:
            # Find nodes whose dependencies are satisfied
            ready = [
                n for n in swarm.nodes
                if n.id in pending and all(d in completed for d in n.depends_on)
            ]

            if not ready:
                # Circular dependency or missing dependency
                raise RuntimeError("DAG deadlock: no ready nodes but pending remains")

            # Execute ready nodes in parallel
            tasks = []
            for node in ready:
                agent = Agent(
                    node=node,
                    router=self.router,
                    shared_state=self.shared_state,
                    mcp_router=self.mcp_router,
                    circuit_breaker=self.circuit_breaker,
                    telemetry=self.telemetry,
                )
                # Build context from completed nodes
                context = {k: execution.node_results[k] for k in completed}
                tasks.append(agent.execute(execution.input_data, context))

            results = await asyncio.gather(*tasks, return_exceptions=True)

            for node, result in zip(ready, results):
                pending.remove(node.id)
                if isinstance(result, Exception):
                    node.status = NodeStatus.FAILED
                    node.error = str(result)
                    execution.node_results[node.id] = None
                    raise RuntimeError(f"Node {node.id} failed: {result}")
                else:
                    node_result, artifact_id = result
                    execution.node_results[node.id] = node_result
                    if artifact_id:
                        execution.artifacts[node.id] = artifact_id
                    completed.add(node.id)

        # Set final output
        if swarm.output:
            # Format: "node_id.key" or just "node_id"
            if "." in swarm.output:
                node_id, key = swarm.output.split(".", 1)
                execution.node_results["output"] = execution.node_results.get(node_id)
            else:
                execution.node_results["output"] = execution.node_results.get(swarm.output)

    async def _run_judge(self, execution: SwarmExecution):
        """Execute Judge consensus mode."""
        swarm = execution.swarm
        judge = swarm.judge
        if not judge:
            raise ValueError("Judge config required for judge mode")

        # Phase 1: Run all judges in parallel
        judge_tasks = []
        for j in judge.judges:
            agent = Agent(
                node=j,
                router=self.router,
                shared_state=self.shared_state,
                mcp_router=self.mcp_router,
                circuit_breaker=self.circuit_breaker,
                telemetry=self.telemetry,
            )
            context = {"user_prompt": execution.input_data.get("user_prompt", "")}
            judge_tasks.append(agent.execute(execution.input_data, context))

        judge_results = await asyncio.gather(*judge_tasks, return_exceptions=True)

        # Collect judge outputs
        judge_outputs = {}
        for j, result in zip(judge.judges, judge_results):
            if isinstance(result, Exception):
                logger.warning(f"Judge {j.id} failed: {result}")
                judge_outputs[j.id] = f"ERROR: {result}"
            else:
                output, _ = result
                judge_outputs[j.id] = output or "NO OUTPUT"
                execution.node_results[j.id] = output

        # Phase 2: Check consensus
        consensus_config = judge.consensus
        min_agreement = consensus_config.get("min_agreement", 2)
        divergence_action = consensus_config.get("divergence_action", "escalate")

        # Simple consensus: check if at least min_agreement judges produced non-error output
        valid_outputs = [o for o in judge_outputs.values() if not o.startswith("ERROR:")]

        if len(valid_outputs) < min_agreement:
            if divergence_action == "escalate":
                # Could escalate to human or larger model
                logger.warning(f"Consensus not reached: {len(valid_outputs)}/{min_agreement}")
            # Continue with synthesis anyway

        # Phase 3: Run synthesizer
        synth = judge.synthesizer
        # Build synthesis prompt with all judge outputs
        synth_prompt = judge.prompt_template
        for j_id, output in judge_outputs.items():
            synth_prompt = synth_prompt.replace(f"{{{{{j_id}}}}}", output)

        synth.node.prompt_template = synth_prompt
        synth_agent = Agent(
            node=synth,
            router=self.router,
            shared_state=self.shared_state,
            mcp_router=self.mcp_router,
            circuit_breaker=self.circuit_breaker,
            telemetry=self.telemetry,
        )

        synth_result, artifact_id = await synth_agent.execute(
            execution.input_data,
            {"judge_outputs": judge_outputs},
        )

        execution.node_results["synthesis"] = synth_result
        if artifact_id:
            execution.artifacts["synthesis"] = artifact_id

        # Set final output
        if swarm.output:
            execution.node_results["output"] = synth_result


# Global engine instance
_engine: SwarmEngine | None = None


async def get_engine() -> SwarmEngine:
    global _engine
    if _engine is None:
        _engine = SwarmEngine()
        await _engine.initialize()
    return _engine


async def close_engine():
    global _engine
    if _engine:
        await _engine.close()
        _engine = None


# CLI
async def run_swarm(swarm_name: str, input_data: dict | None = None, prompt: str | None = None):
    engine = await get_engine()
    execution = await engine.run(swarm_name, input_data, prompt)

    print(f"\n=== Swarm Execution: {execution.execution_id} ===")
    print(f"Status: {execution.status.value}")
    print(f"Duration: {(execution.completed_at - execution.started_at).total_seconds():.1f}s")

    if execution.error:
        print(f"Error: {execution.error}")

    if execution.node_results.get("output"):
        print(f"\n--- OUTPUT ---\n{execution.node_results['output']}")

    return execution


async def repl():
    """Interactive REPL for swarm testing."""
    engine = await get_engine()
    print("AI Swarm REPL (type 'exit' to quit)")
    print(f"Available swarms: {[s.name for s in engine.list_swarms()]}")

    while True:
        try:
            swarm_name = input("\nSwarm> ").strip()
            if swarm_name.lower() in ("exit", "quit"):
                break
            if not swarm_name:
                continue

            prompt = input("Prompt> ").strip()
            if not prompt:
                continue

            await run_swarm(swarm_name, prompt=prompt)

        except KeyboardInterrupt:
            break
        except EOFError:
            break
        except Exception as e:
            print(f"Error: {e}")

    print("Goodbye!")


if __name__ == "__main__":
    import sys
    import argparse

    parser = argparse.ArgumentParser(description="AI Swarm Engine")
    subparsers = parser.add_subparsers(dest="command", help="Commands")

    # run command
    run_parser = subparsers.add_parser("run", help="Run a swarm")
    run_parser.add_argument("--swarm", required=True, help="Swarm name or path to YAML")
    run_parser.add_argument("--prompt", required=True, help="Input prompt")

    # repl command
    subparsers.add_parser("repl", help="Interactive REPL")

    # list command
    subparsers.add_parser("list", help="List available swarms")

    args = parser.parse_args()

    if args.command == "repl":
        asyncio.run(repl())
    elif args.command == "run":
        asyncio.run(run_swarm(args.swarm, prompt=args.prompt))
    elif args.command == "list":
        engine = SwarmEngine()
        engine._load_swarms_sync()
        for name, swarm in engine._swarms.items():
            print(f"  {name} ({swarm.type.value}): {swarm.description}")
    else:
        parser.print_help()