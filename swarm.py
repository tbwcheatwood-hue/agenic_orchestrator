"""Swarm Engine: DAG pipelines, Judge consensus, shared state, MCP integration."""
from __future__ import annotations

import asyncio
import logging
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, UTC
from enum import Enum
from pathlib import Path
from typing import Any

import yaml
from openai import AsyncOpenAI

from config import get_config, NodeConfig
from circuit_breaker import CircuitBreaker, get_circuit_breaker
from mcp_router import MCPRouter, ToolCall, get_mcp_router, close_mcp_router
from router import Router, get_telemetry
from shared_state import Artifact, SharedState, get_shared_state, close_shared_state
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
class JudgeVerdict:
    """Structured verdict from a judge."""
    judge_id: str
    verdict: str  # "PASS", "FAIL", "CONDITIONAL", "UNCERTAIN"
    confidence: float  # 0.0 - 1.0
    evidence: list[str] = field(default_factory=list)
    concerns: list[str] = field(default_factory=list)
    raw_output: str = ""
    
    def agrees_with(self, other: "JudgeVerdict") -> bool:
        """Check if this verdict agrees with another on the core verdict."""
        return self.verdict == other.verdict


@dataclass
class ConsensusResult:
    """Result of consensus evaluation."""
    reached: bool
    verdict: str | None  # The agreed verdict if reached
    agreement_ratio: float
    verdicts: list[JudgeVerdict]
    disagreements: list[dict] = field(default_factory=list)
    escalation_needed: bool = False


def parse_judge_output(output: str, judge_id: str) -> JudgeVerdict:
    """Parse a judge's output into a structured verdict."""
    # Try to extract structured verdict from output
    verdict = "UNCERTAIN"
    confidence = 0.5
    evidence = []
    concerns = []
    
    lines = output.strip().split("\n")
    for line in lines:
        line_lower = line.lower().strip()
        if line_lower.startswith("verdict:"):
            v = line.split(":", 1)[1].strip().upper()
            if v in ("PASS", "FAIL", "CONDITIONAL", "UNCERTAIN"):
                verdict = v
        elif line_lower.startswith("confidence:"):
            try:
                confidence = float(line.split(":", 1)[1].strip())
            except ValueError:
                pass
        elif line_lower.startswith("evidence:") or line_lower.startswith("- "):
            evidence.append(line.strip("- ").strip())
        elif line_lower.startswith("concern:") or "concern" in line_lower:
            concerns.append(line.strip())
    
    # If no structured verdict found, infer from content
    if verdict == "UNCERTAIN":
        output_lower = output.lower()
        if any(w in output_lower for w in ["pass", "approved", "looks good", "correct"]):
            verdict = "PASS"
            confidence = 0.6
        elif any(w in output_lower for w in ["fail", "reject", "incorrect", "error", "vulnerability"]):
            verdict = "FAIL"
            confidence = 0.6
        elif any(w in output_lower for w in ["conditional", "with changes", "needs"]):
            verdict = "CONDITIONAL"
            confidence = 0.5
    
    return JudgeVerdict(
        judge_id=judge_id,
        verdict=verdict,
        confidence=confidence,
        evidence=evidence,
        concerns=concerns,
        raw_output=output,
    )


def evaluate_consensus(verdicts: list[JudgeVerdict], min_agreement: int) -> ConsensusResult:
    """Evaluate consensus among judge verdicts."""
    if not verdicts:
        return ConsensusResult(
            reached=False,
            verdict=None,
            agreement_ratio=0.0,
            verdicts=verdicts,
            escalation_needed=True,
        )
    
    # Count agreements by verdict type
    verdict_counts: dict[str, int] = defaultdict(int)
    for v in verdicts:
        verdict_counts[v.verdict] += 1
    
    # Find majority verdict
    majority_verdict = max(verdict_counts, key=verdict_counts.get)
    majority_count = verdict_counts[majority_verdict]
    agreement_ratio = majority_count / len(verdicts)
    
    # Check if we have enough agreement
    reached = majority_count >= min_agreement and agreement_ratio >= 0.5
    
    # Detect disagreements
    disagreements = []
    for v in verdicts:
        if v.verdict != majority_verdict:
            disagreements.append({
                "judge_id": v.judge_id,
                "verdict": v.verdict,
                "confidence": v.confidence,
                "concerns": v.concerns,
            })
    
    return ConsensusResult(
        reached=reached,
        verdict=majority_verdict if reached else None,
        agreement_ratio=agreement_ratio,
        verdicts=verdicts,
        disagreements=disagreements,
        escalation_needed=not reached or len(disagreements) > 0,
    )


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
        # Create a fresh copy of the node for this execution to isolate mutable state
        self.node = SwarmNode(
            id=node.id,
            agent=node.agent,
            model=node.model,
            system_prompt=node.system_prompt,
            prompt_template=node.prompt_template,
            depends_on=node.depends_on.copy(),
            output_key=node.output_key,
            node_preference=node.node_preference,
            tools=node.tools.copy(),
            temperature=node.temperature,
            max_tokens=node.max_tokens,
        )
        self.router = router
        self.shared_state = shared_state
        self.mcp_router = mcp_router
        self.circuit_breaker = circuit_breaker
        self.telemetry = telemetry
        self.agent_id = f"{self.node.id}-{uuid.uuid4().hex[:8]}"
        self._cb_state = circuit_breaker.register_agent(
            self.agent_id, self.node.model, "", ""
        )

    async def execute(
        self,
        input_data: dict,
        context: dict[str, Any],
    ) -> tuple[Any, str | None]:
        """Execute agent, return (result, artifact_id)."""
        self._cb_state.started_at = datetime.now(UTC).timestamp()
        self.node.status = NodeStatus.RUNNING
        self.node.started_at = datetime.now(UTC)

        # Resolve prompt template
        prompt = self._render_template(self.node.prompt_template, input_data, context)

        messages = []
        if self.node.system_prompt:
            messages.append({"role": "system", "content": self.node.system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Execute with circuit breaker monitoring
        try:
            # Route request ONCE - pass decision to execute_chat_completion to avoid double routing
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

            # Execute chat completion with pre-made routing decision (single routing)
            response = await self.router.execute_chat_completion(
                self.node.model,
                messages,
                routing_decision=decision,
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
            self.node.completed_at = datetime.now(UTC)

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
        # Block prototype pollution vectors
        BLOCKED_KEYS = {
            "__proto__", "constructor", "prototype",
            "__defineGetter__", "__defineSetter__",
            "__lookupGetter__", "__lookupSetter__",
        }
        # Sort keys by length descending to avoid partial replacement
        for key in sorted(all_vars.keys(), key=len, reverse=True):
            if key in BLOCKED_KEYS:
                continue
            value = all_vars[key]
            if isinstance(value, (dict, list)):
                import json
                value = json.dumps(value, indent=2)
            # Escape braces in values to prevent nested template injection
            safe_value = str(value).replace("{", "{{").replace("}", "}}")
            result = result.replace(f"{{{{{key}}}}}", safe_value)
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
        execution.started_at = datetime.now(UTC)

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
            execution.completed_at = datetime.now(UTC)
            # Save final checkpoint
            await self._save_checkpoint(execution)

        return execution

    async def _save_checkpoint(self, execution: SwarmExecution):
        """Save execution checkpoint to shared state."""
        if not self.shared_state:
            return
        try:
            await self.shared_state.put(
                key=f"checkpoint:{execution.execution_id}",
                value={
                    "execution_id": execution.execution_id,
                    "swarm_name": execution.swarm.name,
                    "status": execution.status.value,
                    "node_results": execution.node_results,
                    "completed_nodes": [
                        n.id for n in execution.swarm.nodes 
                        if n.status == NodeStatus.COMPLETED
                    ],
                    "input_data": execution.input_data,
                    "error": execution.error,
                },
                artifact_type="checkpoint",
                tags=["checkpoint", execution.swarm.name],
            )
        except Exception as e:
            logger.warning(f"Failed to save checkpoint: {e}")

    async def _run_dag(self, execution: SwarmExecution, checkpoint_interval: int = 3):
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
                # Build context from completed nodes using output_key where available
                context = {}
                for dep_id in completed:
                    dep_node = node_map[dep_id]
                    key = dep_node.output_key or dep_id
                    context[key] = execution.node_results.get(key)
                tasks.append(agent.execute(execution.input_data, context))

            results = await asyncio.gather(*tasks, return_exceptions=True)

            for node, result in zip(ready, results):
                pending.remove(node.id)
                if isinstance(result, Exception):
                    node.status = NodeStatus.FAILED
                    node.error = str(result)
                    execution.node_results[node.id] = None
                    # Also store under output_key if different
                    if node.output_key and node.output_key != node.id:
                        execution.node_results[node.output_key] = None
                    raise RuntimeError(f"Node {node.id} failed: {result}")
                else:
                    node_result, artifact_id = result
                    execution.node_results[node.id] = node_result
                    # Also store under output_key if different for template resolution
                    if node.output_key and node.output_key != node.id:
                        execution.node_results[node.output_key] = node_result
                    if artifact_id:
                        execution.artifacts[node.id] = artifact_id
                    completed.add(node.id)

            # Save checkpoint after each wave of completed nodes
            if len(completed) % checkpoint_interval == 0:
                await self._save_checkpoint(execution)

        # Set final output
        if swarm.output:
            # Format: "node_id.key" or just "node_id" or "output_key"
            if "." in swarm.output:
                node_id, key = swarm.output.split(".", 1)
                execution.node_results["output"] = execution.node_results.get(node_id)
            else:
                execution.node_results["output"] = execution.node_results.get(swarm.output)

    async def _run_judge(self, execution: SwarmExecution):
        """Execute Judge consensus mode with structured verdicts."""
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

        # Collect judge outputs and parse into structured verdicts
        judge_outputs = {}
        verdicts = []
        for j, result in zip(judge.judges, judge_results):
            if isinstance(result, Exception):
                logger.warning(f"Judge {j.id} failed: {result}")
                judge_outputs[j.id] = f"ERROR: {result}"
                verdicts.append(JudgeVerdict(
                    judge_id=j.id,
                    verdict="ERROR",
                    confidence=0.0,
                    concerns=[str(result)],
                    raw_output=f"ERROR: {result}",
                ))
            else:
                output, _ = result
                judge_outputs[j.id] = output or "NO OUTPUT"
                execution.node_results[j.id] = output
                # Parse into structured verdict
                verdict = parse_judge_output(output, j.id)
                verdicts.append(verdict)

        # Phase 2: Evaluate genuine consensus
        consensus_config = judge.consensus
        min_agreement = consensus_config.get("min_agreement", 2)
        divergence_action = consensus_config.get("divergence_action", "escalate")

        consensus = evaluate_consensus(verdicts, min_agreement)
        execution.node_results["consensus"] = {
            "reached": consensus.reached,
            "verdict": consensus.verdict,
            "agreement_ratio": consensus.agreement_ratio,
            "disagreements": consensus.disagreements,
            "escalation_needed": consensus.escalation_needed,
        }

        if not consensus.reached:
            logger.warning(f"Consensus not reached: {consensus.agreement_ratio:.0%} agreement, "
                          f"verdict={consensus.verdict}, escalation={consensus.escalation_needed}")
            if divergence_action == "escalate":
                # Could escalate to human or larger model
                execution.node_results["consensus"]["action"] = "escalated"
            elif divergence_action == "abort":
                execution.node_results["output"] = f"CONSENSUS FAILED: {len(verdicts)} judges, " \
                    f"agreement={consensus.agreement_ratio:.0%}, disagreements={len(consensus.disagreements)}"
                execution.status = NodeStatus.FAILED
                return

        # Phase 3: Run synthesizer with consensus context
        synth = judge.synthesizer
        # Build synthesis prompt with all judge outputs
        synth_prompt = judge.prompt_template
        for j_id, output in judge_outputs.items():
            synth_prompt = synth_prompt.replace(f"{{{{{j_id}}}}}", output)

        # Add consensus info to synthesis context
        synth_context = {
            "judge_outputs": judge_outputs,
            "consensus": execution.node_results["consensus"],
            "verdicts": [{"judge_id": v.judge_id, "verdict": v.verdict, "confidence": v.confidence, 
                         "evidence": v.evidence, "concerns": v.concerns} for v in verdicts],
        }

        # Create a fresh synthesizer node with the rendered prompt (fixes synth.node bug)
        synth_node = SwarmNode(
            id=synth.id,
            agent=synth.agent,
            model=synth.model,
            system_prompt=synth.system_prompt,
            prompt_template=synth_prompt,
            node_preference=synth.node_preference,
            tools=synth.tools,
            temperature=synth.temperature,
            max_tokens=synth.max_tokens,
        )
        synth_agent = Agent(
            node=synth_node,
            router=self.router,
            shared_state=self.shared_state,
            mcp_router=self.mcp_router,
            circuit_breaker=self.circuit_breaker,
            telemetry=self.telemetry,
        )

        synth_result, artifact_id = await synth_agent.execute(
            execution.input_data,
            synth_context,
        )

        execution.node_results["synthesis"] = synth_result
        if artifact_id:
            execution.artifacts["synthesis"] = artifact_id

        # Set final output
        if swarm.output:
            execution.node_results["output"] = synth_result


    async def resume_from_checkpoint(self, execution_id: str) -> SwarmExecution | None:
        """Resume a swarm execution from a checkpoint."""
        if not self.shared_state:
            return None
        try:
            artifact = await self.shared_state.get_latest_by_key(f"checkpoint:{execution_id}")
            if not artifact:
                logger.warning(f"No checkpoint found for execution {execution_id}")
                return None
            
            checkpoint = artifact.value
            swarm = self.get_swarm(checkpoint["swarm_name"])
            if not swarm:
                logger.error(f"Swarm {checkpoint['swarm_name']} not found")
                return None
            
            execution = SwarmExecution(
                swarm=swarm,
                input_data=checkpoint.get("input_data", {}),
            )
            execution.execution_id = execution_id
            execution.node_results = checkpoint.get("node_results", {})
            execution.status = NodeStatus(checkpoint.get("status", "running"))
            execution.error = checkpoint.get("error")
            
            # Restore node statuses
            completed_node_ids = checkpoint.get("completed_nodes", [])
            for node in swarm.nodes:
                if node.id in completed_node_ids:
                    node.status = NodeStatus.COMPLETED
                elif execution.node_results.get(node.id) is not None:
                    node.status = NodeStatus.COMPLETED
            
            logger.info(f"Resumed execution {execution_id} from checkpoint")
            return execution
        except Exception as e:
            logger.error(f"Failed to resume from checkpoint: {e}")
            return None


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