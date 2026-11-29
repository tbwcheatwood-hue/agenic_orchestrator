"""AI Swarm Engine - Private Mesh Inference Fabric"""
__version__ = "1.0.0"
__author__ = "Principal Distributed AI Systems Engineer"

from .config import Config, NodeConfig, GPUConfig, get_config, set_config
from .router import Router, RoutingDecision, ModelInstance
from .swarm import SwarmEngine, SwarmDefinition, SwarmNode, Agent, run_swarm
from .monitor import TelemetryHUD, run_tui, run_web
from .telemetry import TelemetryAggregator, TelemetryCollector, NodeMetrics, GPUMetrics
from .shared_state import SharedState, Artifact, get_shared_state
from .circuit_breaker import CircuitBreaker, AgentState, get_circuit_breaker
from .mcp_router import MCPRouter, MCPTool, ToolCall, ToolResult, get_mcp_router

__all__ = [
    "Config",
    "NodeConfig",
    "GPUConfig",
    "get_config",
    "set_config",
    "Router",
    "RoutingDecision",
    "ModelInstance",
    "SwarmEngine",
    "SwarmDefinition",
    "SwarmNode",
    "Agent",
    "run_swarm",
    "TelemetryHUD",
    "run_tui",
    "run_web",
    "TelemetryAggregator",
    "TelemetryCollector",
    "NodeMetrics",
    "GPUMetrics",
    "SharedState",
    "Artifact",
    "get_shared_state",
    "CircuitBreaker",
    "AgentState",
    "get_circuit_breaker",
    "MCPRouter",
    "MCPTool",
    "ToolCall",
    "ToolResult",
    "get_mcp_router",
]