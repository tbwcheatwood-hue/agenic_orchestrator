"""Distributed MCP (Model Context Protocol) router for tool execution across mesh nodes."""
from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, UTC
from enum import Enum
from typing import Any

import httpx
from pydantic import BaseModel

from config import get_config, NodeConfig

logger = logging.getLogger(__name__)


class ToolType(str, Enum):
    FILESYSTEM = "filesystem"
    GIT = "git"
    BASH = "bash"
    SQLITE = "sqlite"
    HTTP = "http"
    PYTHON = "python"


class ToolCall(BaseModel):
    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    tool: str
    arguments: dict[str, Any]
    target_node: str | None = None  # None = auto-select
    timeout_sec: int = 30


class ToolResult(BaseModel):
    call_id: str
    success: bool
    result: Any = None
    error: str | None = None
    execution_time_ms: float
    executed_on: str  # node_id


@dataclass
class MCPTool:
    name: str
    type: ToolType
    description: str
    parameters: dict  # JSON schema
    node_id: str  # Which node hosts this tool
    enabled: bool = True


class MCPRouter:
    """Routes MCP tool calls to appropriate nodes in the mesh."""

    def __init__(self):
        self.config = get_config()
        self._tools: dict[str, MCPTool] = {}
        self._clients: dict[str, httpx.AsyncClient] = {}
        self._tool_index: dict[str, list[MCPTool]] = {}  # tool_name -> [tools]

    def register_tool(self, tool: MCPTool):
        self._tools[f"{tool.node_id}:{tool.name}"] = tool
        if tool.name not in self._tool_index:
            self._tool_index[tool.name] = []
        self._tool_index[tool.name].append(tool)
        logger.info(f"Registered MCP tool: {tool.name} on {tool.node_id}")

    def discover_tools(self, node: NodeConfig) -> list[MCPTool]:
        """Query a node's MCP server for available tools."""
        # This would call the MCP server's /tools endpoint
        # For now, return predefined tools based on node labels
        tools = []
        if "filesystem" in self._get_allowed_tools(node):
            tools.append(MCPTool(
                name="read_file",
                type=ToolType.FILESYSTEM,
                description="Read a file from the node's filesystem",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "encoding": {"type": "string", "default": "utf-8"},
                    },
                    "required": ["path"],
                },
                node_id=node.id,
            ))
            tools.append(MCPTool(
                name="write_file",
                type=ToolType.FILESYSTEM,
                description="Write a file to the node's filesystem",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                        "content": {"type": "string"},
                        "mode": {"type": "string", "default": "w"},
                    },
                    "required": ["path", "content"],
                },
                node_id=node.id,
            ))
            tools.append(MCPTool(
                name="list_dir",
                type=ToolType.FILESYSTEM,
                description="List directory contents",
                parameters={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string"},
                    },
                    "required": ["path"],
                },
                node_id=node.id,
            ))

        if "git" in self._get_allowed_tools(node):
            tools.append(MCPTool(
                name="git_status",
                type=ToolType.GIT,
                description="Get git status",
                parameters={"type": "object", "properties": {"repo_path": {"type": "string"}}},
                node_id=node.id,
            ))
            tools.append(MCPTool(
                name="git_diff",
                type=ToolType.GIT,
                description="Get git diff",
                parameters={
                    "type": "object",
                    "properties": {
                        "repo_path": {"type": "string"},
                        "staged": {"type": "boolean", "default": False},
                    },
                    "required": ["repo_path"],
                },
                node_id=node.id,
            ))
            tools.append(MCPTool(
                name="git_log",
                type=ToolType.GIT,
                description="Get git log",
                parameters={
                    "type": "object",
                    "properties": {
                        "repo_path": {"type": "string"},
                        "limit": {"type": "integer", "default": 10},
                    },
                    "required": ["repo_path"],
                },
                node_id=node.id,
            ))

        if "bash" in self._get_allowed_tools(node):
            tools.append(MCPTool(
                name="execute_bash",
                type=ToolType.BASH,
                description="Execute a bash command",
                parameters={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "cwd": {"type": "string"},
                        "timeout_sec": {"type": "integer", "default": 60},
                    },
                    "required": ["command"],
                },
                node_id=node.id,
            ))

        if "sqlite" in self._get_allowed_tools(node):
            tools.append(MCPTool(
                name="sqlite_query",
                type=ToolType.SQLITE,
                description="Execute SQLite query",
                parameters={
                    "type": "object",
                    "properties": {
                        "db_path": {"type": "string"},
                        "query": {"type": "string"},
                        "params": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["db_path", "query"],
                },
                node_id=node.id,
            ))

        for tool in tools:
            self.register_tool(tool)
        return tools

    def _get_allowed_tools(self, node: NodeConfig) -> list[str]:
        # In production, this would come from node config or MCP server
        return ["filesystem", "git", "bash", "sqlite"]

    def _get_client(self, node: NodeConfig) -> httpx.AsyncClient:
        if node.id not in self._clients:
            headers = {}
            # Add MCP API key if configured
            import os
            mcp_api_key = os.environ.get("MCP_API_KEY")
            if mcp_api_key:
                headers["X-API-Key"] = mcp_api_key
            self._clients[node.id] = httpx.AsyncClient(
                base_url=node.mcp_url,
                timeout=60.0,
                headers=headers,
            )
        return self._clients[node.id]

    async def execute(self, call: ToolCall) -> ToolResult:
        """Execute a tool call, routing to appropriate node."""
        start = datetime.now(UTC)

        # Find tool
        tools = self._tool_index.get(call.tool, [])
        if not tools:
            return ToolResult(
                call_id=call.id,
                success=False,
                error=f"Tool '{call.tool}' not found",
                execution_time_ms=0,
                executed_on="",
            )

        # Select target node
        target_tool = None
        if call.target_node:
            target_tool = next((t for t in tools if t.node_id == call.target_node), None)
        if not target_tool:
            # Prefer node with matching labels or least loaded
            target_tool = tools[0]

        node = self.config.get_node(target_tool.node_id)
        if not node:
            return ToolResult(
                call_id=call.id,
                success=False,
                error=f"Target node '{target_tool.node_id}' not found",
                execution_time_ms=0,
                executed_on="",
            )

        try:
            client = self._get_client(node)
            resp = await client.post(
                f"/tools/{call.tool}",
                json={"arguments": call.arguments, "agent_id": call.target_node},
                timeout=call.timeout_sec,
            )
            exec_time = (datetime.now(UTC) - start).total_seconds() * 1000

            if resp.status_code == 200:
                return ToolResult(
                    call_id=call.id,
                    success=True,
                    result=resp.json(),
                    execution_time_ms=exec_time,
                    executed_on=node.id,
                )
            else:
                return ToolResult(
                    call_id=call.id,
                    success=False,
                    error=f"MCP server error: {resp.text}",
                    execution_time_ms=exec_time,
                    executed_on=node.id,
                )

        except httpx.TimeoutException:
            exec_time = (datetime.now(UTC) - start).total_seconds() * 1000
            return ToolResult(
                call_id=call.id,
                success=False,
                error=f"Timeout after {call.timeout_sec}s",
                execution_time_ms=exec_time,
                executed_on=node.id,
            )
        except Exception as e:
            exec_time = (datetime.now(UTC) - start).total_seconds() * 1000
            return ToolResult(
                call_id=call.id,
                success=False,
                error=str(e),
                execution_time_ms=exec_time,
                executed_on=node.id,
            )

    async def execute_batch(self, calls: list[ToolCall]) -> list[ToolResult]:
        """Execute multiple tool calls in parallel."""
        return await asyncio.gather(*[self.execute(c) for c in calls])

    def list_tools(self, node_id: str | None = None) -> list[MCPTool]:
        if node_id:
            return [t for t in self._tools.values() if t.node_id == node_id]
        return list(self._tools.values())

    async def close(self):
        for client in self._clients.values():
            await client.aclose()
        self._clients.clear()


# Global instance
_mcp_router: MCPRouter | None = None


def get_mcp_router() -> MCPRouter:
    global _mcp_router
    if _mcp_router is None:
        _mcp_router = MCPRouter()
        # Auto-discover tools from all nodes
        config = get_config()
        for node in config.nodes:
            _mcp_router.discover_tools(node)
    return _mcp_router


async def close_mcp_router():
    global _mcp_router
    if _mcp_router:
        await _mcp_router.close()
        _mcp_router = None