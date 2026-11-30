"""MCP (Model Context Protocol) Server - runs on worker nodes to execute tools securely."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import secrets
import shlex
import subprocess
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException, Request, Depends, Header
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field

import uvicorn

try:
    import jsonschema
except ImportError:
    jsonschema = None

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ToolCallRequest(BaseModel):
    arguments: dict[str, Any]
    agent_id: str | None = None
    request_id: str | None = None


class ToolCallResponse(BaseModel):
    success: bool
    result: Any = None
    error: str | None = None


class ToolApprovalRequest(BaseModel):
    tool_name: str
    arguments: dict[str, Any]
    agent_id: str
    reason: str


class ToolApprovalResponse(BaseModel):
    approved: bool
    approval_id: str | None = None
    expires_at: float | None = None


# Security configuration
MCP_HOST = os.environ.get("MCP_HOST", "127.0.0.1")  # Default to localhost only
MCP_PORT = int(os.environ.get("MCP_PORT", "8080"))
MCP_API_KEY = os.environ.get("MCP_API_KEY")  # If set, required for all requests
MCP_ALLOWED_TOOLS = set(os.environ.get("MCP_ALLOWED_TOOLS", "read_file,list_dir,git_status,git_diff,git_log").split(","))
MCP_SANDBOX_PATH = os.environ.get("MCP_SANDBOX_PATH", str(Path.cwd()))  # Restrict filesystem to this path
MCP_REQUIRE_APPROVAL = os.environ.get("MCP_REQUIRE_APPROVAL", "execute_bash,write_file,sqlite_query").split(",")


# API key authentication
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str | None = Depends(api_key_header)):
    """Verify API key if configured."""
    if MCP_API_KEY and api_key != MCP_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return True


def resolve_sandbox_path(path: str) -> Path:
    """Resolve path within sandbox directory."""
    requested = Path(path).expanduser().resolve()
    sandbox = Path(MCP_SANDBOX_PATH).expanduser().resolve()
    
    try:
        requested.relative_to(sandbox)
    except ValueError:
        raise HTTPException(403, f"Path outside sandbox: {path}")
    
    return requested


# Tool implementations with sandboxing
async def read_file(path: str, encoding: str = "utf-8") -> str:
    path = resolve_sandbox_path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if not path.is_file():
        raise HTTPException(400, f"Not a file: {path}")
    # Limit file size to 10MB
    if path.stat().st_size > 10 * 1024 * 1024:
        raise HTTPException(400, f"File too large: {path}")
    return path.read_text(encoding=encoding)


async def write_file(path: str, content: str, mode: str = "w") -> str:
    path = resolve_sandbox_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"Written {len(content)} bytes to {path}"


async def list_dir(path: str) -> list[dict]:
    path = resolve_sandbox_path(path)
    if not path.exists():
        raise FileNotFoundError(f"Directory not found: {path}")
    if not path.is_dir():
        raise HTTPException(400, f"Not a directory: {path}")
    return [
        {"name": p.name, "type": "dir" if p.is_dir() else "file", "size": p.stat().st_size if p.is_file() else 0}
        for p in path.iterdir()
    ]


async def git_status(repo_path: str) -> dict:
    repo = resolve_sandbox_path(repo_path)
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return {"stdout": result.stdout, "stderr": result.stderr, "returncode": result.returncode}


async def git_diff(repo_path: str, staged: bool = False) -> str:
    repo = resolve_sandbox_path(repo_path)
    args = ["git", "diff"]
    if staged:
        args.append("--staged")
    result = subprocess.run(
        args,
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return result.stdout


async def git_log(repo_path: str, limit: int = 10) -> list[dict]:
    repo = resolve_sandbox_path(repo_path)
    result = subprocess.run(
        ["git", "log", f"-{limit}", "--pretty=format:%H|%an|%ad|%s", "--date=short"],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=10,
    )
    commits = []
    for line in result.stdout.strip().split("\n"):
        if line:
            parts = line.split("|", 3)
            if len(parts) == 4:
                commits.append({
                    "hash": parts[0],
                    "author": parts[1],
                    "date": parts[2],
                    "message": parts[3],
                })
    return commits


async def execute_bash(command: str, cwd: str | None = None, timeout_sec: int = 60) -> dict:
    workdir = resolve_sandbox_path(cwd) if cwd else Path(MCP_SANDBOX_PATH).expanduser().resolve()
    # Log command for audit
    logger.info(f"Executing bash: {command} in {workdir}")
    
    # Split command safely - no shell=True
    import shlex
    args = shlex.split(command)
    if not args:
        return {"stdout": "", "stderr": "Empty command", "returncode": 1}
    
    result = subprocess.run(
        args,
        cwd=workdir,
        capture_output=True,
        text=True,
        timeout=timeout_sec,
    )
    return {
        "stdout": result.stdout,
        "stderr": result.stderr,
        "returncode": result.returncode,
    }


async def sqlite_query(db_path: str, query: str, params: list[str] | None = None) -> list[dict]:
    db = resolve_sandbox_path(db_path)
    if not db.exists():
        raise FileNotFoundError(f"Database not found: {db}")
    # Only allow SELECT queries for safety
    query_lower = query.strip().lower()
    if not query_lower.startswith("select"):
        raise HTTPException(403, "Only SELECT queries allowed")
    if "pragma" in query_lower or "attach" in query_lower:
        raise HTTPException(403, "PRAGMA/ATTACH not allowed")

    conn = sqlite3.connect(db)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    try:
        cursor.execute(query, params or [])
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


# Tool registry with metadata
class ToolInfo:
    def __init__(
        self,
        name: str,
        description: str,
        parameters: dict,
        handler: Callable,
        requires_approval: bool = False,
        destructive: bool = False,
        allowed_agents: list[str] | None = None,
    ):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.handler = handler
        self.requires_approval = requires_approval
        self.destructive = destructive
        self.allowed_agents = allowed_agents or []


TOOLS: dict[str, ToolInfo] = {
    "read_file": ToolInfo(
        name="read_file",
        description="Read a file from the filesystem",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path"},
                "encoding": {"type": "string", "default": "utf-8"},
            },
            "required": ["path"],
        },
        handler=read_file,
        requires_approval=False,
        destructive=False,
    ),
    "write_file": ToolInfo(
        name="write_file",
        description="Write a file to the filesystem",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path"},
                "content": {"type": "string", "description": "File content"},
                "mode": {"type": "string", "default": "w"},
            },
            "required": ["path", "content"],
        },
        handler=write_file,
        requires_approval=True,
        destructive=True,
    ),
    "list_dir": ToolInfo(
        name="list_dir",
        description="List directory contents",
        parameters={
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory path"},
            },
            "required": ["path"],
        },
        handler=list_dir,
        requires_approval=False,
        destructive=False,
    ),
    "git_status": ToolInfo(
        name="git_status",
        description="Get git repository status",
        parameters={
            "type": "object",
            "properties": {
                "repo_path": {"type": "string", "description": "Repository path"},
            },
            "required": ["repo_path"],
        },
        handler=git_status,
        requires_approval=False,
        destructive=False,
    ),
    "git_diff": ToolInfo(
        name="git_diff",
        description="Get git diff",
        parameters={
            "type": "object",
            "properties": {
                "repo_path": {"type": "string", "description": "Repository path"},
                "staged": {"type": "boolean", "default": False},
            },
            "required": ["repo_path"],
        },
        handler=git_diff,
        requires_approval=False,
        destructive=False,
    ),
    "git_log": ToolInfo(
        name="git_log",
        description="Get git commit log",
        parameters={
            "type": "object",
            "properties": {
                "repo_path": {"type": "string", "description": "Repository path"},
                "limit": {"type": "integer", "default": 10},
            },
            "required": ["repo_path"],
        },
        handler=git_log,
        requires_approval=False,
        destructive=False,
    ),
    "execute_bash": ToolInfo(
        name="execute_bash",
        description="Execute a bash command",
        parameters={
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Command to execute"},
                "cwd": {"type": "string", "description": "Working directory"},
                "timeout_sec": {"type": "integer", "default": 60},
            },
            "required": ["command"],
        },
        handler=execute_bash,
        requires_approval=True,
        destructive=True,
    ),
    "sqlite_query": ToolInfo(
        name="sqlite_query",
        description="Execute SQLite SELECT query",
        parameters={
            "type": "object",
            "properties": {
                "db_path": {"type": "string", "description": "Database file path"},
                "query": {"type": "string", "description": "SQL SELECT query"},
                "params": {"type": "array", "items": {"type": "string"}, "description": "Query parameters"},
            },
            "required": ["db_path", "query"],
        },
        handler=sqlite_query,
        requires_approval=True,
        destructive=False,
    ),
}


# Approval tracking
_pending_approvals: dict[str, dict] = {}
_approval_results: dict[str, bool] = {}


app = FastAPI(title="AI Swarm MCP Server", version="1.0.0")


@app.get("/health")
async def health(verified: bool = Depends(verify_api_key)):
    return {
        "status": "healthy", 
        "tools": list(TOOLS.keys()),
        "sandbox": MCP_SANDBOX_PATH,
        "allowed_tools": list(MCP_ALLOWED_TOOLS),
    }


@app.get("/tools")
async def list_tools(verified: bool = Depends(verify_api_key), agent_id: str | None = None):
    """List available tools, optionally filtered by agent permissions."""
    available = []
    for name, info in TOOLS.items():
        if name not in MCP_ALLOWED_TOOLS:
            continue
        if info.allowed_agents and agent_id and agent_id not in info.allowed_agents:
            continue
        available.append({
            "name": name,
            "description": info.description,
            "parameters": info.parameters,
            "requires_approval": info.requires_approval,
            "destructive": info.destructive,
        })
    return {"tools": available}


# Rate limiting storage
_tool_call_counts: dict[str, list[float]] = defaultdict(list)
MAX_CALLS_PER_MINUTE = 60


@app.post("/tools/{tool_name}")
async def call_tool(
    tool_name: str,
    request: ToolCallRequest,
    verified: bool = Depends(verify_api_key),
):
    if tool_name not in TOOLS:
        raise HTTPException(404, f"Tool not found: {tool_name}")
    if tool_name not in MCP_ALLOWED_TOOLS:
        raise HTTPException(403, f"Tool not allowed: {tool_name}")

    tool = TOOLS[tool_name]
    
    # Check agent permissions
    if tool.allowed_agents and request.agent_id and request.agent_id not in tool.allowed_agents:
        raise HTTPException(403, f"Agent {request.agent_id} not authorized for {tool_name}")

    # Rate limiting per agent per tool
    agent_key = f"{request.agent_id or 'anonymous'}:{tool_name}"
    now = time.time()
    _tool_call_counts[agent_key] = [t for t in _tool_call_counts[agent_key] if now - t < 60]
    if len(_tool_call_counts[agent_key]) >= MAX_CALLS_PER_MINUTE:
        raise HTTPException(429, f"Rate limit exceeded for {tool_name} (max {MAX_CALLS_PER_MINUTE}/min)")
    _tool_call_counts[agent_key].append(now)

    # JSON Schema validation
    if jsonschema:
        try:
            jsonschema.validate(request.arguments, tool.parameters)
        except jsonschema.ValidationError as e:
            raise HTTPException(400, f"Invalid arguments for {tool_name}: {e.message}")

    # Check if approval needed
    if tool.requires_approval and tool_name in MCP_REQUIRE_APPROVAL:
        # For now, auto-approve with logging (in production, integrate with approval system)
        logger.warning(f"Auto-approving {tool_name} for agent {request.agent_id}: {request.arguments}")
        # TODO: Implement proper approval workflow with human-in-the-loop

    handler = tool.handler
    start_time = time.time()

    try:
        result = await handler(**request.arguments)
        duration = time.time() - start_time
        logger.info(f"Tool {tool_name} completed in {duration:.2f}s for agent {request.agent_id}")
        return ToolCallResponse(success=True, result=result)
    except HTTPException:
        raise
    except Exception as e:
        duration = time.time() - start_time
        logger.error(f"Tool {tool_name} failed after {duration:.2f}s for agent {request.agent_id}: {e}")
        return ToolCallResponse(success=False, error=str(e))


# Approval endpoints (for human-in-the-loop)
@app.post("/approvals/request", response_model=ToolApprovalResponse)
async def request_approval(
    request: ToolApprovalRequest,
    verified: bool = Depends(verify_api_key),
):
    """Request approval for a destructive tool operation."""
    import uuid
    approval_id = str(uuid.uuid4())[:8]
    _pending_approvals[approval_id] = {
        "tool_name": request.tool_name,
        "arguments": request.arguments,
        "agent_id": request.agent_id,
        "reason": request.reason,
        "requested_at": time.time(),
        "status": "pending",
    }
    return ToolApprovalResponse(
        approved=False,
        approval_id=approval_id,
        expires_at=time.time() + 300,  # 5 min expiry
    )


@app.post("/approvals/{approval_id}/decide")
async def decide_approval(
    approval_id: str,
    approved: bool,
    verified: bool = Depends(verify_api_key),
):
    """Record approval decision."""
    if approval_id not in _pending_approvals:
        raise HTTPException(404, "Approval not found")
    
    _pending_approvals[approval_id]["status"] = "approved" if approved else "rejected"
    _pending_approvals[approval_id]["decided_at"] = time.time()
    _approval_results[approval_id] = approved
    
    return {"ok": True, "approval_id": approval_id, "approved": approved}


@app.get("/approvals/{approval_id}")
async def get_approval(approval_id: str, verified: bool = Depends(verify_api_key)):
    """Check approval status."""
    if approval_id not in _pending_approvals:
        raise HTTPException(404, "Approval not found")
    
    result = _pending_approvals[approval_id].copy()
    result["approved"] = _approval_results.get(approval_id)
    return result


def main():
    import os
    uvicorn.run(app, host=MCP_HOST, port=MCP_PORT, log_level="warning")


if __name__ == "__main__":
    main()