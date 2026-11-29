"""MCP (Model Context Protocol) Server - runs on worker nodes to execute tools."""
from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sqlite3
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

import uvicorn

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ToolCallRequest(BaseModel):
    arguments: dict[str, Any]


class ToolCallResponse(BaseModel):
    success: bool
    result: Any = None
    error: str | None = None


# Tool implementations
async def read_file(path: str, encoding: str = "utf-8") -> str:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return path.read_text(encoding=encoding)


async def write_file(path: str, content: str, mode: str = "w") -> str:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"Written {len(content)} bytes to {path}"


async def list_dir(path: str) -> list[dict]:
    path = Path(path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Directory not found: {path}")
    return [
        {"name": p.name, "type": "dir" if p.is_dir() else "file", "size": p.stat().st_size if p.is_file() else 0}
        for p in path.iterdir()
    ]


async def git_status(repo_path: str) -> dict:
    repo = Path(repo_path).expanduser().resolve()
    result = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=repo,
        capture_output=True,
        text=True,
        timeout=10,
    )
    return {"stdout": result.stdout, "stderr": result.stderr, "returncode": result.returncode}


async def git_diff(repo_path: str, staged: bool = False) -> str:
    repo = Path(repo_path).expanduser().resolve()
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
    repo = Path(repo_path).expanduser().resolve()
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
    workdir = Path(cwd).expanduser().resolve() if cwd else Path.cwd()
    result = subprocess.run(
        command,
        shell=True,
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
    db = Path(db_path).expanduser().resolve()
    if not db.exists():
        raise FileNotFoundError(f"Database not found: {db}")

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


# Tool registry
TOOLS = {
    "read_file": {
        "description": "Read a file from the filesystem",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path"},
                "encoding": {"type": "string", "default": "utf-8"},
            },
            "required": ["path"],
        },
        "handler": read_file,
    },
    "write_file": {
        "description": "Write a file to the filesystem",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "File path"},
                "content": {"type": "string", "description": "File content"},
                "mode": {"type": "string", "default": "w"},
            },
            "required": ["path", "content"],
        },
        "handler": write_file,
    },
    "list_dir": {
        "description": "List directory contents",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Directory path"},
            },
            "required": ["path"],
        },
        "handler": list_dir,
    },
    "git_status": {
        "description": "Get git repository status",
        "parameters": {
            "type": "object",
            "properties": {
                "repo_path": {"type": "string", "description": "Repository path"},
            },
            "required": ["repo_path"],
        },
        "handler": git_status,
    },
    "git_diff": {
        "description": "Get git diff",
        "parameters": {
            "type": "object",
            "properties": {
                "repo_path": {"type": "string", "description": "Repository path"},
                "staged": {"type": "boolean", "default": False},
            },
            "required": ["repo_path"],
        },
        "handler": git_diff,
    },
    "git_log": {
        "description": "Get git commit log",
        "parameters": {
            "type": "object",
            "properties": {
                "repo_path": {"type": "string", "description": "Repository path"},
                "limit": {"type": "integer", "default": 10},
            },
            "required": ["repo_path"],
        },
        "handler": git_log,
    },
    "execute_bash": {
        "description": "Execute a bash command",
        "parameters": {
            "type": "object",
            "properties": {
                "command": {"type": "string", "description": "Command to execute"},
                "cwd": {"type": "string", "description": "Working directory"},
                "timeout_sec": {"type": "integer", "default": 60},
            },
            "required": ["command"],
        },
        "handler": execute_bash,
    },
    "sqlite_query": {
        "description": "Execute SQLite query",
        "parameters": {
            "type": "object",
            "properties": {
                "db_path": {"type": "string", "description": "Database file path"},
                "query": {"type": "string", "description": "SQL query"},
                "params": {"type": "array", "items": {"type": "string"}, "description": "Query parameters"},
            },
            "required": ["db_path", "query"],
        },
        "handler": sqlite_query,
    },
}

ALLOWED_TOOLS = set(os.environ.get("ALLOWED_TOOLS", "read_file,write_file,list_dir,git_status,git_diff,git_log,execute_bash,sqlite_query").split(","))


app = FastAPI(title="AI Swarm MCP Server")


@app.get("/health")
async def health():
    return {"status": "healthy", "tools": list(TOOLS.keys())}


@app.get("/tools")
async def list_tools():
    return {
        "tools": [
            {"name": name, "description": info["description"], "parameters": info["parameters"]}
            for name, info in TOOLS.items()
            if name in ALLOWED_TOOLS
        ]
    }


@app.post("/tools/{tool_name}")
async def call_tool(tool_name: str, request: ToolCallRequest):
    if tool_name not in TOOLS:
        raise HTTPException(404, f"Tool not found: {tool_name}")
    if tool_name not in ALLOWED_TOOLS:
        raise HTTPException(403, f"Tool not allowed: {tool_name}")

    tool = TOOLS[tool_name]
    handler = tool["handler"]

    try:
        result = await handler(**request.arguments)
        return ToolCallResponse(success=True, result=result)
    except Exception as e:
        logger.error(f"Tool {tool_name} failed: {e}")
        return ToolCallResponse(success=False, error=str(e))


def main():
    import os
    port = int(os.environ.get("MCP_PORT", "8080"))
    host = os.environ.get("MCP_HOST", "0.0.0.0")
    uvicorn.run(app, host=host, port=port, log_level="warning")


if __name__ == "__main__":
    main()