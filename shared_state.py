"""Shared state / scratchpad for swarm agents."""
from __future__ import annotations

import asyncio
import json
import logging
import secrets
import sqlite3
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, UTC
from pathlib import Path
from typing import Any

import aiosqlite

from config import get_config, SharedStateConfig

logger = logging.getLogger(__name__)


@dataclass
class Artifact:
    id: str
    key: str
    value: Any
    artifact_type: str  # "text", "json", "code", "diff", "binary"
    metadata: dict = field(default_factory=dict)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    version: int = 1
    tags: list[str] = field(default_factory=list)


@dataclass
class APIToken:
    """API access token for LAN mode authentication."""
    id: str
    token: str
    name: str
    created_at: datetime
    last_used: datetime | None = None
    expires_at: datetime | None = None
    active: bool = True


@dataclass
class RemoteNode:
    """Remote inference node."""
    id: str
    name: str
    url: str
    node_type: str  # "ollama", "lmstudio", "llamacpp", "aibench", "custom"
    auth_token: str | None = None
    hardware_profile: dict | None = None
    enabled: bool = True
    added_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_seen: datetime | None = None
    status: str = "unknown"  # "online", "offline", "unknown"
    metadata: dict = field(default_factory=dict)


@dataclass
class BenchmarkResult:
    """Benchmark result with execution target attribution."""
    id: str
    benchmark_name: str
    model: str
    execution_target: str  # "local" or "remote"
    node_id: str | None = None
    node_name: str | None = None
    hardware_profile: dict | None = None
    metrics: dict = field(default_factory=dict)
    raw_output: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    tags: list[str] = field(default_factory=list)


class SharedState:
    """Thread-safe shared scratchpad with versioning and references."""

    def __init__(self, config: SharedStateConfig | None = None):
        self.config = config or get_config().shared_state
        self._db: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()
        self._redis = None

    async def initialize(self):
        if self.config.type == "sqlite":
            Path(self.config.path).parent.mkdir(parents=True, exist_ok=True)
            self._db = await aiosqlite.connect(self.config.path)
            self._db.row_factory = aiosqlite.Row
            await self._init_sqlite()
        elif self.config.type == "redis":
            import redis.asyncio as redis
            self._redis = redis.from_url(self.config.url or "redis://127.0.0.1:6379/0")
            await self._init_redis()
            # Fallback: ensure SQLite pragmas if Redis fails later
            if not self._db:
                Path(self.config.path).parent.mkdir(parents=True, exist_ok=True)
                self._db = await aiosqlite.connect(self.config.path)
                self._db.row_factory = aiosqlite.Row
                await self._db.execute("PRAGMA journal_mode=WAL")
                await self._db.execute("PRAGMA synchronous=NORMAL")
                await self._db.execute("PRAGMA busy_timeout=5000")

    async def close(self):
        if self._db:
            await self._db.close()
        if self._redis:
            await self._redis.close()

    async def _init_sqlite(self):
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.execute("PRAGMA synchronous=NORMAL")
        await self._db.execute("PRAGMA busy_timeout=5000")
        
        # Artifacts table
        await self._db.execute("""
            CREATE TABLE IF NOT EXISTS artifacts (
                id TEXT PRIMARY KEY,
                key TEXT NOT NULL,
                value TEXT NOT NULL,
                artifact_type TEXT NOT NULL,
                metadata TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                version INTEGER NOT NULL DEFAULT 1,
                tags TEXT NOT NULL DEFAULT '[]'
            )
        """)
        await self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_artifacts_key ON artifacts(key)
        """)
        await self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_artifacts_tags ON artifacts(tags)
        """)

        # API Tokens table
        await self._db.execute("""
            CREATE TABLE IF NOT EXISTS api_tokens (
                id TEXT PRIMARY KEY,
                token TEXT NOT NULL UNIQUE,
                name TEXT NOT NULL,
                created_at TEXT NOT NULL,
                last_used TEXT,
                expires_at TEXT,
                active INTEGER NOT NULL DEFAULT 1
            )
        """)
        await self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_api_tokens_token ON api_tokens(token)
        """)

        # Remote Nodes table
        await self._db.execute("""
            CREATE TABLE IF NOT EXISTS remote_nodes (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                url TEXT NOT NULL,
                node_type TEXT NOT NULL,
                auth_token TEXT,
                hardware_profile TEXT,
                enabled INTEGER NOT NULL DEFAULT 1,
                added_at TEXT NOT NULL,
                last_seen TEXT,
                status TEXT NOT NULL DEFAULT 'unknown',
                metadata TEXT NOT NULL DEFAULT '{}'
            )
        """)
        await self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_remote_nodes_status ON remote_nodes(status)
        """)

        # Benchmark Results table
        await self._db.execute("""
            CREATE TABLE IF NOT EXISTS benchmark_results (
                id TEXT PRIMARY KEY,
                benchmark_name TEXT NOT NULL,
                model TEXT NOT NULL,
                execution_target TEXT NOT NULL,
                node_id TEXT,
                node_name TEXT,
                hardware_profile TEXT,
                metrics TEXT NOT NULL DEFAULT '{}',
                raw_output TEXT,
                created_at TEXT NOT NULL,
                tags TEXT NOT NULL DEFAULT '[]'
            )
        """)
        await self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_benchmark_results_target ON benchmark_results(execution_target)
        """)
        await self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_benchmark_results_node ON benchmark_results(node_id)
        """)
        await self._db.execute("""
            CREATE INDEX IF NOT EXISTS idx_benchmark_results_created ON benchmark_results(created_at)
        """)

        await self._db.commit()

    async def _init_redis(self):
        # Redis uses hash per artifact, sets for tags/keys
        pass

    # ===== Artifact Methods (existing) =====
    
    async def put(
        self,
        key: str,
        value: Any,
        artifact_type: str = "json",
        metadata: dict | None = None,
        tags: list[str] | None = None,
        artifact_id: str | None = None,
    ) -> Artifact:
        """Store or update an artifact. Returns the artifact with its ID."""
        max_retries = 3
        for attempt in range(max_retries):
            try:
                async with self._lock:
                    artifact_id = artifact_id or str(uuid.uuid4())
                    now = datetime.now(UTC).isoformat()
                    value_json = json.dumps(value) if artifact_type == "json" else str(value)
                    metadata_json = json.dumps(metadata or {})
                    tags_json = json.dumps(tags or [])

                    if self.config.type == "sqlite":
                        cursor = await self._db.execute(
                            "SELECT version FROM artifacts WHERE id = ?", (artifact_id,)
                        )
                        row = await cursor.fetchone()
                        if row:
                            version = row["version"] + 1
                            await self._db.execute("""
                                UPDATE artifacts SET
                                    key = ?, value = ?, artifact_type = ?, metadata = ?,
                                    updated_at = ?, version = ?, tags = ?
                                WHERE id = ?
                            """, (key, value_json, artifact_type, metadata_json, now, version, tags_json, artifact_id))
                        else:
                            version = 1
                            await self._db.execute("""
                                INSERT INTO artifacts (id, key, value, artifact_type, metadata, created_at, updated_at, version, tags)
                                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                            """, (artifact_id, key, value_json, artifact_type, metadata_json, now, now, version, tags_json))
                        await self._db.commit()
                    else:
                        version = 1

                return Artifact(
                    id=artifact_id,
                    key=key,
                    value=value,
                    artifact_type=artifact_type,
                    metadata=metadata or {},
                    created_at=datetime.fromisoformat(now),
                    updated_at=datetime.fromisoformat(now),
                    version=version,
                    tags=tags or [],
                )
            except Exception as e:
                if isinstance(e, sqlite3.OperationalError) and e.sqlite_errorcode == 5:  # SQLITE_BUSY
                    await asyncio.sleep(0.1 * (attempt + 1))
                    continue
                if "database is locked" in str(e) or "SQLITE_BUSY" in str(e):
                    await asyncio.sleep(0.1 * (attempt + 1))
                    continue
                raise
        raise RuntimeError("Failed to acquire DB lock after retries")

    async def get(self, artifact_id: str) -> Artifact | None:
        """Retrieve artifact by ID."""
        if self.config.type == "sqlite":
            cursor = await self._db.execute(
                "SELECT * FROM artifacts WHERE id = ?", (artifact_id,)
            )
            row = await cursor.fetchone()
            if not row:
                return None
            return self._row_to_artifact(row)
        return None

    async def get_latest_by_key(self, key: str) -> Artifact | None:
        """Get latest version of artifact by key."""
        if self.config.type == "sqlite":
            cursor = await self._db.execute(
                "SELECT * FROM artifacts WHERE key = ? ORDER BY version DESC LIMIT 1",
                (key,),
            )
            row = await cursor.fetchone()
            if not row:
                return None
            return self._row_to_artifact(row)
        return None

    async def list_by_tag(self, tag: str) -> list[Artifact]:
        """List artifacts containing a tag."""
        if self.config.type == "sqlite":
            cursor = await self._db.execute(
                "SELECT * FROM artifacts WHERE tags LIKE ? ORDER BY updated_at DESC",
                (f"%{tag}%",),
            )
            rows = await cursor.fetchall()
            return [self._row_to_artifact(r) for r in rows]
        return []

    async def delete(self, artifact_id: str) -> bool:
        """Delete artifact by ID."""
        async with self._lock:
            if self.config.type == "sqlite":
                cursor = await self._db.execute(
                    "DELETE FROM artifacts WHERE id = ?", (artifact_id,)
                )
                await self._db.commit()
                return cursor.rowcount > 0
        return False

    async def create_reference(self, artifact_id: str, reference_key: str) -> str:
        """Create a compact reference ID that points to an artifact."""
        short_id = artifact_id[:8]
        await self.put(
            key=reference_key,
            value={"ref": artifact_id, "short": short_id},
            artifact_type="reference",
            tags=["reference"],
        )
        return f"ref://{short_id}"

    async def resolve_reference(self, reference: str) -> Artifact | None:
        """Resolve a reference to its artifact."""
        if reference.startswith("ref://"):
            short_id = reference[6:]
            cursor = await self._db.execute(
                "SELECT * FROM artifacts WHERE id LIKE ? LIMIT 1",
                (f"{short_id}%",),
            )
            row = await cursor.fetchone()
            if row:
                return self._row_to_artifact(row)
        return None

    def _row_to_artifact(self, row: sqlite3.Row) -> Artifact:
        return Artifact(
            id=row["id"],
            key=row["key"],
            value=json.loads(row["value"]) if row["artifact_type"] == "json" else row["value"],
            artifact_type=row["artifact_type"],
            metadata=json.loads(row["metadata"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            version=row["version"],
            tags=json.loads(row["tags"]),
        )

    # ===== API Token Methods =====

    def _hash_token(self, token: str) -> str:
        """Hash a token for storage."""
        return hashlib.sha256(token.encode()).hexdigest()

    async def create_api_token(self, name: str, expires_days: int | None = None) -> APIToken:
        """Create a new API token."""
        token_value = secrets.token_urlsafe(32)
        token_hash = self._hash_token(token_value)
        token_id = str(uuid.uuid4())
        now = datetime.now(UTC)
        expires_at = None
        if expires_days:
            from datetime import timedelta
            expires_at = now + timedelta(days=expires_days)

        async with self._lock:
            if self.config.type == "sqlite":
                await self._db.execute("""
                    INSERT INTO api_tokens (id, token, name, created_at, expires_at, active)
                    VALUES (?, ?, ?, ?, ?, 1)
                """, (token_id, token_hash, name, now.isoformat(), expires_at.isoformat() if expires_at else None))
                await self._db.commit()

        return APIToken(
            id=token_id,
            token=token_value,  # Return plaintext only once
            name=name,
            created_at=now,
            expires_at=expires_at,
            active=True,
        )

    async def get_api_token(self, token: str) -> APIToken | None:
        """Get API token by value (compares hash)."""
        token_hash = self._hash_token(token)
        if self.config.type == "sqlite":
            cursor = await self._db.execute(
                "SELECT * FROM api_tokens WHERE token = ? AND active = 1", (token_hash,)
            )
            row = await cursor.fetchone()
            if not row:
                return None
            return self._row_to_api_token(row)
        return None

    async def list_api_tokens(self) -> list[APIToken]:
        """List all API tokens (returns masked tokens)."""
        if self.config.type == "sqlite":
            cursor = await self._db.execute(
                "SELECT * FROM api_tokens ORDER BY created_at DESC"
            )
            rows = await cursor.fetchall()
            return [self._row_to_api_token(r) for r in rows]
        return []

    async def update_api_token_last_used(self, token: str) -> bool:
        """Update last_used timestamp for a token."""
        token_hash = self._hash_token(token)
        async with self._lock:
            if self.config.type == "sqlite":
                cursor = await self._db.execute("""
                    UPDATE api_tokens SET last_used = ? WHERE token = ?
                """, (datetime.now(UTC).isoformat(), token_hash))
                await self._db.commit()
                return cursor.rowcount > 0
        return False

    async def revoke_api_token(self, token_id: str) -> bool:
        """Revoke (deactivate) an API token."""
        async with self._lock:
            if self.config.type == "sqlite":
                cursor = await self._db.execute("""
                    UPDATE api_tokens SET active = 0 WHERE id = ?
                """, (token_id,))
                await self._db.commit()
                return cursor.rowcount > 0
        return False

    async def delete_api_token(self, token_id: str) -> bool:
        """Delete an API token permanently."""
        async with self._lock:
            if self.config.type == "sqlite":
                cursor = await self._db.execute(
                    "DELETE FROM api_tokens WHERE id = ?", (token_id,)
                )
                await self._db.commit()
                return cursor.rowcount > 0
        return False

    def _row_to_api_token(self, row: sqlite3.Row) -> APIToken:
        # Token is stored as hash; return masked version for listings
        token_hash = row["token"]
        masked = f"{token_hash[:8]}...{token_hash[-4:]}" if len(token_hash) > 12 else "****"
        return APIToken(
            id=row["id"],
            token=masked,
            name=row["name"],
            created_at=datetime.fromisoformat(row["created_at"]),
            last_used=datetime.fromisoformat(row["last_used"]) if row["last_used"] else None,
            expires_at=datetime.fromisoformat(row["expires_at"]) if row["expires_at"] else None,
            active=bool(row["active"]),
        )

    # ===== Remote Node Methods =====

    async def add_remote_node(self, node: RemoteNode) -> RemoteNode:
        """Add or update a remote node."""
        async with self._lock:
            if self.config.type == "sqlite":
                await self._db.execute("""
                    INSERT OR REPLACE INTO remote_nodes 
                    (id, name, url, node_type, auth_token, hardware_profile, enabled, added_at, last_seen, status, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    node.id, node.name, node.url, node.node_type, node.auth_token,
                    json.dumps(node.hardware_profile) if node.hardware_profile else None,
                    1 if node.enabled else 0,
                    node.added_at.isoformat() if node.added_at else datetime.now(UTC).isoformat(),
                    node.last_seen.isoformat() if node.last_seen else None,
                    node.status,
                    json.dumps(node.metadata) if node.metadata else '{}'
                ))
                await self._db.commit()
        return node

    async def get_remote_node(self, node_id: str) -> RemoteNode | None:
        """Get remote node by ID."""
        if self.config.type == "sqlite":
            cursor = await self._db.execute(
                "SELECT * FROM remote_nodes WHERE id = ?", (node_id,)
            )
            row = await cursor.fetchone()
            if not row:
                return None
            return self._row_to_remote_node(row)
        return None

    async def list_remote_nodes(self, enabled_only: bool = False) -> list[RemoteNode]:
        """List all remote nodes."""
        if self.config.type == "sqlite":
            query = "SELECT * FROM remote_nodes"
            if enabled_only:
                query += " WHERE enabled = 1"
            query += " ORDER BY added_at DESC"
            cursor = await self._db.execute(query)
            rows = await cursor.fetchall()
            return [self._row_to_remote_node(r) for r in rows]
        return []

    async def update_remote_node_status(self, node_id: str, status: str, hardware_profile: dict | None = None) -> bool:
        """Update remote node status and last_seen."""
        async with self._lock:
            if self.config.type == "sqlite":
                now = datetime.now(UTC).isoformat()
                if hardware_profile:
                    cursor = await self._db.execute("""
                        UPDATE remote_nodes SET status = ?, last_seen = ?, hardware_profile = ? WHERE id = ?
                    """, (status, now, json.dumps(hardware_profile), node_id))
                else:
                    cursor = await self._db.execute("""
                        UPDATE remote_nodes SET status = ?, last_seen = ? WHERE id = ?
                    """, (status, now, node_id))
                await self._db.commit()
                return cursor.rowcount > 0
        return False

    async def delete_remote_node(self, node_id: str) -> bool:
        """Delete a remote node."""
        async with self._lock:
            if self.config.type == "sqlite":
                cursor = await self._db.execute(
                    "DELETE FROM remote_nodes WHERE id = ?", (node_id,)
                )
                await self._db.commit()
                return cursor.rowcount > 0
        return False

    def _row_to_remote_node(self, row: sqlite3.Row) -> RemoteNode:
        return RemoteNode(
            id=row["id"],
            name=row["name"],
            url=row["url"],
            node_type=row["node_type"],
            auth_token=row["auth_token"],
            hardware_profile=json.loads(row["hardware_profile"]) if row["hardware_profile"] else None,
            enabled=bool(row["enabled"]),
            added_at=datetime.fromisoformat(row["added_at"]),
            last_seen=datetime.fromisoformat(row["last_seen"]) if row["last_seen"] else None,
            status=row["status"],
            metadata=json.loads(row["metadata"]) if row["metadata"] else {},
        )

    # ===== Benchmark Result Methods =====

    async def add_benchmark_result(self, result: BenchmarkResult) -> BenchmarkResult:
        """Store a benchmark result with attribution."""
        async with self._lock:
            if self.config.type == "sqlite":
                await self._db.execute("""
                    INSERT INTO benchmark_results
                    (id, benchmark_name, model, execution_target, node_id, node_name, hardware_profile, metrics, raw_output, created_at, tags)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    result.id, result.benchmark_name, result.model, result.execution_target,
                    result.node_id, result.node_name,
                    json.dumps(result.hardware_profile) if result.hardware_profile else None,
                    json.dumps(result.metrics), result.raw_output,
                    result.created_at.isoformat(), json.dumps(result.tags)
                ))
                await self._db.commit()
        return result

    async def get_benchmark_results(
        self, 
        execution_target: str | None = None,
        node_id: str | None = None,
        benchmark_name: str | None = None,
        limit: int = 100,
        offset: int = 0
    ) -> list[BenchmarkResult]:
        """Query benchmark results with filters."""
        if self.config.type == "sqlite":
            query = "SELECT * FROM benchmark_results WHERE 1=1"
            params = []
            if execution_target:
                query += " AND execution_target = ?"
                params.append(execution_target)
            if node_id:
                query += " AND node_id = ?"
                params.append(node_id)
            if benchmark_name:
                query += " AND benchmark_name = ?"
                params.append(benchmark_name)
            query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
            params.extend([limit, offset])
            
            cursor = await self._db.execute(query, params)
            rows = await cursor.fetchall()
            return [self._row_to_benchmark_result(r) for r in rows]
        return []

    async def get_benchmark_leaderboard(
        self,
        benchmark_name: str,
        execution_target: str | None = "local",
        metric: str = "tokens_per_sec",
        limit: int = 10
    ) -> list[BenchmarkResult]:
        """Get leaderboard for a benchmark, filtered by execution target."""
        results = await self.get_benchmark_results(
            execution_target=execution_target,
            benchmark_name=benchmark_name,
            limit=limit * 2  # Get more to sort by metric
        )
        # Sort by the specified metric
        results.sort(key=lambda r: r.metrics.get(metric, 0), reverse=True)
        return results[:limit]

    def _row_to_benchmark_result(self, row: sqlite3.Row) -> BenchmarkResult:
        return BenchmarkResult(
            id=row["id"],
            benchmark_name=row["benchmark_name"],
            model=row["model"],
            execution_target=row["execution_target"],
            node_id=row["node_id"],
            node_name=row["node_name"],
            hardware_profile=json.loads(row["hardware_profile"]) if row["hardware_profile"] else None,
            metrics=json.loads(row["metrics"]),
            raw_output=row["raw_output"],
            created_at=datetime.fromisoformat(row["created_at"]),
            tags=json.loads(row["tags"]),
        )

    @asynccontextmanager
    async def transaction(self):
        """Context manager for atomic multi-artifact operations."""
        if self.config.type == "sqlite":
            await self._db.execute("BEGIN")
            try:
                yield self
                await self._db.commit()
            except Exception:
                await self._db.rollback()
                raise


# Global instance
_shared_state: SharedState | None = None


async def get_shared_state() -> SharedState:
    global _shared_state
    if _shared_state is None:
        _shared_state = SharedState()
        await _shared_state.initialize()
    return _shared_state


async def close_shared_state():
    global _shared_state
    if _shared_state:
        await _shared_state.close()
        _shared_state = None