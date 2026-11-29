"""Shared state / scratchpad for swarm agents."""
from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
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
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    version: int = 1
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

    async def close(self):
        if self._db:
            await self._db.close()
        if self._redis:
            await self._redis.close()

    async def _init_sqlite(self):
        await self._db.execute("PRAGMA journal_mode=WAL")
        await self._db.execute("PRAGMA synchronous=NORMAL")
        await self._db.execute("PRAGMA busy_timeout=5000")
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
        await self._db.commit()

    async def _init_redis(self):
        # Redis uses hash per artifact, sets for tags/keys
        pass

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
        async with self._lock:
            artifact_id = artifact_id or str(uuid.uuid4())
            now = datetime.utcnow().isoformat()
            value_json = json.dumps(value) if artifact_type == "json" else str(value)
            metadata_json = json.dumps(metadata or {})
            tags_json = json.dumps(tags or [])

            if self.config.type == "sqlite":
                # Check if exists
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
                # Redis implementation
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
        # Reference format: ref://{short_id}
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
            # Find artifact with matching short ID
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