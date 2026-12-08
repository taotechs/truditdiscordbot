"""Async SQLite storage for tasks, decisions, and digest logs.

The connection is created on the bot's event loop. A lock serializes access so
a digest and a slash command cannot interleave a read and a write.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import aiosqlite

log = logging.getLogger(__name__)

_WHITESPACE = re.compile(r"\s+")
_PUNCTUATION = re.compile(r"[^\w\s]", flags=re.UNICODE)

_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS tasks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        guild_id INTEGER NOT NULL,
        title TEXT NOT NULL,
        title_norm TEXT NOT NULL,
        details TEXT,
        assignee_id INTEGER,
        assignee_name TEXT,
        status TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'completed')),
        source TEXT NOT NULL CHECK (source IN ('manual', 'digest')),
        created_at TEXT NOT NULL,
        completed_at TEXT,
        created_by_id INTEGER
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS decisions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        guild_id INTEGER NOT NULL,
        summary TEXT NOT NULL,
        summary_norm TEXT NOT NULL,
        context TEXT,
        source TEXT NOT NULL CHECK (source IN ('manual', 'digest')),
        created_at TEXT NOT NULL,
        created_by_id INTEGER
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS digest_logs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        guild_id INTEGER NOT NULL,
        channel_id INTEGER,
        generated_at TEXT NOT NULL,
        local_date TEXT NOT NULL,
        window_start TEXT NOT NULL,
        window_end TEXT NOT NULL,
        lookback_hours INTEGER NOT NULL,
        message_count INTEGER NOT NULL,
        model TEXT,
        used_fallback INTEGER NOT NULL DEFAULT 0,
        summary_preview TEXT,
        trigger TEXT NOT NULL CHECK (trigger IN ('scheduled', 'manual'))
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_tasks_guild_status ON tasks (guild_id, status)",
    "CREATE INDEX IF NOT EXISTS idx_tasks_title ON tasks (guild_id, status, title_norm)",
    "CREATE INDEX IF NOT EXISTS idx_decisions_guild_created ON decisions (guild_id, created_at)",
    """
    CREATE TABLE IF NOT EXISTS questions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        guild_id INTEGER NOT NULL,
        prompt TEXT NOT NULL,
        prompt_norm TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'open' CHECK (status IN ('open', 'answered')),
        source TEXT NOT NULL CHECK (source IN ('digest')),
        created_at TEXT NOT NULL,
        answered_at TEXT
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_questions_guild_status ON questions (guild_id, status)",
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_digest_scheduled_once
    ON digest_logs (guild_id, local_date)
    WHERE trigger = 'scheduled'
    """,
    """
    CREATE TABLE IF NOT EXISTS job_roundups (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        guild_id INTEGER NOT NULL,
        channel_id INTEGER NOT NULL,
        week_start TEXT NOT NULL,
        posted_at TEXT NOT NULL,
        job_count INTEGER NOT NULL
    )
    """,
    """
    CREATE UNIQUE INDEX IF NOT EXISTS idx_job_roundup_once
    ON job_roundups (guild_id, week_start)
    """,
)


@dataclass(frozen=True)
class Task:
    id: int
    guild_id: int
    title: str
    details: str | None
    assignee_id: int | None
    assignee_name: str | None
    status: str
    source: str
    created_at: str
    completed_at: str | None
    created_by_id: int | None


@dataclass(frozen=True)
class Question:
    id: int
    guild_id: int
    prompt: str
    status: str
    source: str
    created_at: str
    answered_at: str | None


@dataclass(frozen=True)
class Decision:
    id: int
    guild_id: int
    summary: str
    context: str | None
    source: str
    created_at: str
    created_by_id: int | None


def utc_iso(moment: datetime | None = None) -> str:
    """Return a UTC timestamp that sorts correctly as text."""

    current = moment or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    return current.astimezone(timezone.utc).replace(microsecond=0).isoformat()


def normalize_text(value: str) -> str:
    """Case-fold and strip punctuation so near-identical titles compare equal."""

    text = _PUNCTUATION.sub(" ", value.casefold())
    return _WHITESPACE.sub(" ", text).strip()


def similar_text(left: str, right: str) -> bool:
    """True when two summaries are the same decision worded almost identically."""

    a = normalize_text(left)
    b = normalize_text(right)
    if not a or not b:
        return False
    if a == b:
        return True
    if len(a) < 24 or len(b) < 24:
        return False
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    return shorter in longer and len(shorter) / len(longer) >= 0.82


def _clean(value: str | None, limit: int) -> str | None:
    if value is None:
        return None
    text = _WHITESPACE.sub(" ", value).strip()
    if not text:
        return None
    return text[:limit]


class Database:
    """CRUD for the persistent tracker. Call `connect` before any query."""

    def __init__(self, path: str) -> None:
        self.path = Path(path)
        self._conn: aiosqlite.Connection | None = None
        self._lock: asyncio.Lock | None = None

    async def connect(self) -> None:
        if self._conn is not None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = await aiosqlite.connect(self.path)
        try:
            connection.row_factory = aiosqlite.Row
            await connection.execute("PRAGMA journal_mode=WAL")
            await connection.execute("PRAGMA foreign_keys=ON")
            await connection.execute("PRAGMA busy_timeout=5000")
            for statement in _SCHEMA:
                await connection.execute(statement)
            await connection.commit()
        except Exception:
            await connection.close()
            raise
        self._conn = connection
        self._lock = asyncio.Lock()
        log.info("Database ready at %s", self.path)

    async def close(self) -> None:
        connection = self._conn
        self._conn = None
        self._lock = None
        if connection is not None:
            await connection.close()

    async def create_task(
        self,
        *,
        guild_id: int,
        title: str,
        details: str | None,
        assignee_id: int | None,
        assignee_name: str | None,
        source: str,
        created_by_id: int | None,
    ) -> tuple[Task, bool]:
        """Insert a pending task. Returns the existing row when the title is already open."""

        cleaned_title = _clean(title, 200)
        if cleaned_title is None or len(cleaned_title) < 3:
            raise ValueError("title is too short")
        if source not in {"manual", "digest"}:
            raise ValueError("invalid task source")
        if assignee_id is not None and assignee_id <= 0:
            assignee_id = None
        async with self._held_lock():
            title_norm = normalize_text(cleaned_title)
            existing = await self._find_pending_unlocked(guild_id, title_norm)
            if existing is None:
                existing = await self._find_similar_pending_unlocked(guild_id, cleaned_title)
            if existing is not None:
                return existing, False
            created_at = utc_iso()
            async with self._connection.execute(
                """
                INSERT INTO tasks (
                    guild_id, title, title_norm, details, assignee_id, assignee_name,
                    status, source, created_at, created_by_id
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)
                """,
                (
                    guild_id,
                    cleaned_title,
                    normalize_text(cleaned_title),
                    _clean(details, 1000),
                    assignee_id,
                    _clean(assignee_name, 80),
                    source,
                    created_at,
                    created_by_id,
                ),
            ) as cursor:
                task_id = int(cursor.lastrowid or 0)
            await self._connection.commit()
            created = await self._get_task_unlocked(guild_id, task_id)
            if created is None:
                raise RuntimeError("task insert did not return a row")
            return created, True

    async def get_task(self, guild_id: int, task_id: int) -> Task | None:
        async with self._held_lock():
            return await self._get_task_unlocked(guild_id, task_id)

    async def complete_task(self, guild_id: int, task_id: int) -> Task | None:
        """Mark a task completed. Already-completed rows are returned unchanged."""

        async with self._held_lock():
            current = await self._get_task_unlocked(guild_id, task_id)
            if current is None or current.status == "completed":
                return current
            await self._connection.execute(
                """
                UPDATE tasks
                SET status = 'completed', completed_at = ?
                WHERE id = ? AND guild_id = ? AND status = 'pending'
                """,
                (utc_iso(), task_id, guild_id),
            )
            await self._connection.commit()
            return await self._get_task_unlocked(guild_id, task_id)

    async def rename_task(self, guild_id: int, task_id: int, title: str) -> Task | None:
        """Replace a pending title. Leaves the row unchanged when the new title is already open."""

        cleaned = _clean(title, 160)
        if cleaned is None or len(cleaned) < 3:
            return None
        async with self._held_lock():
            current = await self._get_task_unlocked(guild_id, task_id)
            if current is None or current.status != "pending":
                return current
            title_norm = normalize_text(cleaned)
            exact = await self._find_pending_unlocked(guild_id, title_norm)
            if exact is not None and exact.id != task_id:
                return current
            similar = await self._find_similar_pending_unlocked(guild_id, cleaned)
            if similar is not None and similar.id != task_id:
                return current
            await self._connection.execute(
                """
                UPDATE tasks
                SET title = ?, title_norm = ?, details = NULL
                WHERE id = ? AND guild_id = ? AND status = 'pending'
                """,
                (cleaned, title_norm, task_id, guild_id),
            )
            await self._connection.commit()
            return await self._get_task_unlocked(guild_id, task_id)

    async def list_tasks(
        self,
        guild_id: int,
        *,
        status: str | None = None,
        assignee_id: int | None = None,
        limit: int = 50,
        oldest_first: bool = True,
    ) -> list[Task]:
        if status not in {None, "pending", "completed"}:
            raise ValueError("invalid status")
        clauses = ["guild_id = ?"]
        params: list[object] = [guild_id]
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if assignee_id is not None:
            clauses.append("assignee_id = ?")
            params.append(assignee_id)
        if status == "completed":
            order_by = "completed_at DESC, id DESC"
        elif oldest_first:
            order_by = "created_at ASC, id ASC"
        else:
            order_by = "created_at DESC, id DESC"
        params.append(max(1, limit))
        query = f"SELECT * FROM tasks WHERE {' AND '.join(clauses)} ORDER BY {order_by} LIMIT ?"
        async with self._held_lock():
            async with self._connection.execute(query, params) as cursor:
                rows = await cursor.fetchall()
        return [_task_from_row(row) for row in rows]

    async def count_tasks(
        self,
        guild_id: int,
        *,
        status: str | None = None,
        assignee_id: int | None = None,
    ) -> int:
        if status not in {None, "pending", "completed"}:
            raise ValueError("invalid status")
        clauses = ["guild_id = ?"]
        params: list[object] = [guild_id]
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if assignee_id is not None:
            clauses.append("assignee_id = ?")
            params.append(assignee_id)
        query = f"SELECT COUNT(*) AS total FROM tasks WHERE {' AND '.join(clauses)}"
        async with self._held_lock():
            async with self._connection.execute(query, params) as cursor:
                row = await cursor.fetchone()
        return int(row["total"]) if row is not None else 0

    async def search_pending_tasks(self, guild_id: int, query: str, *, limit: int = 25) -> list[Task]:
        tasks = await self.list_tasks(guild_id, status="pending", limit=100, oldest_first=False)
        needle = query.strip().casefold()
        if not needle:
            return tasks[:limit]
        matched = [
            task
            for task in tasks
            if needle in f"{task.id} {task.title} {task.assignee_name or ''}".casefold()
        ]
        return matched[:limit]

    async def list_completed_since(self, guild_id: int, since_iso: str, *, limit: int = 5) -> list[Task]:
        async with self._held_lock():
            async with self._connection.execute(
                """
                SELECT * FROM tasks
                WHERE guild_id = ? AND status = 'completed' AND completed_at >= ?
                ORDER BY completed_at DESC
                LIMIT ?
                """,
                (guild_id, since_iso, max(1, limit)),
            ) as cursor:
                rows = await cursor.fetchall()
        return [_task_from_row(row) for row in rows]

    async def create_decision(
        self,
        *,
        guild_id: int,
        summary: str,
        context: str | None,
        source: str,
        created_by_id: int | None,
    ) -> tuple[Decision, bool]:
        """Insert a decision unless a very similar one was recorded in the last 30 days."""

        cleaned = _clean(summary, 300)
        if cleaned is None or len(cleaned) < 6:
            raise ValueError("decision summary is too short")
        if source not in {"manual", "digest"}:
            raise ValueError("invalid decision source")
        cutoff = utc_iso(datetime.now(timezone.utc) - timedelta(days=30))
        async with self._held_lock():
            recent = await self._decisions_since_unlocked(guild_id, cutoff, limit=100, newest_first=True)
            for existing in recent:
                if similar_text(cleaned, existing.summary):
                    return existing, False
            async with self._connection.execute(
                """
                INSERT INTO decisions (
                    guild_id, summary, summary_norm, context, source, created_at, created_by_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    guild_id,
                    cleaned,
                    normalize_text(cleaned),
                    _clean(context, 1000),
                    source,
                    utc_iso(),
                    created_by_id,
                ),
            ) as cursor:
                decision_id = int(cursor.lastrowid or 0)
            await self._connection.commit()
            created = await self._get_decision_unlocked(guild_id, decision_id)
            if created is None:
                raise RuntimeError("decision insert did not return a row")
            return created, True

    async def list_decisions_since(
        self,
        guild_id: int,
        since_iso: str,
        *,
        limit: int = 20,
        newest_first: bool = False,
    ) -> list[Decision]:
        async with self._held_lock():
            return await self._decisions_since_unlocked(
                guild_id,
                since_iso,
                limit=limit,
                newest_first=newest_first,
            )

    async def create_question(self, *, guild_id: int, prompt: str) -> tuple[Question, bool]:
        """Insert an open question unless a very similar one is already open."""

        cleaned = _clean(prompt, 240)
        if cleaned is None or len(cleaned) < 8 or "?" not in cleaned:
            raise ValueError("question is too short")
        async with self._held_lock():
            existing = await self._find_open_question_unlocked(guild_id, normalize_text(cleaned))
            if existing is None:
                existing = await self._find_similar_question_unlocked(guild_id, cleaned)
            if existing is not None:
                return existing, False
            async with self._connection.execute(
                """
                INSERT INTO questions (guild_id, prompt, prompt_norm, status, source, created_at)
                VALUES (?, ?, ?, 'open', 'digest', ?)
                """,
                (guild_id, cleaned, normalize_text(cleaned), utc_iso()),
            ) as cursor:
                question_id = int(cursor.lastrowid or 0)
            await self._connection.commit()
            created = await self._get_question_unlocked(guild_id, question_id)
            if created is None:
                raise RuntimeError("question insert did not return a row")
            return created, True

    async def answer_question(self, guild_id: int, question_id: int) -> Question | None:
        async with self._held_lock():
            current = await self._get_question_unlocked(guild_id, question_id)
            if current is None or current.status == "answered":
                return current
            await self._connection.execute(
                """
                UPDATE questions
                SET status = 'answered', answered_at = ?
                WHERE id = ? AND guild_id = ? AND status = 'open'
                """,
                (utc_iso(), question_id, guild_id),
            )
            await self._connection.commit()
            return await self._get_question_unlocked(guild_id, question_id)

    async def rename_question(self, guild_id: int, question_id: int, prompt: str) -> Question | None:
        cleaned = _clean(prompt, 240)
        if cleaned is None or len(cleaned) < 8 or "?" not in cleaned:
            return None
        async with self._held_lock():
            current = await self._get_question_unlocked(guild_id, question_id)
            if current is None or current.status != "open":
                return current
            await self._connection.execute(
                """
                UPDATE questions
                SET prompt = ?, prompt_norm = ?
                WHERE id = ? AND guild_id = ? AND status = 'open'
                """,
                (cleaned, normalize_text(cleaned), question_id, guild_id),
            )
            await self._connection.commit()
            return await self._get_question_unlocked(guild_id, question_id)

    async def list_questions(
        self,
        guild_id: int,
        *,
        status: str = "open",
        limit: int = 50,
    ) -> list[Question]:
        if status not in {"open", "answered"}:
            raise ValueError("invalid question status")
        order_by = "created_at ASC, id ASC" if status == "open" else "answered_at DESC, id DESC"
        async with self._held_lock():
            async with self._connection.execute(
                f"""
                SELECT * FROM questions
                WHERE guild_id = ? AND status = ?
                ORDER BY {order_by}
                LIMIT ?
                """,
                (guild_id, status, max(1, limit)),
            ) as cursor:
                rows = await cursor.fetchall()
        return [_question_from_row(row) for row in rows]

    async def list_answered_since(self, guild_id: int, since_iso: str, *, limit: int = 8) -> list[Question]:
        async with self._held_lock():
            async with self._connection.execute(
                """
                SELECT * FROM questions
                WHERE guild_id = ? AND status = 'answered' AND answered_at >= ?
                ORDER BY answered_at DESC
                LIMIT ?
                """,
                (guild_id, since_iso, max(1, limit)),
            ) as cursor:
                rows = await cursor.fetchall()
        return [_question_from_row(row) for row in rows]

    async def has_job_roundup(self, guild_id: int, week_start: str) -> bool:
        async with self._held_lock():
            async with self._connection.execute(
                """
                SELECT 1 FROM job_roundups
                WHERE guild_id = ? AND week_start = ?
                LIMIT 1
                """,
                (guild_id, week_start),
            ) as cursor:
                row = await cursor.fetchone()
        return row is not None

    async def log_job_roundup(
        self,
        *,
        guild_id: int,
        channel_id: int,
        week_start: str,
        job_count: int,
    ) -> None:
        async with self._held_lock():
            await self._connection.execute(
                """
                INSERT INTO job_roundups (guild_id, channel_id, week_start, posted_at, job_count)
                VALUES (?, ?, ?, ?, ?)
                """,
                (guild_id, channel_id, week_start, utc_iso(), job_count),
            )
            await self._connection.commit()

    async def has_scheduled_digest(self, guild_id: int, local_date: str) -> bool:
        async with self._held_lock():
            async with self._connection.execute(
                """
                SELECT 1 FROM digest_logs
                WHERE guild_id = ? AND local_date = ? AND trigger = 'scheduled'
                LIMIT 1
                """,
                (guild_id, local_date),
            ) as cursor:
                row = await cursor.fetchone()
        return row is not None

    async def log_digest(
        self,
        *,
        guild_id: int,
        channel_id: int | None,
        local_date: str,
        window_start: str,
        window_end: str,
        lookback_hours: int,
        message_count: int,
        model: str,
        used_fallback: bool,
        summary_preview: str,
        trigger: str,
    ) -> None:
        if trigger not in {"scheduled", "manual"}:
            raise ValueError("invalid digest trigger")
        async with self._held_lock():
            await self._connection.execute(
                """
                INSERT INTO digest_logs (
                    guild_id, channel_id, generated_at, local_date, window_start, window_end,
                    lookback_hours, message_count, model, used_fallback, summary_preview, trigger
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    guild_id,
                    channel_id,
                    utc_iso(),
                    local_date,
                    window_start,
                    window_end,
                    lookback_hours,
                    message_count,
                    model[:120],
                    1 if used_fallback else 0,
                    _clean(summary_preview, 240),
                    trigger,
                ),
            )
            await self._connection.commit()

    def _held_lock(self) -> asyncio.Lock:
        if self._lock is None or self._conn is None:
            raise RuntimeError("Database is not connected")
        return self._lock

    @property
    def _connection(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database is not connected")
        return self._conn

    async def _get_task_unlocked(self, guild_id: int, task_id: int) -> Task | None:
        async with self._connection.execute(
            "SELECT * FROM tasks WHERE guild_id = ? AND id = ?",
            (guild_id, task_id),
        ) as cursor:
            row = await cursor.fetchone()
        return _task_from_row(row) if row is not None else None

    async def _find_pending_unlocked(self, guild_id: int, title_norm: str) -> Task | None:
        async with self._connection.execute(
            """
            SELECT * FROM tasks
            WHERE guild_id = ? AND status = 'pending' AND title_norm = ?
            ORDER BY id ASC
            LIMIT 1
            """,
            (guild_id, title_norm),
        ) as cursor:
            row = await cursor.fetchone()
        return _task_from_row(row) if row is not None else None

    async def _find_similar_pending_unlocked(self, guild_id: int, title: str) -> Task | None:
        async with self._connection.execute(
            """
            SELECT * FROM tasks
            WHERE guild_id = ? AND status = 'pending'
            ORDER BY id DESC
            LIMIT 200
            """,
            (guild_id,),
        ) as cursor:
            rows = await cursor.fetchall()
        for row in rows:
            task = _task_from_row(row)
            if similar_text(title, task.title):
                return task
        return None

    async def _get_question_unlocked(self, guild_id: int, question_id: int) -> Question | None:
        async with self._connection.execute(
            "SELECT * FROM questions WHERE guild_id = ? AND id = ?",
            (guild_id, question_id),
        ) as cursor:
            row = await cursor.fetchone()
        return _question_from_row(row) if row is not None else None

    async def _find_open_question_unlocked(self, guild_id: int, prompt_norm: str) -> Question | None:
        async with self._connection.execute(
            """
            SELECT * FROM questions
            WHERE guild_id = ? AND status = 'open' AND prompt_norm = ?
            ORDER BY id ASC
            LIMIT 1
            """,
            (guild_id, prompt_norm),
        ) as cursor:
            row = await cursor.fetchone()
        return _question_from_row(row) if row is not None else None

    async def _find_similar_question_unlocked(self, guild_id: int, prompt: str) -> Question | None:
        async with self._connection.execute(
            """
            SELECT * FROM questions
            WHERE guild_id = ? AND status = 'open'
            ORDER BY id DESC
            LIMIT 200
            """,
            (guild_id,),
        ) as cursor:
            rows = await cursor.fetchall()
        for row in rows:
            question = _question_from_row(row)
            if similar_text(prompt, question.prompt):
                return question
        return None

    async def _get_decision_unlocked(self, guild_id: int, decision_id: int) -> Decision | None:
        async with self._connection.execute(
            "SELECT * FROM decisions WHERE guild_id = ? AND id = ?",
            (guild_id, decision_id),
        ) as cursor:
            row = await cursor.fetchone()
        return _decision_from_row(row) if row is not None else None

    async def _decisions_since_unlocked(
        self,
        guild_id: int,
        since_iso: str,
        *,
        limit: int,
        newest_first: bool,
    ) -> list[Decision]:
        order_by = "id DESC" if newest_first else "id ASC"
        async with self._connection.execute(
            f"""
            SELECT * FROM decisions
            WHERE guild_id = ? AND created_at >= ?
            ORDER BY {order_by}
            LIMIT ?
            """,
            (guild_id, since_iso, max(1, limit)),
        ) as cursor:
            rows = await cursor.fetchall()
        return [_decision_from_row(row) for row in rows]


def _task_from_row(row: aiosqlite.Row) -> Task:
    return Task(
        id=int(row["id"]),
        guild_id=int(row["guild_id"]),
        title=str(row["title"]),
        details=row["details"],
        assignee_id=row["assignee_id"],
        assignee_name=row["assignee_name"],
        status=str(row["status"]),
        source=str(row["source"]),
        created_at=str(row["created_at"]),
        completed_at=row["completed_at"],
        created_by_id=row["created_by_id"],
    )


def _question_from_row(row: aiosqlite.Row) -> Question:
    return Question(
        id=int(row["id"]),
        guild_id=int(row["guild_id"]),
        prompt=str(row["prompt"]),
        status=str(row["status"]),
        source=str(row["source"]),
        created_at=str(row["created_at"]),
        answered_at=row["answered_at"],
    )


def _decision_from_row(row: aiosqlite.Row) -> Decision:
    return Decision(
        id=int(row["id"]),
        guild_id=int(row["guild_id"]),
        summary=str(row["summary"]),
        context=row["context"],
        source=str(row["source"]),
        created_at=str(row["created_at"]),
        created_by_id=row["created_by_id"],
    )
