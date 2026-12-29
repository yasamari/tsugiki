"""Persistent SQLite state store for tsugiki directory watcher."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from tsugiki.models import SyoboiMatch, TSMetadata


@dataclass(slots=True)
class RecordingRow:
    path: Path
    file_size: int
    mtime: float
    service_id: int | None
    service_name: str | None
    event_name: str | None
    start_time_iso: str | None
    has_caption: bool
    caption_count: int
    audio_available: bool
    tid: int | None
    episode_count: int | None
    syoboi_title: str | None
    syoboi_ch_id: int | None
    syoboi_ch_name: str | None
    start_delta_seconds: float | None
    status: str  # "indexed" | "no_match" | "injected" | "output" | "failed" | "excluded"
    output_path: str | None
    source_used: str | None
    error_message: str | None
    retry_count: int
    updated_at: float


SCHEMA_VERSION = 2


class StateStore:
    """SQLite database tracking indexed TS files, Syoboi matches, and completed injections."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> StateStore:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS recordings (
                path TEXT PRIMARY KEY,
                file_size INTEGER NOT NULL,
                mtime REAL NOT NULL,
                service_id INTEGER,
                service_name TEXT,
                event_name TEXT,
                start_time_iso TEXT,
                has_caption INTEGER NOT NULL,
                caption_count INTEGER NOT NULL,
                audio_available INTEGER NOT NULL DEFAULT 1,
                tid INTEGER,
                episode_count INTEGER,
                syoboi_title TEXT,
                syoboi_ch_id INTEGER,
                syoboi_ch_name TEXT,
                start_delta_seconds REAL,
                status TEXT NOT NULL,
                output_path TEXT,
                source_used TEXT,
                error_message TEXT,
                retry_count INTEGER NOT NULL DEFAULT 0,
                updated_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_recordings_tid_count
                ON recordings (tid, episode_count);
            CREATE INDEX IF NOT EXISTS idx_recordings_status
                ON recordings (status);
            """
        )
        cols = {row[1] for row in self._conn.execute("PRAGMA table_info(recordings)").fetchall()}
        if "audio_available" not in cols:
            self._conn.execute(
                "ALTER TABLE recordings ADD COLUMN audio_available INTEGER NOT NULL DEFAULT 1"
            )

        cur_ver = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
        if cur_ver < SCHEMA_VERSION:
            # Invalidate non-injected rows so improved caption/station detection re-evaluates them
            # on upgrade without losing completed injection history.
            if cur_ver > 0 or self._conn.execute("SELECT 1 FROM recordings LIMIT 1").fetchone():
                self._conn.execute(
                    "UPDATE recordings SET file_size = -1 WHERE status NOT IN ('injected', 'output')"
                )
            self._conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
        self._conn.commit()

    def get(self, path: Path) -> RecordingRow | None:
        row = self._conn.execute(
            """
            SELECT path, file_size, mtime, service_id, service_name, event_name, start_time_iso,
                   has_caption, caption_count, audio_available, tid, episode_count, syoboi_title,
                   syoboi_ch_id, syoboi_ch_name, start_delta_seconds, status, output_path,
                   source_used, error_message, retry_count, updated_at
            FROM recordings WHERE path = ?
            """,
            (str(path.resolve()),),
        ).fetchone()
        return self._to_row(row) if row else None

    def is_unchanged(self, path: Path, size: int, mtime: float) -> bool:
        rec = self.get(path)
        if rec is None or rec.status == "lookup_error":
            return False
        return rec.file_size == size and abs(rec.mtime - mtime) < 0.01

    def upsert_indexed(
        self,
        meta: TSMetadata,
        match: SyoboiMatch | None,
        *,
        mtime: float,
        status: str | None = None,
        error_message: str | None = None,
    ) -> RecordingRow:
        resolved = str(meta.path.resolve())
        existing = self.get(meta.path)
        if status is None:
            if existing and existing.status in ("injected", "output"):
                status = existing.status
            else:
                status = "indexed" if match is not None else "no_match"

        now = time.time()
        self._conn.execute(
            """
            INSERT INTO recordings (
                path, file_size, mtime, service_id, service_name, event_name, start_time_iso,
                has_caption, caption_count, audio_available, tid, episode_count, syoboi_title,
                syoboi_ch_id, syoboi_ch_name, start_delta_seconds, status, output_path,
                source_used, error_message, retry_count, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(path) DO UPDATE SET
                file_size=excluded.file_size,
                mtime=excluded.mtime,
                service_id=excluded.service_id,
                service_name=excluded.service_name,
                event_name=excluded.event_name,
                start_time_iso=excluded.start_time_iso,
                has_caption=excluded.has_caption,
                caption_count=excluded.caption_count,
                audio_available=excluded.audio_available,
                tid=excluded.tid,
                episode_count=excluded.episode_count,
                syoboi_title=excluded.syoboi_title,
                syoboi_ch_id=excluded.syoboi_ch_id,
                syoboi_ch_name=excluded.syoboi_ch_name,
                start_delta_seconds=excluded.start_delta_seconds,
                status=excluded.status,
                error_message=excluded.error_message,
                updated_at=excluded.updated_at
            """,
            (
                resolved,
                meta.file_size,
                mtime,
                meta.program_number,
                meta.service_name,
                meta.event_name,
                meta.start_time.isoformat() if meta.start_time else None,
                1 if meta.has_caption else 0,
                meta.caption_main_body_count,
                1 if meta.audio_available else 0,
                match.tid if match else None,
                match.count if match else None,
                match.title if match else None,
                match.ch_id if match else None,
                match.ch_name if match else None,
                match.start_delta_seconds if match else None,
                status,
                existing.output_path if existing else None,
                existing.source_used if existing else None,
                error_message,
                existing.retry_count if existing else 0,
                now,
            ),
        )
        self._conn.commit()
        rec = self.get(meta.path)
        assert rec is not None
        return rec

    def mark_injected(self, target_path: Path, output_path: Path, source_path: Path) -> None:
        now = time.time()
        res_target = str(target_path.resolve())
        res_out = str(output_path.resolve())
        res_src = str(source_path.resolve())
        stat = output_path.stat()

        self._conn.execute(
            """
            UPDATE recordings
            SET status = 'injected',
                output_path = ?,
                source_used = ?,
                error_message = NULL,
                updated_at = ?
            WHERE path = ?
            """,
            (res_out, res_src, now, res_target),
        )

        if res_out == res_target:
            self._conn.execute(
                """
                UPDATE recordings
                SET file_size = ?, mtime = ?, has_caption = 1, status = 'injected', updated_at = ?
                WHERE path = ?
                """,
                (stat.st_size, stat.st_mtime, now, res_target),
            )
        else:
            self._conn.execute(
                """
                INSERT INTO recordings (
                    path, file_size, mtime, service_id, service_name, event_name, start_time_iso,
                    has_caption, caption_count, audio_available, tid, episode_count, syoboi_title,
                    syoboi_ch_id, syoboi_ch_name, start_delta_seconds, status, output_path,
                    source_used, error_message, retry_count, updated_at
                )
                SELECT ?, ?, ?, service_id, service_name, event_name, start_time_iso,
                       1, caption_count, audio_available, tid, episode_count, syoboi_title,
                       syoboi_ch_id, syoboi_ch_name, start_delta_seconds, 'output', ?, ?,
                       NULL, 0, ?
                FROM recordings WHERE path = ?
                ON CONFLICT(path) DO UPDATE SET
                    file_size=excluded.file_size,
                    mtime=excluded.mtime,
                    has_caption=1,
                    status='output',
                    updated_at=excluded.updated_at
                """,
                (res_out, stat.st_size, stat.st_mtime, res_out, res_src, now, res_target),
            )
        self._conn.commit()

    def mark_failed(self, target_path: Path, error: str) -> None:
        self._conn.execute(
            """
            UPDATE recordings
            SET status = 'failed',
                error_message = ?,
                retry_count = retry_count + 1,
                updated_at = ?
            WHERE path = ?
            """,
            (error, time.time(), str(target_path.resolve())),
        )
        self._conn.commit()

    def find_by_episode(self, tid: int, count: int) -> list[RecordingRow]:
        rows = self._conn.execute(
            """
            SELECT path, file_size, mtime, service_id, service_name, event_name, start_time_iso,
                   has_caption, caption_count, audio_available, tid, episode_count, syoboi_title,
                   syoboi_ch_id, syoboi_ch_name, start_delta_seconds, status, output_path,
                   source_used, error_message, retry_count, updated_at
            FROM recordings
            WHERE tid = ? AND episode_count = ? AND status != 'output'
            ORDER BY updated_at ASC
            """,
            (tid, count),
        ).fetchall()
        return [self._to_row(r) for r in rows]

    def list_pending_episodes(self) -> list[tuple[int, int]]:
        """Return all `(tid, episode_count)` pairs that have both a captioned and an uncaptioned recording."""
        rows = self._conn.execute(
            """
            SELECT DISTINCT t.tid, t.episode_count
            FROM recordings t
            JOIN recordings s
              ON t.tid = s.tid AND t.episode_count = s.episode_count
            WHERE t.tid IS NOT NULL
              AND t.episode_count IS NOT NULL
              AND t.has_caption = 0
              AND t.status IN ('indexed', 'failed')
              AND t.retry_count < 3
              AND s.has_caption = 1
              AND s.status IN ('indexed', 'injected')
            """
        ).fetchall()
        return [(int(r[0]), int(r[1])) for r in rows]

    def prune_missing_files(self) -> int:
        rows = self._conn.execute("SELECT path FROM recordings").fetchall()
        missing = [r[0] for r in rows if not Path(r[0]).exists()]
        if missing:
            self._conn.executemany("DELETE FROM recordings WHERE path = ?", [(p,) for p in missing])
            self._conn.commit()
        return len(missing)

    @staticmethod
    def _to_row(r: tuple) -> RecordingRow:
        return RecordingRow(
            path=Path(r[0]),
            file_size=int(r[1]),
            mtime=float(r[2]),
            service_id=r[3],
            service_name=r[4],
            event_name=r[5],
            start_time_iso=r[6],
            has_caption=bool(r[7]),
            caption_count=int(r[8]),
            audio_available=bool(r[9]),
            tid=r[10],
            episode_count=r[11],
            syoboi_title=r[12],
            syoboi_ch_id=r[13],
            syoboi_ch_name=r[14],
            start_delta_seconds=r[15],
            status=r[16],
            output_path=r[17],
            source_used=r[18],
            error_message=r[19],
            retry_count=int(r[20]),
            updated_at=float(r[21]),
        )
