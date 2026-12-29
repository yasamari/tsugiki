"""Syoboi Calendar (しょぼいカレンダー) API client and ServiceId-based program resolver.

Uses the bundled `channels.json` station table (from SlashNephy/kotatsu, MIT License)
to map an ARIB MPEG-TS `ServiceId` (`program_number`) directly to a Syoboi Calendar
`ChID`, then batches `ProgLookup` (multi-ChID + wide Range) and `TitleLookup`
(multi-TID) queries backed by a normalized SQLite cache.
"""

from __future__ import annotations

import importlib.resources
import json
import logging
import sqlite3
import time
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from tsugiki.models import SyoboiMatch, TSMetadata

logger = logging.getLogger(__name__)

SYOBOI_DB_URL = "https://cal.syoboi.jp/db.php"
USER_AGENT = "tsugiki/0.1.0"

JST = timezone(timedelta(hours=9))
DT_FMT = "%Y-%m-%d %H:%M:%S"

SEARCH_RANGE_MINUTES = 30
TARGET_TOLERANCE_SECONDS = 10 * 60
TITLE_CACHE_DAYS = 30
PAST_PROGRAM_THRESHOLD_DAYS = 7
PAST_PROGRAM_CACHE_DAYS = 30
PREFETCH_MAX_SPAN_DAYS = 30
PREFETCH_MERGE_GAP_DAYS = 7
PREFETCH_PADDING_HOURS = 1
PROGLOOKUP_SPLIT_THRESHOLD = 4500
TITLELOOKUP_BATCH_SIZE = 100


@dataclass(frozen=True, slots=True)
class SyoboiStation:
    """Single station mapping from `channels.json`: ServiceId -> Syoboi ChID."""

    ch_id: int
    service_id: int
    name: str
    is_reference: bool = True


@dataclass(slots=True)
class SyoboiProgram:
    pid: int
    tid: int
    ch_id: int
    st_time: datetime
    ed_time: datetime
    count: int | None
    subtitle: str
    st_subtitle: str


@dataclass(frozen=True, slots=True)
class SyoboiResolution:
    """Outcome of resolving a single recording against Syoboi Calendar."""

    match: SyoboiMatch | None
    error: str | None = None


def load_station_table(
    extra_service_ch_ids: dict[int, int] | None = None,
    table_path: Path | None = None,
) -> dict[int, SyoboiStation]:
    """Load `{service_id: SyoboiStation}` from bundled `channels.json` plus optional overrides."""
    if table_path is not None:
        raw_text = table_path.read_text(encoding="utf-8-sig")
    else:
        raw_text = (
            importlib.resources.files("tsugiki.data")
            .joinpath("channels.json")
            .read_text(encoding="utf-8-sig")
        )

    payload = json.loads(raw_text)
    channels = payload.get("channels", []) if isinstance(payload, dict) else []

    stations: dict[int, SyoboiStation] = {}
    for entry in channels:
        if not isinstance(entry, dict):
            continue
        syobocal_id = entry.get("syobocalId")
        if syobocal_id is None:
            continue
        ch_id = int(syobocal_id)
        name = str(entry.get("name") or f"ChID:{ch_id}").strip()
        for raw_sid in entry.get("serviceIds") or []:
            service_id = int(raw_sid)
            stations[service_id] = SyoboiStation(
                ch_id=ch_id,
                service_id=service_id,
                name=name,
                is_reference=True,
            )

    if extra_service_ch_ids:
        for sid, cid in extra_service_ch_ids.items():
            existing = stations.get(sid)
            name = existing.name if existing and existing.ch_id == cid else f"ChID:{cid}"
            stations[int(sid)] = SyoboiStation(
                ch_id=int(cid),
                service_id=int(sid),
                name=name,
                is_reference=True,
            )

    return stations


def _now_jst_naive() -> datetime:
    return datetime.now(JST).replace(tzinfo=None)


def _plan_fetch_windows(
    targets: Sequence[tuple[int, datetime]],
    *,
    max_span_days: int = PREFETCH_MAX_SPAN_DAYS,
    merge_gap_days: int = PREFETCH_MERGE_GAP_DAYS,
    padding_hours: int = PREFETCH_PADDING_HOURS,
) -> list[tuple[list[int], datetime, datetime]]:
    """Cluster `(ch_id, start_time)` targets into wide multi-channel fetch windows."""
    if not targets:
        return []

    ordered = sorted(targets, key=lambda item: item[1])
    max_span = timedelta(days=max_span_days)
    merge_gap = timedelta(days=merge_gap_days)
    padding = timedelta(hours=padding_hours)

    clusters: list[tuple[set[int], datetime, datetime]] = []
    cur_chs: set[int] = {ordered[0][0]}
    cur_min = ordered[0][1]
    cur_max = ordered[0][1]

    for ch_id, dt in ordered[1:]:
        if (dt - cur_max) <= merge_gap and (dt - cur_min) <= max_span:
            cur_chs.add(ch_id)
            if dt > cur_max:
                cur_max = dt
        else:
            clusters.append((cur_chs, cur_min, cur_max))
            cur_chs = {ch_id}
            cur_min = dt
            cur_max = dt
    clusters.append((cur_chs, cur_min, cur_max))

    windows: list[tuple[list[int], datetime, datetime]] = []
    for chs, min_dt, max_dt in clusters:
        win_start = min_dt.replace(hour=0, minute=0, second=0, microsecond=0) - padding
        win_end = max_dt.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(days=1) + padding
        windows.append((sorted(chs), win_start, win_end))
    return windows


class SyoboiClient:
    """Cached, rate-limited batch client for `cal.syoboi.jp/db.php`."""

    def __init__(
        self,
        cache_db_path: Path | None = None,
        *,
        cache_ttl_hours: int = 24,
        service_ch_ids: dict[int, int] | None = None,
        request_interval_seconds: float = 5.0,
        tolerance_seconds: int = TARGET_TOLERANCE_SECONDS,
        timeout: float = 15.0,
    ) -> None:
        self.cache_ttl_seconds = cache_ttl_hours * 3600
        self.request_interval_seconds = max(0.0, request_interval_seconds)
        self.tolerance_seconds = tolerance_seconds
        self.stations = load_station_table(extra_service_ch_ids=service_ch_ids)
        self._last_request_at: float | None = None

        self._http = httpx.Client(
            headers={"User-Agent": USER_AGENT},
            timeout=timeout,
            follow_redirects=True,
        )
        self._conn = sqlite3.connect(str(cache_db_path) if cache_db_path else ":memory:")
        self._init_cache_tables()

    def close(self) -> None:
        self._http.close()
        self._conn.close()

    def __enter__(self) -> SyoboiClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _init_cache_tables(self) -> None:
        self._conn.executescript(
            """
            DROP TABLE IF EXISTS syoboi_prog_cache;
            CREATE TABLE IF NOT EXISTS syoboi_programs (
                pid INTEGER PRIMARY KEY,
                tid INTEGER NOT NULL,
                ch_id INTEGER NOT NULL,
                st_time TEXT NOT NULL,
                ed_time TEXT NOT NULL,
                count INTEGER,
                subtitle TEXT NOT NULL,
                st_subtitle TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_syoboi_programs_ch_st
                ON syoboi_programs (ch_id, st_time);
            CREATE TABLE IF NOT EXISTS syoboi_prog_ranges (
                ch_id INTEGER NOT NULL,
                range_start TEXT NOT NULL,
                range_end TEXT NOT NULL,
                fetched_at REAL NOT NULL,
                PRIMARY KEY (ch_id, range_start, range_end)
            );
            CREATE TABLE IF NOT EXISTS syoboi_titles (
                tid INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                short_title TEXT NOT NULL,
                fetched_at REAL NOT NULL
            );
            """
        )
        self._conn.commit()

    def _throttle(self) -> None:
        if self._last_request_at is None or self.request_interval_seconds <= 0:
            return
        wait = self.request_interval_seconds - (time.monotonic() - self._last_request_at)
        if wait > 0:
            logger.debug("Throttling Syoboi Calendar request for %.1fs", wait)
            time.sleep(wait)

    def _request_xml(self, params: dict[str, str]) -> ET.Element:
        """Fetch XML from `cal.syoboi.jp/db.php`, checking `<Result><Code>` with retry on transient errors."""
        last_err: Exception | None = None
        for attempt in range(4):
            self._throttle()
            try:
                self._last_request_at = time.monotonic()
                resp = self._http.get(SYOBOI_DB_URL, params=params)
                if resp.status_code in (429, 500, 502, 503, 504):
                    raise httpx.HTTPStatusError(
                        f"Syoboi HTTP {resp.status_code}",
                        request=resp.request,
                        response=resp,
                    )
                resp.raise_for_status()
                root = ET.fromstring(resp.content)
                code_el = root.find("Result/Code")
                if code_el is not None and (code_el.text or "").strip() not in ("200", "404"):
                    raise RuntimeError(f"Syoboi API returned Result/Code={code_el.text!r}")
                return root
            except (httpx.HTTPError, ET.ParseError, RuntimeError) as exc:
                last_err = exc
                wait = 2.0 * (2**attempt)
                logger.warning(
                    "Syoboi API request %s failed (attempt %d/4): %s; retrying in %.1fs",
                    params.get("Command"),
                    attempt + 1,
                    exc,
                    wait,
                )
                time.sleep(wait)
        raise RuntimeError(f"Syoboi Calendar API failed after retries: {last_err}") from last_err

    def lookup_station(
        self,
        service_id: int | None,
        *,
        onid: int | None = None,
    ) -> SyoboiStation | None:
        """Look up a `SyoboiStation` by ARIB `ServiceId` (`program_number`) and optional `ONID`.

        Handles BS4K (`ONID=11`) ServiceId collisions with BS2K (`ONID=4`) and falls back
        from subchannel ServiceIds (e.g. terrestrial `sid & ~0x07`, BS2K `102/152 -> 101/151`).
        """
        if service_id is None:
            return None

        # BS4K (ONID=11) shares numeric ServiceIds with BS2K (ONID=4):
        # 101 = NHK BSプレミアム4K (ChID=283), 211/221 = shopping 4K (not BS11/BS12).
        if onid == 11:
            if service_id in (101, 102):
                return SyoboiStation(
                    ch_id=283,
                    service_id=service_id,
                    name="NHK BSプレミアム4K",
                    is_reference=True,
                )
            if service_id in (211, 221):
                return None

        direct = self.stations.get(service_id)
        if direct is not None:
            return direct

        # Terrestrial subchannel fallback (ARIB TR-B14: primary service clears low 3 bits)
        if onid is not None and 0x7880 <= onid <= 0x7FE8:
            base_sid = service_id & ~0x07
            if base_sid != service_id and base_sid in self.stations:
                return self.stations[base_sid]

        # BS2K subchannel fallback (e.g. 102 -> 101, 152 -> 151)
        if (onid is None or onid == 4) and 100 <= service_id < 200 and (service_id % 10) in (2, 3):
            base_sid = (service_id // 10) * 10 + 1
            if base_sid in self.stations:
                return self.stations[base_sid]

        return None

    def _range_ttl_seconds(self, range_end: datetime, now_jst: datetime) -> float:
        if range_end <= now_jst - timedelta(days=PAST_PROGRAM_THRESHOLD_DAYS):
            return max(self.cache_ttl_seconds, PAST_PROGRAM_CACHE_DAYS * 86400)
        return float(self.cache_ttl_seconds)

    def _is_range_covered(
        self,
        ch_id: int,
        lo: datetime,
        hi: datetime,
        *,
        now_ts: float,
        now_jst: datetime,
    ) -> bool:
        rows = self._conn.execute(
            """
            SELECT range_end, fetched_at
            FROM syoboi_prog_ranges
            WHERE ch_id = ? AND range_start <= ? AND range_end >= ?
            """,
            (ch_id, lo.strftime(DT_FMT), hi.strftime(DT_FMT)),
        ).fetchall()
        for range_end_str, fetched_at in rows:
            try:
                range_end = datetime.strptime(str(range_end_str), DT_FMT)
            except ValueError:
                continue
            if (now_ts - float(fetched_at)) < self._range_ttl_seconds(range_end, now_jst):
                return True
        return False

    def _fetch_programs_window(
        self,
        ch_ids: list[int],
        win_start: datetime,
        win_end: datetime,
    ) -> None:
        """Fetch `ProgLookup` for `ch_ids` across `[win_start, win_end]`, splitting on 5000-item cap."""
        range_str = f"{win_start.strftime('%Y%m%d_%H%M%S')}-{win_end.strftime('%Y%m%d_%H%M%S')}"
        ch_ids_str = ",".join(str(c) for c in ch_ids)
        logger.debug("Fetching Syoboi ProgLookup ChID=%s Range=%s", ch_ids_str, range_str)

        root = self._request_xml(
            {
                "Command": "ProgLookup",
                "ChID": ch_ids_str,
                "Range": range_str,
                "JOIN": "SubTitles",
            }
        )
        items = root.findall(".//ProgItem")
        if (
            len(items) >= PROGLOOKUP_SPLIT_THRESHOLD
            and (win_end - win_start) >= timedelta(hours=2)
        ):
            mid = win_start + (win_end - win_start) / 2
            overlap = timedelta(hours=PREFETCH_PADDING_HOURS)
            logger.info(
                "ProgLookup returned %d items (>= %d) for ChID=%s Range=%s; splitting window",
                len(items),
                PROGLOOKUP_SPLIT_THRESHOLD,
                ch_ids_str,
                range_str,
            )
            self._fetch_programs_window(ch_ids, win_start, min(win_end, mid + overlap))
            self._fetch_programs_window(ch_ids, max(win_start, mid - overlap), win_end)
            return

        ch_id_set = set(ch_ids)
        upserts: list[tuple[int, int, int, str, str, int | None, str, str]] = []
        deletes: list[tuple[int]] = []

        for item in items:
            pid_text = (item.findtext("PID") or "").strip()
            if not pid_text:
                continue
            try:
                pid = int(pid_text)
            except ValueError:
                continue

            if (item.findtext("Deleted") or "0").strip() == "1":
                deletes.append((pid,))
                continue

            try:
                tid = int((item.findtext("TID") or "").strip())
                item_ch_id = int((item.findtext("ChID") or "").strip())
            except ValueError:
                continue
            if item_ch_id not in ch_id_set:
                continue

            st_str = (item.findtext("StTime") or "").strip()
            ed_str = (item.findtext("EdTime") or "").strip()
            if not st_str or not ed_str:
                continue

            count_str = (item.findtext("Count") or "").strip()
            count_val = int(count_str) if count_str.isdecimal() else None
            upserts.append(
                (
                    pid,
                    tid,
                    item_ch_id,
                    st_str,
                    ed_str,
                    count_val,
                    (item.findtext("SubTitle") or "").strip(),
                    (item.findtext("STSubTitle") or "").strip(),
                )
            )

        if deletes:
            self._conn.executemany("DELETE FROM syoboi_programs WHERE pid = ?", deletes)
        if upserts:
            self._conn.executemany(
                """
                INSERT OR REPLACE INTO syoboi_programs
                    (pid, tid, ch_id, st_time, ed_time, count, subtitle, st_subtitle)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                upserts,
            )

        now = time.time()
        start_s = win_start.strftime(DT_FMT)
        end_s = win_end.strftime(DT_FMT)
        self._conn.executemany(
            """
            INSERT OR REPLACE INTO syoboi_prog_ranges (ch_id, range_start, range_end, fetched_at)
            VALUES (?, ?, ?, ?)
            """,
            [(cid, start_s, end_s, now) for cid in ch_ids],
        )
        self._conn.commit()

    def _query_cached_programs(
        self,
        ch_id: int,
        center_jst: datetime,
        window_minutes: int = SEARCH_RANGE_MINUTES,
    ) -> list[SyoboiProgram]:
        lo = (center_jst - timedelta(minutes=window_minutes)).strftime(DT_FMT)
        hi = (center_jst + timedelta(minutes=window_minutes)).strftime(DT_FMT)
        rows = self._conn.execute(
            """
            SELECT pid, tid, ch_id, st_time, ed_time, count, subtitle, st_subtitle
            FROM syoboi_programs
            WHERE ch_id = ? AND st_time >= ? AND st_time <= ?
            """,
            (ch_id, lo, hi),
        ).fetchall()

        progs: list[SyoboiProgram] = []
        for pid, tid, cid, st_str, ed_str, count_val, subtitle, st_subtitle in rows:
            try:
                st = datetime.strptime(str(st_str), DT_FMT)
                ed = datetime.strptime(str(ed_str), DT_FMT)
            except ValueError:
                continue
            progs.append(
                SyoboiProgram(
                    pid=int(pid),
                    tid=int(tid),
                    ch_id=int(cid),
                    st_time=st,
                    ed_time=ed,
                    count=int(count_val) if count_val is not None else None,
                    subtitle=str(subtitle or ""),
                    st_subtitle=str(st_subtitle or ""),
                )
            )
        return progs

    def get_titles(self, tids: Iterable[int]) -> dict[int, str]:
        """Return `{tid: title}` from 30-day cache, batch-fetching missing TIDs (up to 100/request)."""
        unique_tids = sorted({int(t) for t in tids})
        if not unique_tids:
            return {}

        now = time.time()
        ttl = TITLE_CACHE_DAYS * 86400
        titles: dict[int, str] = {}
        missing: list[int] = []

        placeholders = ",".join("?" for _ in unique_tids)
        rows = self._conn.execute(
            f"SELECT tid, title, fetched_at FROM syoboi_titles WHERE tid IN ({placeholders})",
            unique_tids,
        ).fetchall()
        cached = {int(tid): (str(title), float(fetched_at)) for tid, title, fetched_at in rows}

        for tid in unique_tids:
            entry = cached.get(tid)
            if entry is not None and (now - entry[1]) < ttl:
                titles[tid] = entry[0]
            else:
                missing.append(tid)

        for offset in range(0, len(missing), TITLELOOKUP_BATCH_SIZE):
            batch = missing[offset : offset + TITLELOOKUP_BATCH_SIZE]
            try:
                root = self._request_xml(
                    {
                        "Command": "TitleLookup",
                        "TID": ",".join(str(t) for t in batch),
                        "Fields": "TID,Title,ShortTitle",
                    }
                )
            except Exception as exc:
                logger.warning("TitleLookup batch failed for %d TID(s): %s", len(batch), exc)
                continue

            fetched_rows: list[tuple[int, str, str, float]] = []
            fetch_ts = time.time()
            for item in root.findall(".//TitleItem"):
                try:
                    item_tid = int((item.findtext("TID") or "").strip())
                except ValueError:
                    continue
                title = (item.findtext("Title") or "").strip()
                short_title = (item.findtext("ShortTitle") or "").strip()
                fetched_rows.append((item_tid, title, short_title, fetch_ts))
                titles[item_tid] = title

            if fetched_rows:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO syoboi_titles (tid, title, short_title, fetched_at) VALUES (?, ?, ?, ?)",
                    fetched_rows,
                )
                self._conn.commit()

        return titles

    def _select_best_program(
        self,
        progs: Sequence[SyoboiProgram],
        start_time: datetime,
        meta_dur: float | None,
    ) -> tuple[SyoboiProgram, float] | None:
        nearest: SyoboiProgram | None = None
        nearest_diff = float("inf")
        for prog in progs:
            diff = abs((prog.st_time - start_time).total_seconds())
            if diff > self.tolerance_seconds:
                continue
            # Guard against matching a 5-min short to an adjacent 30-min show when delayed
            prog_dur = (prog.ed_time - prog.st_time).total_seconds()
            if meta_dur is not None and meta_dur > 0 and prog_dur > 0:
                ratio = prog_dur / meta_dur
                if ratio < 0.4 or ratio > 2.5:
                    continue
            if diff < nearest_diff:
                nearest_diff = diff
                nearest = prog
        return (nearest, nearest_diff) if nearest is not None else None

    def resolve_recordings(self, metas: Sequence[TSMetadata]) -> list[SyoboiResolution]:
        """Resolve a batch of TS recordings using range-batched `ProgLookup` and `TitleLookup`."""
        if not metas:
            return []

        now_ts = time.time()
        now_jst = _now_jst_naive()
        half_win = timedelta(minutes=SEARCH_RANGE_MINUTES)

        candidates: dict[int, tuple[SyoboiStation, datetime]] = {}
        uncovered: list[tuple[int, int, datetime]] = []

        for idx, meta in enumerate(metas):
            station = self.lookup_station(meta.program_number, onid=meta.original_network_id)
            if station is None:
                logger.warning(
                    "ServiceId %s (%s) is not in channels.json; configure service_ch_ids to map it (%s)",
                    meta.program_number,
                    meta.service_name,
                    meta.path.name,
                )
                continue

            start_time = meta.start_time or meta.tot_first_time
            if start_time is None:
                logger.warning("No EIT/TOT start time found in %s", meta.path.name)
                continue

            candidates[idx] = (station, start_time)
            if not self._is_range_covered(
                station.ch_id,
                start_time - half_win,
                start_time + half_win,
                now_ts=now_ts,
                now_jst=now_jst,
            ):
                uncovered.append((idx, station.ch_id, start_time))

        errors: dict[int, str] = {}
        if uncovered:
            windows = _plan_fetch_windows([(ch_id, dt) for _, ch_id, dt in uncovered])
            for ch_ids, win_start, win_end in windows:
                try:
                    self._fetch_programs_window(ch_ids, win_start, win_end)
                except Exception as exc:
                    err_msg = str(exc)
                    logger.warning(
                        "Syoboi ProgLookup failed for ChID=%s (%s..%s): %s",
                        ",".join(str(c) for c in ch_ids),
                        win_start.strftime(DT_FMT),
                        win_end.strftime(DT_FMT),
                        err_msg,
                    )
                    ch_set = set(ch_ids)
                    for idx, ch_id, dt in uncovered:
                        if ch_id in ch_set and win_start <= dt <= win_end:
                            errors[idx] = err_msg

        matched_progs: dict[int, tuple[SyoboiStation, SyoboiProgram, float]] = {}
        for idx, (station, start_time) in candidates.items():
            if idx in errors:
                continue
            meta = metas[idx]
            progs = self._query_cached_programs(station.ch_id, start_time)
            best = self._select_best_program(progs, start_time, meta.duration_seconds)
            if best is None:
                logger.info(
                    "No Syoboi program on ChID=%d (%s) within %ds of %s (%s)",
                    station.ch_id,
                    station.name,
                    self.tolerance_seconds,
                    start_time,
                    meta.path.name,
                )
                continue

            nearest, nearest_diff = best
            if nearest.count is None:
                logger.info(
                    "Matched Syoboi TID=%d on ChID=%d (%s) has no episode Count; skipping (%s)",
                    nearest.tid,
                    station.ch_id,
                    station.name,
                    meta.path.name,
                )
                continue

            matched_progs[idx] = (station, nearest, nearest_diff)

        titles = self.get_titles(prog.tid for _, prog, _ in matched_progs.values())

        results: list[SyoboiResolution] = []
        for idx, meta in enumerate(metas):
            if idx in errors:
                results.append(SyoboiResolution(match=None, error=errors[idx]))
                continue
            found = matched_progs.get(idx)
            if found is None:
                results.append(SyoboiResolution(match=None))
                continue
            station, prog, delta = found
            assert prog.count is not None
            results.append(
                SyoboiResolution(
                    match=SyoboiMatch(
                        tid=prog.tid,
                        count=prog.count,
                        title=titles.get(prog.tid) or meta.event_name or f"TID:{prog.tid}",
                        subtitle=prog.st_subtitle or prog.subtitle,
                        ch_id=station.ch_id,
                        service_id=station.service_id,
                        ch_name=station.name,
                        pid=prog.pid,
                        start_delta_seconds=delta,
                    )
                )
            )
        return results

    def resolve_recording(self, meta: TSMetadata) -> SyoboiResolution:
        """Convenience wrapper to resolve a single recording."""
        return self.resolve_recordings([meta])[0]
