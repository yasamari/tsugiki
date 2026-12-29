"""Syoboi Calendar (しょぼいカレンダー) API client and ServiceId-based program resolver.

Uses the bundled `channels.json` station table (from SlashNephy/kotatsu, Apache-2.0 License)
to map an ARIB MPEG-TS `ServiceId` (`program_number`) directly to a Syoboi Calendar
`ChID`, then queries `ProgLookup&ChID=<ChID>&Range=<window>` to resolve `(TID, Count)`
without fragile channel-name or episode-title string heuristics.
"""

from __future__ import annotations

import importlib.resources
import json
import logging
import sqlite3
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

import httpx

from tsugiki.models import SyoboiMatch, TSMetadata

logger = logging.getLogger(__name__)

SYOBOI_DB_URL = "https://cal.syoboi.jp/db.php"
USER_AGENT = "tsugiki/0.1.0"

SEARCH_RANGE_MINUTES = 30
TARGET_TOLERANCE_SECONDS = 10 * 60
TITLE_CACHE_DAYS = 30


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


class SyoboiClient:
    """Cached, rate-limited client for `cal.syoboi.jp/db.php`."""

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
            CREATE TABLE IF NOT EXISTS syoboi_titles (
                tid INTEGER PRIMARY KEY,
                title TEXT NOT NULL,
                short_title TEXT NOT NULL,
                fetched_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS syoboi_prog_cache (
                cache_key TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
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

    def get_title(self, tid: int) -> str | None:
        """Return the work title for `tid` from 30-day cache or `TitleLookup`."""
        now = time.time()
        row = self._conn.execute(
            "SELECT title, fetched_at FROM syoboi_titles WHERE tid = ?",
            (tid,),
        ).fetchone()
        if row and (now - row[1]) < TITLE_CACHE_DAYS * 86400:
            return str(row[0])

        root = self._request_xml(
            {
                "Command": "TitleLookup",
                "TID": str(tid),
                "Fields": "TID,Title,ShortTitle",
            }
        )
        for item in root.findall(".//TitleItem"):
            try:
                item_tid = int((item.findtext("TID") or "").strip())
            except ValueError:
                continue
            title = (item.findtext("Title") or "").strip()
            short_title = (item.findtext("ShortTitle") or "").strip()
            self._conn.execute(
                "INSERT OR REPLACE INTO syoboi_titles (tid, title, short_title, fetched_at) VALUES (?, ?, ?, ?)",
                (item_tid, title, short_title, now),
            )
            self._conn.commit()
            if item_tid == tid:
                return title
        return None

    def get_channel_programs(
        self,
        ch_id: int,
        center_jst: datetime,
        window_minutes: int = SEARCH_RANGE_MINUTES,
    ) -> list[SyoboiProgram]:
        """Fetch non-deleted programs on `ch_id` near `center_jst` via `ProgLookup`.

        Caches per `(ch_id, day)` window (`00:00 - 1h` .. `+1d + 1h`) so multiple recordings
        on the same channel & date share one cached API call.
        """
        day_start = center_jst.replace(hour=0, minute=0, second=0, microsecond=0) - timedelta(hours=1)
        day_end = day_start + timedelta(hours=26)
        range_str = f"{day_start.strftime('%Y%m%d_%H%M%S')}-{day_end.strftime('%Y%m%d_%H%M%S')}"
        cache_key = f"ch={ch_id}:{range_str}"

        now = time.time()
        row = self._conn.execute(
            "SELECT payload_json, fetched_at FROM syoboi_prog_cache WHERE cache_key = ?",
            (cache_key,),
        ).fetchone()

        items_raw: list[dict[str, object]]
        if row and (now - row[1]) < self.cache_ttl_seconds:
            items_raw = json.loads(row[0])
        else:
            root = self._request_xml(
                {
                    "Command": "ProgLookup",
                    "ChID": str(ch_id),
                    "Range": range_str,
                    "JOIN": "SubTitles",
                }
            )
            items_raw = []
            for item in root.findall(".//ProgItem"):
                if (item.findtext("Deleted") or "0").strip() == "1":
                    continue
                try:
                    pid = int((item.findtext("PID") or "").strip())
                    tid = int((item.findtext("TID") or "").strip())
                    item_ch_id = int((item.findtext("ChID") or "").strip())
                    st_str = (item.findtext("StTime") or "").strip()
                    ed_str = (item.findtext("EdTime") or "").strip()
                except ValueError:
                    continue
                if item_ch_id != ch_id:
                    continue
                count_str = (item.findtext("Count") or "").strip()
                count_val = int(count_str) if count_str.isdecimal() else None
                items_raw.append(
                    {
                        "pid": pid,
                        "tid": tid,
                        "ch_id": item_ch_id,
                        "st_time": st_str,
                        "ed_time": ed_str,
                        "count": count_val,
                        "subtitle": (item.findtext("SubTitle") or "").strip(),
                        "st_subtitle": (item.findtext("STSubTitle") or "").strip(),
                    }
                )
            self._conn.execute(
                "INSERT OR REPLACE INTO syoboi_prog_cache (cache_key, payload_json, fetched_at) VALUES (?, ?, ?)",
                (cache_key, json.dumps(items_raw, ensure_ascii=False), now),
            )
            self._conn.commit()

        lo = center_jst - timedelta(minutes=window_minutes)
        hi = center_jst + timedelta(minutes=window_minutes)
        progs: list[SyoboiProgram] = []
        for d in items_raw:
            try:
                st = datetime.strptime(str(d["st_time"]), "%Y-%m-%d %H:%M:%S")
                ed = datetime.strptime(str(d["ed_time"]), "%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue
            if lo <= st <= hi:
                raw_count = d.get("count")
                progs.append(
                    SyoboiProgram(
                        pid=int(d["pid"]),  # type: ignore[arg-type]
                        tid=int(d["tid"]),  # type: ignore[arg-type]
                        ch_id=int(d["ch_id"]),  # type: ignore[arg-type]
                        st_time=st,
                        ed_time=ed,
                        count=int(raw_count) if isinstance(raw_count, int) else None,
                        subtitle=str(d.get("subtitle") or ""),
                        st_subtitle=str(d.get("st_subtitle") or ""),
                    )
                )
        return progs

    def resolve_recording(self, meta: TSMetadata) -> SyoboiMatch | None:
        """Resolve a TS file to `(TID, Count)` directly via `ServiceId -> ChID -> ProgLookup`."""
        station = self.lookup_station(meta.program_number, onid=meta.original_network_id)
        if station is None:
            logger.warning(
                "ServiceId %s (%s) is not in channels.json; configure service_ch_ids to map it (%s)",
                meta.program_number,
                meta.service_name,
                meta.path.name,
            )
            return None

        start_time = meta.start_time or meta.tot_first_time
        if start_time is None:
            logger.warning("No EIT/TOT start time found in %s", meta.path.name)
            return None

        progs = self.get_channel_programs(station.ch_id, start_time)
        nearest: SyoboiProgram | None = None
        nearest_diff = float("inf")
        meta_dur = meta.duration_seconds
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

        if nearest is None:
            logger.info(
                "No Syoboi program on ChID=%d (%s) within %ds of %s (%s)",
                station.ch_id,
                station.name,
                self.tolerance_seconds,
                start_time,
                meta.path.name,
            )
            return None

        if nearest.count is None:
            logger.info(
                "Matched Syoboi TID=%d on ChID=%d (%s) has no episode Count; skipping (%s)",
                nearest.tid,
                station.ch_id,
                station.name,
                meta.path.name,
            )
            return None

        title: str | None = None
        try:
            title = self.get_title(nearest.tid)
        except Exception as exc:
            logger.warning("TitleLookup failed for TID=%d: %s", nearest.tid, exc)

        return SyoboiMatch(
            tid=nearest.tid,
            count=nearest.count,
            title=title or meta.event_name or f"TID:{nearest.tid}",
            subtitle=nearest.st_subtitle or nearest.subtitle,
            ch_id=station.ch_id,
            service_id=station.service_id,
            ch_name=station.name,
            pid=nearest.pid,
            start_delta_seconds=nearest_diff,
        )
