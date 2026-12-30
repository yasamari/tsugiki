"""One-shot recording directory scanner and automatic `(TID, Count)` pairing processor.

Designed to be triggered by a systemd `.path` unit (`PathChanged=`) or invoked directly
via `tsugiki scan`.
"""

from __future__ import annotations

import logging
import os
import shutil
import time
from collections.abc import Sequence
from pathlib import Path

from tsugiki.audio_sync import synchronize_ts_audio
from tsugiki.chapters import find_chapter_file
from tsugiki.config import TsugikiConfig
from tsugiki.models import InjectionResult, TSMetadata
from tsugiki.progress import NullProgressReporter, ProgressReporter, ScanSummary
from tsugiki.state import RecordingRow, StateStore
from tsugiki.syoboi import SyoboiClient
from tsugiki.ts import extract_captions, inject_captions, inspect_ts
from tsugiki.vad_sync import synchronize_with_chapters_vad

logger = logging.getLogger(__name__)

INDEX_CHUNK_SIZE = 50


def build_output_path(target_path: Path, cfg: TsugikiConfig) -> Path:
    """Compute output TS path according to `cfg.output_mode`."""
    if cfg.output_mode == "in-place":
        return target_path

    name = target_path.name
    # Preserve compound extensions like `.hevc.ts`
    suffix = ""
    stem = name
    for compound in (".hevc.ts", ".h265.ts", ".h264.ts", ".m2ts", ".ts"):
        if name.lower().endswith(compound):
            suffix = name[-len(compound) :]
            stem = name[: -len(compound)]
            break
    if not suffix:
        suffix = target_path.suffix
        stem = target_path.stem

    if cfg.add_caption_mark and "[字]" not in stem and "🈑" not in stem:
        new_name = f"{stem} [字]{suffix}"
    elif cfg.output_mode == "suffix":
        new_name = f"{stem}{cfg.output_suffix}{suffix}"
    else:
        new_name = name

    if cfg.output_mode == "output-dir":
        if cfg.output_dir is None:
            raise ValueError("output_dir must be configured when output_mode='output-dir'")
        return cfg.output_dir / new_name

    return target_path.parent / new_name


def _selector_matches(
    selector: str,
    service_id: int | None,
    ch_name: str | None,
    service_name: str | None,
) -> bool:
    """Match a channel selector by numeric ServiceId (e.g. '211') or station name (e.g. 'BS11', 'AT-X')."""
    sel = selector.strip()
    if not sel:
        return False
    if sel.isdecimal():
        return service_id is not None and int(sel) == service_id
    sel_cf = sel.casefold()
    return any(name and sel_cf in name.casefold() for name in (ch_name, service_name))


def _channel_priority_key(row: RecordingRow, preferred: list[str]) -> tuple[int, float]:
    """Lower tuple sorts first (higher priority)."""
    for idx, pref in enumerate(preferred):
        if _selector_matches(pref, row.service_id, row.syoboi_ch_name, row.service_name):
            return (idx, -row.file_size)
    return (len(preferred), -row.file_size)


def _source_priority_key(row: RecordingRow, preferred: list[str]) -> tuple[int, int, float]:
    """Lower tuple sorts first: preferred channel -> audio-available first -> larger file."""
    ch_rank, neg_size = _channel_priority_key(row, preferred)
    return (ch_rank, 0 if row.audio_available else 1, neg_size)


def _is_excluded_channel(
    service_id: int | None,
    ch_name: str | None,
    service_name: str | None,
    cfg: TsugikiConfig,
) -> bool:
    return any(
        _selector_matches(excl, service_id, ch_name, service_name) for excl in cfg.exclude_channels
    )


class TsugikiScanner:
    """One-shot scanner that indexes settled TS files via ariblib + Syoboi Calendar and injects captions."""

    def __init__(self, cfg: TsugikiConfig) -> None:
        self.cfg = cfg
        self._extensions = {e.lower() for e in cfg.extensions}
        self.store = StateStore(cfg.state_db)
        self.syoboi = SyoboiClient(
            cache_db_path=cfg.state_db,
            cache_ttl_hours=cfg.syoboi_cache_ttl_hours,
            service_ch_ids=cfg.service_ch_ids,
            request_interval_seconds=cfg.syoboi_request_interval_seconds,
        )
        self.last_summary = ScanSummary()

    def close(self) -> None:
        self.syoboi.close()
        self.store.close()

    def __enter__(self) -> TsugikiScanner:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _matches_extension(self, path: Path) -> bool:
        if path.name.startswith(".") or path.name.endswith(".tmp.ts") or path.name.endswith(".bak"):
            return False
        low = path.name.lower()
        return any(low.endswith(ext) for ext in self._extensions)

    def discover_files(self) -> list[Path]:
        found: list[Path] = []
        for watch_dir in self.cfg.watch_dirs:
            if not watch_dir.exists():
                logger.warning("Watch directory does not exist: %s", watch_dir)
                continue
            for root, _, files in os.walk(watch_dir):
                for fname in sorted(files):
                    p = Path(root) / fname
                    if self._matches_extension(p):
                        found.append(p.resolve())
        return found

    def filter_settled_candidates(
        self,
        paths: list[Path],
        *,
        ignore_settle: bool = False,
        sleep_fn=time.sleep,
    ) -> list[Path]:
        """Return new/changed files that are not actively being written.

        When triggered by systemd `.path` (`IN_CLOSE_WRITE` / `IN_MOVED_TO`), a freshly
        finished file has `now - mtime ≈ 0s`. We snapshot `(size, mtime)` for any fresh
        candidates, perform a single shared wait of `settle_seconds`, and accept files
        whose `(size, mtime)` remained unchanged while skipping actively growing recordings
        (e.g. `IN_CREATE` at the start of a recording).
        """
        already_settled: list[Path] = []
        fresh_snapshots: list[tuple[Path, int, float]] = []
        now_wall = time.time()

        max_age_sec = self.cfg.max_age_days * 86400 if self.cfg.max_age_days is not None else None
        for p in paths:
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_size < 188 * 100:  # skip tiny/empty stub files
                continue
            if max_age_sec is not None and (now_wall - st.st_mtime) > max_age_sec:
                continue
            if self.store.is_unchanged(p, st.st_size, st.st_mtime):
                continue
            if ignore_settle or self.cfg.settle_seconds <= 0 or (now_wall - st.st_mtime) >= self.cfg.settle_seconds:
                already_settled.append(p)
            else:
                fresh_snapshots.append((p, st.st_size, st.st_mtime))

        if fresh_snapshots:
            logger.debug(
                "Waiting %ds to verify %d newly modified file(s) finished writing...",
                self.cfg.settle_seconds,
                len(fresh_snapshots),
            )
            sleep_fn(self.cfg.settle_seconds)
            for p, prev_size, prev_mtime in fresh_snapshots:
                try:
                    st = p.stat()
                except OSError:
                    continue
                if st.st_size == prev_size and abs(st.st_mtime - prev_mtime) < 0.01:
                    already_settled.append(p)
                else:
                    logger.info("Skipping file still being written: %s", p.name)

        return already_settled

    def _is_meta_excluded(self, meta: TSMetadata) -> bool:
        station = self.syoboi.lookup_station(meta.program_number, onid=meta.original_network_id)
        return _is_excluded_channel(
            meta.program_number, station.name if station else None, meta.service_name, self.cfg
        )

    def index_files(
        self,
        paths: Sequence[Path],
        *,
        chunk_size: int = INDEX_CHUNK_SIZE,
        progress: ProgressReporter | None = None,
        summary: ScanSummary | None = None,
    ) -> list[RecordingRow]:
        """Inspect settled TS files (fast sampled index) and batch-resolve via Syoboi Calendar.

        Processes files in chunks so progress is committed incrementally to SQLite and
        interrupted library scans resume cleanly.
        """
        rep = progress if progress is not None else NullProgressReporter()
        log_detail = logger.debug if rep.is_live else logger.info

        rows: list[RecordingRow] = []
        total = len(paths)
        if total == 0:
            return rows

        step = max(1, chunk_size)
        rep.on_index_start(total)
        try:
            for start in range(0, total, step):
                chunk = paths[start : start + step]
                if total > step:
                    log_detail(
                        "Indexing chunk %d..%d / %d file(s)...",
                        start + 1,
                        min(start + step, total),
                        total,
                    )
                pending: list[tuple[TSMetadata, float]] = []

                for raw_path in chunk:
                    path = raw_path.resolve()
                    if not path.exists():
                        rep.on_index_item("skipped")
                        continue
                    st = path.stat()
                    if self.store.is_unchanged(path, st.st_size, st.st_mtime):
                        existing = self.store.get(path)
                        if existing is not None:
                            rows.append(existing)
                        rep.on_index_item("skipped")
                        continue

                    rep.on_inspect_file(path)
                    log_detail("Indexing TS file: %s", path.name)
                    try:
                        meta = inspect_ts(
                            path,
                            scan_captions=True,
                            fast_index=True,
                            skip_captions_if=self._is_meta_excluded,
                        )
                    except OSError as exc:
                        logger.warning("Skipping unreadable TS %s: %s", path.name, exc)
                        if summary is not None:
                            summary.inspect_errors += 1
                        rep.on_index_item("inspect_error")
                        continue
                    except Exception as exc:
                        logger.exception("Failed to inspect TS %s: %s", path.name, exc)
                        if summary is not None:
                            summary.inspect_errors += 1
                        rep.on_index_item("inspect_error")
                        continue

                    if self._is_meta_excluded(meta):
                        log_detail(
                            "Skipping excluded channel %r (SID=%s): %s",
                            meta.service_name,
                            meta.program_number,
                            path.name,
                        )
                        rows.append(self.store.upsert_indexed(meta, None, mtime=st.st_mtime, status="excluded"))
                        if summary is not None:
                            summary.newly_indexed += 1
                            summary.excluded += 1
                        rep.on_index_item("excluded")
                        continue

                    pending.append((meta, st.st_mtime))
                    rep.on_index_item("inspected")

                if not pending:
                    continue

                rep.on_syoboi_batch(len(pending))
                resolutions = self.syoboi.resolve_recordings([meta for meta, _ in pending])
                for (meta, mtime), res in zip(pending, resolutions, strict=True):
                    if summary is not None:
                        summary.newly_indexed += 1
                    if res.error is not None:
                        rows.append(
                            self.store.upsert_indexed(
                                meta, None, mtime=mtime, status="lookup_error", error_message=res.error
                            )
                        )
                        if summary is not None:
                            summary.lookup_errors += 1
                        rep.on_index_item("lookup_error", advance=0)
                        continue

                    match = res.match
                    if match is not None:
                        log_detail(
                            "Matched %s -> TID=%d #%d (%s) ch=%s(ChID=%d, SID=%d) Δt=%.0fs has_caption=%s (%d stmts)",
                            meta.path.name,
                            match.tid,
                            match.count,
                            match.title,
                            match.ch_name,
                            match.ch_id,
                            match.service_id,
                            match.start_delta_seconds,
                            meta.has_caption,
                            meta.caption_main_body_count,
                        )
                        if summary is not None:
                            summary.matched += 1
                        rep.on_index_item("matched", advance=0)
                    else:
                        log_detail(
                            "No Syoboi match for %s (SID=%s, svc=%r, start=%s, has_caption=%s)",
                            meta.path.name,
                            meta.program_number,
                            meta.service_name,
                            meta.start_time,
                            meta.has_caption,
                        )
                        if summary is not None:
                            summary.unmatched += 1
                        rep.on_index_item("no_match", advance=0)

                    rows.append(self.store.upsert_indexed(meta, match, mtime=mtime))
        finally:
            rep.on_index_end()

        return rows

    def index_file(self, path: Path) -> RecordingRow | None:
        """Inspect a single settled TS file with ariblib and resolve via Syoboi Calendar."""
        rows = self.index_files([path])
        return rows[0] if rows else None

    def process_ready_pairs(
        self,
        *,
        progress: ProgressReporter | None = None,
        summary: ScanSummary | None = None,
    ) -> list[InjectionResult]:
        """Find all matched `(TID, Count)` episodes with captioned+uncaptioned recordings and inject."""
        rep = progress if progress is not None else NullProgressReporter()
        results: list[InjectionResult] = []
        episodes = self.store.list_pending_episodes()

        work_items: list[tuple[list[RecordingRow], RecordingRow]] = []
        for tid, count in episodes:
            rows = self.store.find_by_episode(tid, count)
            sources = [r for r in rows if r.has_caption and r.path.exists()]
            targets = [
                r
                for r in rows
                if not r.has_caption
                and r.status in ("indexed", "failed")
                and r.retry_count < 3
                and r.path.exists()
                and not _is_excluded_channel(r.service_id, r.syoboi_ch_name, r.service_name, self.cfg)
            ]
            if not sources or not targets:
                continue

            sources.sort(key=lambda r: _source_priority_key(r, self.cfg.preferred_source_channels))
            targets.sort(key=lambda r: _channel_priority_key(r, self.cfg.preferred_target_channels))
            for target_row in targets:
                work_items.append((sources, target_row))

        if not work_items:
            return results

        rep.on_inject_start(len(work_items))
        try:
            for sources, target_row in work_items:
                label = (
                    f"{target_row.syoboi_title or target_row.path.name} "
                    f"#{target_row.episode_count} -> {target_row.syoboi_ch_name or target_row.service_name or '?'}"
                )
                rep.on_inject_item_start(label)
                last_err: str | None = None
                succeeded = False
                for source_row in sources:
                    res, err = self._process_pair(source_row, target_row)
                    if res is not None:
                        results.append(res)
                        last_err = None
                        succeeded = True
                        break
                    last_err = err
                if last_err is not None:
                    self.store.mark_failed(target_row.path, last_err)
                if summary is not None:
                    if succeeded:
                        summary.injected += 1
                    else:
                        summary.failed += 1
                rep.on_inject_item_done(success=succeeded)
        finally:
            rep.on_inject_end()
        return results

    def _process_pair(
        self, source_row: RecordingRow, target_row: RecordingRow
    ) -> tuple[InjectionResult | None, str | None]:
        out_path = build_output_path(target_row.path, self.cfg)
        logger.info(
            "Transferring captions for TID=%s #%s (%s): %s -> %s (output: %s)",
            target_row.tid,
            target_row.episode_count,
            target_row.syoboi_title,
            source_row.path.name,
            target_row.path.name,
            out_path,
        )
        try:
            src_caps, src_meta = extract_captions(source_row.path)
            tgt_meta = inspect_ts(target_row.path, scan_captions=True)

            if not src_meta.audio_available or src_meta.first_audio_pts is None:
                chapter_path = find_chapter_file(target_row.path)
                if chapter_path is None:
                    raise RuntimeError(
                        f"Source audio is unavailable for {source_row.path.name} "
                        f"and no .chapter.txt was found for {target_row.path.name}"
                    )
                logger.info(
                    "Source audio unavailable; syncing via Silero-VAD + %s",
                    chapter_path.name,
                )
                sync_res = synchronize_with_chapters_vad(
                    source_row.path,
                    target_row.path,
                    chapter_path,
                    source_meta=src_meta,
                    target_meta=tgt_meta,
                    source_captions=src_caps,
                )
            else:
                sync_res = synchronize_ts_audio(
                    source_row.path,
                    target_row.path,
                    min_confidence=self.cfg.min_confidence,
                    source_meta=src_meta,
                    target_meta=tgt_meta,
                )

            if not sync_res.segments:
                raise RuntimeError(
                    f"Synchronization found no matching segments (min_confidence={self.cfg.min_confidence})"
                )

            if self.cfg.output_mode == "in-place" and self.cfg.in_place_backup:
                backup_path = target_row.path.with_name(target_row.path.name + ".bak")
                if not backup_path.exists():
                    shutil.copy2(target_row.path, backup_path)

            inj = inject_captions(
                source_row.path,
                target_row.path,
                out_path,
                sync_res,
                source_meta=src_meta,
                target_meta=tgt_meta,
                source_captions=src_caps,
            )
            self.store.mark_injected(target_row.path, out_path, source_row.path)
            logger.info(
                "Injected %d statements + %d management packets (PID 0x%04x, %d matched segments, conf=%.3f) -> %s",
                inj.injected_statement_pes,
                inj.injected_management_pes,
                inj.caption_pid,
                len(sync_res.segments),
                sync_res.mean_confidence,
                out_path,
            )
            return inj, None
        except Exception as exc:
            logger.exception(
                "Caption injection failed for %s <- %s: %s",
                target_row.path.name,
                source_row.path.name,
                exc,
            )
            return None, str(exc)

    def scan(
        self,
        *,
        ignore_settle: bool = False,
        progress: ProgressReporter | None = None,
    ) -> list[InjectionResult]:
        """Run one scan pass: index settled new/changed TS files and inject ready pairs."""
        t0 = time.monotonic()
        rep = progress if progress is not None else NullProgressReporter()
        summary = ScanSummary()

        self.store.prune_missing_files()
        candidates = self.discover_files()
        settled = self.filter_settled_candidates(candidates, ignore_settle=ignore_settle)
        summary.discovered = len(candidates)
        summary.already_indexed = max(0, len(candidates) - len(settled))
        rep.on_discover(len(candidates), len(settled))

        self.index_files(settled, progress=rep, summary=summary)
        results = self.process_ready_pairs(progress=rep, summary=summary)

        summary.elapsed_seconds = time.monotonic() - t0
        self.last_summary = summary
        return results
