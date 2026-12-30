"""Command-line interface for tsugiki."""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from tsugiki import __version__
from tsugiki.audio_sync import synchronize_ts_audio
from tsugiki.chapters import find_chapter_file
from tsugiki.config import TsugikiConfig, load_config
from tsugiki.progress import RichProgressReporter, render_scan_summary
from tsugiki.scanner import TsugikiScanner
from tsugiki.syoboi import SyoboiClient
from tsugiki.ts import extract_captions, inject_captions, inspect_ts
from tsugiki.vad_sync import synchronize_with_chapters_vad

app = typer.Typer(
    name="tsugiki",
    help="Extract ARIB captions from one MPEG-TS, synchronize by audio, and inject into another ARIB TS for KonomiTV.",
    no_args_is_help=True,
)
console = Console()


def _setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(console=console, rich_tracebacks=True, show_path=False)],
        force=True,
    )


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"tsugiki {__version__}")
        raise typer.Exit()


@app.callback()
def _root_callback(
    version: Annotated[
        bool,
        typer.Option("--version", "-V", callback=_version_callback, is_eager=True, help="Show version."),
    ] = False,
) -> None:
    pass


@app.command()
def inject(
    source_ts: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Source TS containing ARIB captions.")],
    target_ts: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Target TS without captions (e.g. BS11/BS朝日).")],
    output: Annotated[Path | None, typer.Option("-o", "--output", help="Output TS path.")] = None,
    in_place: Annotated[bool, typer.Option("--in-place", help="Atomically replace target TS in-place.")] = False,
    backup: Annotated[bool, typer.Option("--backup", help="Keep a .bak backup when using --in-place.")] = False,
    min_confidence: Annotated[float, typer.Option("--min-confidence", help="Minimum audio match confidence.")] = 0.25,
    sync_mode: Annotated[str, typer.Option("--sync-mode", help="Sync backend: auto | audio | vad")] = "auto",
    chapter_file: Annotated[Path | None, typer.Option("--chapter-file", exists=True, dir_okay=False, help="Target OGM .chapter.txt (auto-detected if omitted).")] = None,
    vad_model: Annotated[Path | None, typer.Option("--vad-model", exists=True, dir_okay=False, help="Path to silero_vad.onnx model.")] = None,
    caption_pid: Annotated[int | None, typer.Option("--caption-pid", help="Override output caption PID (e.g. 0x0130).")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Analyze alignment without writing output TS.")] = False,
    report_json: Annotated[Path | None, typer.Option("--report-json", help="Write alignment & injection summary as JSON.")] = None,
    verbose: Annotated[bool, typer.Option("-v", "--verbose", help="Enable debug logging.")] = False,
) -> None:
    """Extract ARIB captions from SOURCE_TS, align by audio (or chapter+VAD when source audio is unavailable), and inject into TARGET_TS."""
    _setup_logging("DEBUG" if verbose else "INFO")

    if sync_mode not in ("auto", "audio", "vad"):
        raise typer.BadParameter("sync-mode must be one of: auto, audio, vad")
    if not dry_run and output is None and not in_place:
        raise typer.BadParameter("Specify --output / -o, --in-place, or --dry-run.")
    if output is not None and in_place:
        raise typer.BadParameter("Cannot specify both --output and --in-place.")

    console.print(f"[bold]Inspecting source:[/bold] {source_ts.name}")
    src_caps, src_meta = extract_captions(source_ts)
    if not src_caps:
        if not src_meta.caption_available:
            console.print("[red]Error:[/red] ARIB caption stream in source TS is unreadable.")
        else:
            console.print("[red]Error:[/red] No ARIB caption PES packets found in source TS.")
        raise typer.Exit(code=1)

    aud_info = " | [yellow]audio unavailable[/yellow]" if not src_meta.audio_available else ""
    console.print(
        f"  Caption PID: 0x{src_meta.caption_pids[0]:04x} | "
        f"{src_meta.caption_statement_count} statements, {src_meta.caption_management_count} management PES{aud_info}"
    )

    console.print(f"[bold]Inspecting target:[/bold] {target_ts.name}")
    tgt_meta = inspect_ts(target_ts, scan_captions=True)
    console.print(
        f"  Program: {tgt_meta.program_number} | PMT: 0x{(tgt_meta.pmt_pid or 0):04x} | "
        f"PCR: 0x{(tgt_meta.pcr_pid or 0):04x} | Packet size: {tgt_meta.packet_size}B"
    )

    use_vad = sync_mode == "vad" or (
        sync_mode == "auto" and (not src_meta.audio_available or src_meta.first_audio_pts is None)
    )
    if use_vad:
        resolved_chapter = chapter_file or find_chapter_file(target_ts)
        if resolved_chapter is None:
            console.print(
                "[red]Error:[/red] Source audio is unavailable (or --sync-mode vad was selected), "
                "but no companion .chapter.txt file was found next to target TS. Pass --chapter-file."
            )
            raise typer.Exit(code=2)
        console.print(f"[bold]Synchronizing via Silero-VAD + chapter file:[/bold] {resolved_chapter.name}")
        sync_res = synchronize_with_chapters_vad(
            source_ts,
            target_ts,
            resolved_chapter,
            source_meta=src_meta,
            target_meta=tgt_meta,
            source_captions=src_caps,
            vad_model_path=vad_model,
        )
    else:
        console.print("[bold]Synchronizing audio...[/bold]")
        sync_res = synchronize_ts_audio(
            source_ts,
            target_ts,
            min_confidence=min_confidence,
            source_meta=src_meta,
            target_meta=tgt_meta,
        )

    seg_table = Table(title="Matched Audio Segments")
    seg_table.add_column("#", justify="right")
    seg_table.add_column("Source (s)", justify="right")
    seg_table.add_column("Target (s)", justify="right")
    seg_table.add_column("Duration (s)", justify="right")
    seg_table.add_column("Offset (s)", justify="right")
    seg_table.add_column("Conf", justify="right")
    seg_table.add_column("Jitter (ms)", justify="right")

    for i, seg in enumerate(sync_res.segments):
        seg_table.add_row(
            str(i),
            f"{seg.src_start:.2f} .. {seg.src_end:.2f}",
            f"{seg.tgt_start:.2f} .. {seg.tgt_end:.2f}",
            f"{seg.duration:.2f}",
            f"{seg.offset:+.4f}",
            f"{seg.confidence:.3f}",
            f"{seg.jitter_ms:.2f}",
        )
    console.print(seg_table)

    if not sync_res.segments:
        console.print("[red]Error:[/red] No matching audio segments found between source and target.")
        raise typer.Exit(code=2)

    if dry_run:
        if report_json is not None:
            _write_report_json(report_json, sync_res, None)
        console.print("[yellow]Dry run complete; no output TS written.[/yellow]")
        return

    out_path = target_ts if in_place else output
    assert out_path is not None

    if in_place and backup:
        bak_path = target_ts.with_name(target_ts.name + ".bak")
        if not bak_path.exists():
            shutil.copy2(target_ts, bak_path)
            console.print(f"Created backup: {bak_path}")

    console.print(f"[bold]Injecting ARIB captions ->[/bold] {out_path}")
    inj = inject_captions(
        source_ts,
        target_ts,
        out_path,
        sync_res,
        source_meta=src_meta,
        target_meta=tgt_meta,
        source_captions=src_caps,
        caption_pid_override=caption_pid,
    )

    console.print(
        f"[green]Done![/green] Output PID=0x{inj.caption_pid:04x} | "
        f"statements={inj.injected_statement_pes}, management={inj.injected_management_pes}, "
        f"synth_clear={inj.synthesized_clear_pes}, dropped={inj.dropped_unmatched_pes}, "
        f"pmt_rewritten={inj.pmt_packets_rewritten}, injected_ts_pkts={inj.injected_ts_packets}"
    )

    if report_json is not None:
        _write_report_json(report_json, sync_res, inj)


@app.command()
def inspect(
    ts_file: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="MPEG-TS file to inspect.")],
    syoboi: Annotated[bool, typer.Option("--syoboi", help="Resolve TID & Count via Syoboi Calendar API.")] = False,
    cache_db: Annotated[Path | None, typer.Option("--cache-db", help="Optional SQLite cache DB for Syoboi API.")] = None,
) -> None:
    """Inspect ARIB PSI/SI metadata, caption streams, and optional Syoboi Calendar match."""
    _setup_logging("WARNING")
    meta = inspect_ts(ts_file, scan_captions=True)

    table = Table(title=f"TS Inspection: {ts_file.name}", show_header=False)
    table.add_column("Field", style="bold cyan")
    table.add_column("Value")
    table.add_row("File Size", f"{meta.file_size:,} bytes (packet={meta.packet_size}B)")
    table.add_row("Program / PMT / PCR", f"{meta.program_number} / {_hex(meta.pmt_pid)} / {_hex(meta.pcr_pid)}")
    table.add_row("Video / Audio PID", f"{_hex(meta.video_pid)} / {_hex(meta.audio_pid)}")
    if not meta.video_available or not meta.audio_available or not meta.caption_available:
        table.add_row(
            "Stream Status",
            f"video={'ok' if meta.video_available else 'unavailable'}, "
            f"audio={'ok' if meta.audio_available else 'unavailable'}, "
            f"caption={'ok' if meta.caption_available else 'unavailable'}",
        )
    table.add_row("Caption PIDs (0x30)", ", ".join(_hex(p) for p in meta.caption_pids) or "None")
    table.add_row("Service", f"{meta.service_name} ({meta.service_provider}) ONID={meta.original_network_id} TSID={meta.transport_stream_id}")
    table.add_row("EIT Event", f"{meta.event_name} (ID={meta.event_id})")
    table.add_row("Broadcast Time", f"{meta.start_time} (dur={meta.duration_seconds}s, stream={meta.stream_duration:.1f}s)" if meta.stream_duration else f"{meta.start_time}")
    table.add_row(
        "ARIB Captions",
        f"[green]YES[/green] (main_body={meta.caption_main_body_count}, total_stmt={meta.caption_statement_count}, mgmt={meta.caption_management_count})"
        if meta.has_caption
        else f"[yellow]NO[/yellow] (main_body={meta.caption_main_body_count}, total_stmt={meta.caption_statement_count}, mgmt={meta.caption_management_count})",
    )

    if syoboi:
        with SyoboiClient(cache_db_path=cache_db) as client:
            res = client.resolve_recording(meta)
        if res.match:
            match = res.match
            table.add_row(
                "Syoboi Match",
                f"TID={match.tid} Count={match.count} | {match.title} 「{match.subtitle}」 "
                f"(ch={match.ch_name}, ChID={match.ch_id}, SID={match.service_id}, Δt={match.start_delta_seconds:.0f}s)",
            )
        elif res.error:
            table.add_row("Syoboi Match", f"[red]Lookup error: {res.error}[/red]")
        else:
            table.add_row("Syoboi Match", "[red]Not matched[/red]")

    console.print(table)

    if meta.caption_samples:
        console.print("\n[bold]Sample Captions:[/bold]")
        for rel_s, txt in meta.caption_samples[:6]:
            console.print(f"  [dim]{rel_s:7.2f}s[/dim] {txt}")


@app.command()
def match(
    paths: Annotated[list[Path], typer.Argument(exists=True, help="Directories or TS files to scan and match.")],
    cache_db: Annotated[Path | None, typer.Option("--cache-db", help="Optional SQLite cache DB for Syoboi API.")] = None,
    no_progress: Annotated[bool, typer.Option("--no-progress", help="Disable interactive progress bar.")] = False,
) -> None:
    """Scan TS files, resolve (TID, Count) via Syoboi Calendar, and display caption pairing candidates."""
    _setup_logging("WARNING")
    ts_files: list[Path] = []
    for p in paths:
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and child.suffix.lower() in (".ts", ".m2ts") and not child.name.startswith("."):
                    ts_files.append(child)
        elif p.is_file():
            ts_files.append(p)

    table = Table(title="Syoboi Calendar Recording Match")
    table.add_column("File")
    table.add_column("Channel")
    table.add_column("Caption")
    table.add_column("TID", justify="right")
    table.add_column("Count", justify="right")
    table.add_column("Title")
    table.add_column("Δt", justify="right")

    grouped: dict[tuple[int, int], list[tuple[Path, bool, str]]] = {}

    with RichProgressReporter(console, enabled=not no_progress) as reporter:
        reporter.on_index_start(len(ts_files))
        inspected: list[tuple[Path, object]] = []
        inspect_errors: dict[Path, str] = {}
        for f in ts_files:
            reporter.on_inspect_file(f)
            try:
                meta = inspect_ts(f, scan_captions=True, fast_index=True)
            except Exception as exc:
                logging.getLogger(__name__).warning("Skipping unreadable TS %s: %s", f.name, exc)
                inspect_errors[f] = str(exc)
                reporter.on_index_item("inspect_error")
                continue
            inspected.append((f, meta))
            reporter.on_index_item("inspected")

        metas = [meta for _, meta in inspected]
        reporter.on_syoboi_batch(len(metas))
        with SyoboiClient(cache_db_path=cache_db) as client:
            resolutions = client.resolve_recordings(metas)  # type: ignore[arg-type]
        for res in resolutions:
            if res.error is not None:
                reporter.on_index_item("lookup_error", advance=0)
            elif res.match is not None:
                reporter.on_index_item("matched", advance=0)
            else:
                reporter.on_index_item("no_match", advance=0)
        reporter.on_index_end()

    resolved_by_path = {
        f: (meta, res) for (f, meta), res in zip(inspected, resolutions, strict=True)
    }

    for f in ts_files:
        if f in inspect_errors:
            table.add_row(f.name, "-", "-", "-", "-", f"[red]unreadable: {inspect_errors[f]}[/red]", "-")
            continue
        meta, res = resolved_by_path[f]
        m = res.match
        cap_label = f"[green]YES ({meta.caption_main_body_count})[/green]" if meta.has_caption else "[yellow]NO[/yellow]"  # type: ignore[attr-defined]
        if m:
            table.add_row(
                f.name,
                f"{m.ch_name} (SID:{m.service_id})",
                cap_label,
                str(m.tid),
                str(m.count),
                m.title,
                f"{m.start_delta_seconds:.0f}s",
            )
            grouped.setdefault((m.tid, m.count), []).append((f, meta.has_caption, m.title))  # type: ignore[attr-defined]
        elif res.error:
            table.add_row(f.name, meta.service_name or "-", cap_label, "-", "-", f"[red]error: {res.error}[/red]", "-")  # type: ignore[attr-defined]
        else:
            table.add_row(f.name, meta.service_name or "-", cap_label, "-", "-", "[dim]unmatched[/dim]", "-")  # type: ignore[attr-defined]

    console.print(table)

    pair_count = 0
    for (tid, count), items in sorted(grouped.items()):
        srcs = [x for x in items if x[1]]
        tgts = [x for x in items if not x[1]]
        if srcs and tgts:
            pair_count += 1
            console.print(f"\n[bold green]Pairable Episode TID={tid} #{count} ({items[0][2]}):[/bold green]")
            console.print(f"  Source (with caption): {srcs[0][0].name}")
            for t in tgts:
                console.print(f"  Target (no caption):   {t[0].name}")
    if pair_count == 0:
        console.print("\n[dim]No pairable (captioned + uncaptioned) episodes found.[/dim]")


@app.command()
def scan(
    config: Annotated[Path | None, typer.Option("-c", "--config", exists=True, dir_okay=False, help="Path to tsugiki TOML config file.")] = None,
    watch_dir: Annotated[list[Path] | None, typer.Option("--watch-dir", help="Recording directory to scan (repeatable).")] = None,
    output_dir: Annotated[Path | None, typer.Option("--output-dir", help="Output directory for muxed TS files.")] = None,
    output_mode: Annotated[str | None, typer.Option("--output-mode", help="output-dir | in-place | suffix")] = None,
    state_db: Annotated[Path | None, typer.Option("--state-db", help="SQLite state database path.")] = None,
    settle_seconds: Annotated[int | None, typer.Option("--settle-seconds", help="Seconds to confirm newly modified files stopped growing.")] = None,
    ignore_settle: Annotated[bool, typer.Option("--ignore-settle", help="Process files immediately without waiting for settle_seconds.")] = False,
    no_progress: Annotated[bool, typer.Option("--no-progress", help="Disable interactive progress bar.")] = False,
    verbose: Annotated[bool, typer.Option("-v", "--verbose", help="Enable debug logging.")] = False,
) -> None:
    """Scan recording directories once, index new TS files, and inject captions for matched episodes."""
    cfg = load_config(config) if config is not None else TsugikiConfig()
    if watch_dir:
        cfg.watch_dirs = list(watch_dir)
    if output_dir is not None:
        cfg.output_dir = output_dir
    if output_mode is not None:
        if output_mode not in ("output-dir", "in-place", "suffix"):
            raise typer.BadParameter("output-mode must be one of: output-dir, in-place, suffix")
        cfg.output_mode = output_mode  # type: ignore[assignment]
    if state_db is not None:
        cfg.state_db = state_db
    if settle_seconds is not None:
        cfg.settle_seconds = settle_seconds

    _setup_logging("DEBUG" if verbose else cfg.log_level)

    if not cfg.watch_dirs:
        raise typer.BadParameter("At least one --watch-dir (or watch_dirs in --config) is required.")
    if cfg.output_mode == "output-dir" and cfg.output_dir is None:
        raise typer.BadParameter("--output-dir (or output_dir in --config) is required when output_mode is 'output-dir'.")

    with TsugikiScanner(cfg) as scanner, RichProgressReporter(console, enabled=not no_progress) as reporter:
        scanner.scan(ignore_settle=ignore_settle, progress=reporter)
        summary = scanner.last_summary
    render_scan_summary(console, summary)


def _hex(val: int | None) -> str:
    return f"0x{val:04x}" if val is not None else "None"


def _write_report_json(path: Path, sync_res, inj) -> None:
    payload: dict[str, object] = {
        "sync": {
            "source_duration": sync_res.source_duration,
            "target_duration": sync_res.target_duration,
            "matched_source_seconds": sync_res.matched_source_seconds,
            "mean_confidence": sync_res.mean_confidence,
            "segments": [
                {
                    "src_start": s.src_start,
                    "src_end": s.src_end,
                    "tgt_start": s.tgt_start,
                    "tgt_end": s.tgt_end,
                    "offset": s.offset,
                    "slope": s.slope,
                    "intercept": s.intercept,
                    "confidence": s.confidence,
                    "jitter_ms": s.jitter_ms,
                }
                for s in sync_res.segments
            ],
        }
    }
    if inj is not None:
        payload["injection"] = {
            "source_path": str(inj.source_path),
            "target_path": str(inj.target_path),
            "output_path": str(inj.output_path),
            "caption_pid": inj.caption_pid,
            "source_caption_pes": inj.source_caption_pes,
            "injected_management_pes": inj.injected_management_pes,
            "injected_statement_pes": inj.injected_statement_pes,
            "synthesized_clear_pes": inj.synthesized_clear_pes,
            "dropped_unmatched_pes": inj.dropped_unmatched_pes,
            "pmt_packets_rewritten": inj.pmt_packets_rewritten,
            "injected_ts_packets": inj.injected_ts_packets,
        }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
