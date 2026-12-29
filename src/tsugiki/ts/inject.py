"""Audio-synchronized ARIB caption scheduling, PMT rewriting, and TS muxing."""

from __future__ import annotations

import contextlib
import os
import stat
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from ariblib.packet import (
    has_payload,
    payload_unit_start_indicator,
    transport_error_indicator,
)
from ariblib.packet import payload as get_payload
from ariblib.packet import pid as get_pid

from tsugiki.models import CaptionPES, InjectionResult, SyncResult, TSMetadata
from tsugiki.ts.caption import build_clear_caption_pes, build_management_caption_pes
from tsugiki.ts.inspect import extract_captions, inspect_ts, probe_ffprobe_timings
from tsugiki.ts.packets import (
    DEFAULT_CAPTION_ES_DESCRIPTORS,
    PTS_HZ,
    PTSUnwrapper,
    extract_pcr_base,
    packetize_pes,
    packetize_psi_section,
    rewrite_pes_pts,
    rewrite_pmt_section,
)


def choose_target_caption_pid(
    source_meta: TSMetadata,
    target_meta: TSMetadata,
    override_pid: int | None = None,
) -> int:
    """Choose a collision-free caption PID for the target TS."""
    if override_pid is not None:
        return override_pid
    if target_meta.caption_pids:
        return target_meta.caption_pids[0]
    if source_meta.caption_pids and source_meta.caption_pids[0] not in target_meta.used_pids:
        return source_meta.caption_pids[0]
    for candidate in range(0x0130, 0x1FFE):
        if candidate not in target_meta.used_pids:
            return candidate
    raise RuntimeError("No free PID available in target TS")


@dataclass(slots=True)
class _ScheduledPES:
    inject_pcr: int  # Unwrapped target 90kHz ticks when packet should be emitted
    target_pts: int  # Unwrapped target 90kHz PTS
    raw_pes: bytes  # Already PTS-rewritten PES bytes
    is_management: bool
    is_synthesized_clear: bool


def _schedule_captions(
    source_captions: list[CaptionPES],
    source_meta: TSMetadata,
    target_meta: TSMetadata,
    sync_result: SyncResult,
    *,
    mgmt_interval_sec: float = 2.0,
) -> tuple[list[_ScheduledPES], int]:
    """Map source captions onto target TS timeline and build scheduled PES queue."""
    if target_meta.first_audio_pts is None:
        raise ValueError("Target TS first_audio_pts could not be determined")

    unwrapper = PTSUnwrapper()
    if sync_result.source_anchor == "pcr":
        if source_meta.first_pcr is None:
            raise ValueError("Source TS first_pcr could not be determined")
        src_anchor_pts_u = source_meta.first_pcr
    else:
        if source_meta.first_audio_pts is None:
            raise ValueError("Source TS first_audio_pts could not be determined")
        src_base_pcr = (
            source_meta.first_pcr if source_meta.first_pcr is not None else source_meta.first_audio_pts
        )
        src_anchor_pts_u = unwrapper.map_near(source_meta.first_audio_pts, src_base_pcr)

    tgt_base_pcr = target_meta.first_pcr if target_meta.first_pcr is not None else target_meta.first_audio_pts
    tgt_audio_pts_u = unwrapper.map_near(target_meta.first_audio_pts, tgt_base_pcr)

    template_mgmt_pes = next((c.raw_pes for c in source_captions if c.is_management), None)
    template_stmt_pes = next((c.raw_pes for c in source_captions if not c.is_management), None)

    scheduled: list[_ScheduledPES] = []
    dropped = 0

    seg_last_was_text: dict[int, bool] = defaultdict(bool)
    seg_mgmt_times: dict[int, list[float]] = defaultdict(list)

    for cap in source_captions:
        src_rel_sec = (cap.pts_unwrapped - src_anchor_pts_u) / PTS_HZ
        grace = 3.0 if cap.is_clear_only else 0.0
        mapped = sync_result.map_time(src_rel_sec, clear_grace=grace)
        if mapped is None:
            dropped += 1
            continue
        tgt_audio_sec, seg = mapped
        if tgt_audio_sec < 0.0:
            dropped += 1
            continue

        seg_idx = sync_result.segments.index(seg)
        tgt_pts_u = tgt_audio_pts_u + int(round(tgt_audio_sec * PTS_HZ))
        inject_pcr = tgt_pts_u - cap.lead_ticks

        rewritten = rewrite_pes_pts(cap.raw_pes, tgt_pts_u)
        scheduled.append(
            _ScheduledPES(
                inject_pcr=inject_pcr,
                target_pts=tgt_pts_u,
                raw_pes=rewritten,
                is_management=cap.is_management,
                is_synthesized_clear=False,
            )
        )
        if cap.is_management:
            seg_mgmt_times[seg_idx].append(tgt_audio_sec)
        else:
            seg_last_was_text[seg_idx] = not cap.is_clear_only

    # Ensure periodic management packets throughout every matched segment (crucial for KonomiTV seeking)
    # and clear-screen packet at segment end if a caption was still displayed.
    mgmt_lead_ticks = 45000  # 0.5s
    for seg_idx, seg in enumerate(sync_result.segments):
        existing_mgmts = sorted(seg_mgmt_times.get(seg_idx, []))
        t = max(0.0, seg.tgt_start)
        t_end = max(t, seg.tgt_end)
        while t <= t_end:
            if not any(abs(em - t) <= mgmt_interval_sec * 0.6 for em in existing_mgmts):
                tgt_pts_u = tgt_audio_pts_u + int(round(t * PTS_HZ))
                mgmt_pes = build_management_caption_pes(tgt_pts_u, template_mgmt_pes)
                scheduled.append(
                    _ScheduledPES(
                        inject_pcr=tgt_pts_u - mgmt_lead_ticks,
                        target_pts=tgt_pts_u,
                        raw_pes=mgmt_pes,
                        is_management=True,
                        is_synthesized_clear=False,
                    )
                )
            t += mgmt_interval_sec

        if seg_last_was_text.get(seg_idx, False):
            clear_t = t_end + 0.1
            tgt_pts_u = tgt_audio_pts_u + int(round(clear_t * PTS_HZ))
            clear_pes = build_clear_caption_pes(tgt_pts_u, template_stmt_pes)
            scheduled.append(
                _ScheduledPES(
                    inject_pcr=tgt_pts_u - mgmt_lead_ticks,
                    target_pts=tgt_pts_u,
                    raw_pes=clear_pes,
                    is_management=False,
                    is_synthesized_clear=True,
                )
            )

    # Keep PTS non-decreasing in emission order.
    scheduled.sort(key=lambda s: (s.target_pts, 0 if s.is_management else 1, s.inject_pcr))
    for i in range(len(scheduled) - 2, -1, -1):
        if scheduled[i].inject_pcr > scheduled[i + 1].inject_pcr:
            scheduled[i].inject_pcr = scheduled[i + 1].inject_pcr
    return scheduled, dropped


def _flush_rewritten_pmt(
    pmt_buf: bytearray,
    target_program_number: int | None,
    pmt_pid: int,
    pmt_cc: int,
    caption_pid: int,
    caption_es_desc: bytes,
    existing_caption_pids: set[int],
) -> tuple[list[bytes], int]:
    """Extract a complete PMT section from `pmt_buf`, rewrite if matching target program, and packetize."""
    if len(pmt_buf) < 3:
        return [], pmt_cc
    sec_len = (((pmt_buf[1] & 0x0F) << 8) | pmt_buf[2]) + 3
    if len(pmt_buf) < sec_len:
        return [], pmt_cc
    raw_sec = bytes(pmt_buf[:sec_len])
    if raw_sec[0] == 0x02 and len(raw_sec) >= 16:
        prog_num = (raw_sec[3] << 8) | raw_sec[4]
        if target_program_number is None or prog_num == target_program_number:
            raw_sec = rewrite_pmt_section(
                raw_sec,
                caption_pid=caption_pid,
                caption_es_descriptors=caption_es_desc,
                existing_caption_pids=existing_caption_pids,
            )
    return packetize_psi_section(raw_sec, pmt_pid, pmt_cc)


def verify_injected_ts(tmp_path: Path, target_meta: TSMetadata) -> None:
    """Verify the newly muxed TS before replacing the output path.

    Ensures video, audio, file size, and stream duration remain intact and an
    `arib_caption` subtitle stream is recognized by ffprobe.
    """
    out_size = tmp_path.stat().st_size
    # Caption injection only drops old caption packets and inserts new ones, so the
    # output must not be significantly smaller than the original recording.
    if out_size < int(target_meta.file_size * 0.99):
        raise RuntimeError(
            f"Output TS size check failed ({out_size} < {target_meta.file_size}); aborting replace"
        )

    probe = probe_ffprobe_timings(tmp_path)
    streams = probe.get("streams")
    if not isinstance(streams, list) or not streams:
        raise RuntimeError("ffprobe failed to read streams from muxed TS; aborting replace")

    codec_types = {s.get("codec_type") for s in streams if isinstance(s, dict)}
    if target_meta.video_pid is not None and "video" not in codec_types:
        raise RuntimeError("Video stream missing in muxed TS; aborting replace")
    if target_meta.audio_pid is not None and "audio" not in codec_types:
        raise RuntimeError("Audio stream missing in muxed TS; aborting replace")

    has_arib_sub = any(
        isinstance(s, dict) and s.get("codec_name") == "arib_caption" for s in streams
    )
    if not has_arib_sub:
        raise RuntimeError("Injected arib_caption stream not detected by ffprobe; aborting replace")

    fmt = probe.get("format")
    if target_meta.stream_duration is not None and isinstance(fmt, dict) and fmt.get("duration") is not None:
        try:
            out_dur = float(fmt["duration"])
        except (TypeError, ValueError):
            out_dur = None
        if out_dur is not None and abs(out_dur - target_meta.stream_duration) > 2.5:
            raise RuntimeError(
                f"Muxed TS duration mismatch ({out_dur:.2f}s vs {target_meta.stream_duration:.2f}s); aborting replace"
            )


def inject_captions(
    source_path: Path,
    target_path: Path,
    output_path: Path,
    sync_result: SyncResult,
    *,
    source_meta: TSMetadata | None = None,
    target_meta: TSMetadata | None = None,
    source_captions: list[CaptionPES] | None = None,
    caption_pid_override: int | None = None,
    verify_output: bool = True,
) -> InjectionResult:
    """Inject audio-synchronized ARIB captions from `source_path` into `target_path`."""
    source_path = Path(source_path)
    target_path = Path(target_path)
    output_path = Path(output_path)

    if source_captions is None or source_meta is None:
        source_captions, source_meta = extract_captions(source_path, meta=source_meta)
    if target_meta is None:
        target_meta = inspect_ts(target_path, scan_captions=True)

    if target_meta.pmt_pid is None:
        raise ValueError(f"Could not find PMT PID in target TS: {target_path}")

    target_cap_pid = choose_target_caption_pid(source_meta, target_meta, override_pid=caption_pid_override)
    existing_target_cap_pids = set(target_meta.caption_pids)
    drop_pids = existing_target_cap_pids | {target_cap_pid}
    caption_es_desc = source_meta.caption_es_descriptors or DEFAULT_CAPTION_ES_DESCRIPTORS

    scheduled, dropped_unmatched = _schedule_captions(
        source_captions, source_meta, target_meta, sync_result
    )

    packet_size = target_meta.packet_size
    extra_hdr_size = packet_size - 188
    pmt_pid = target_meta.pmt_pid

    pmt_buf = bytearray()
    pmt_cc = 0
    cap_cc = 0
    pmt_packets_rewritten = 0
    injected_ts_packets = 0
    sched_idx = 0
    total_sched = len(scheduled)

    pcr_unwrapper = PTSUnwrapper()
    last_pcr_u: int | None = None
    last_extra_hdr = b"\x00\x00\x00\x00"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tsugiki-", suffix=".tmp.ts", dir=str(output_path.parent))
    tmp_path = Path(tmp_name)

    def write_packet_188(out_f, pkt188: bytes, extra_hdr: bytes) -> None:
        if extra_hdr_size > 0:
            out_f.write(extra_hdr)
        out_f.write(pkt188)

    def emit_due_captions(out_f, current_pcr_u: int, extra_hdr: bytes) -> None:
        nonlocal sched_idx, cap_cc, injected_ts_packets
        while sched_idx < total_sched and scheduled[sched_idx].inject_pcr <= current_pcr_u:
            pkts, cap_cc = packetize_pes(scheduled[sched_idx].raw_pes, target_cap_pid, cap_cc)
            for p188 in pkts:
                write_packet_188(out_f, p188, extra_hdr)
                injected_ts_packets += 1
            sched_idx += 1

    try:
        with open(target_path, "rb") as in_f, os.fdopen(fd, "wb") as out_f:
            buf_size = packet_size * 4096
            pmt_active = False

            while True:
                chunk = in_f.read(buf_size)
                if not chunk:
                    break
                n_bytes = len(chunk)
                for off in range(0, n_bytes, packet_size):
                    if off + packet_size > n_bytes:
                        break
                    if extra_hdr_size > 0:
                        last_extra_hdr = chunk[off : off + extra_hdr_size]
                        pkt = chunk[off + extra_hdr_size : off + packet_size]
                    else:
                        pkt = chunk[off : off + 188]

                    p = get_pid(pkt)
                    if p in drop_pids:
                        continue

                    if target_meta.pcr_pid is None or p == target_meta.pcr_pid:
                        pcr = extract_pcr_base(pkt)
                        if pcr is not None:
                            last_pcr_u = pcr_unwrapper.unwrap(pcr)
                            emit_due_captions(out_f, last_pcr_u, last_extra_hdr)

                    if p == pmt_pid and not transport_error_indicator(pkt) and has_payload(pkt):
                        prev, cur = get_payload(pkt)
                        if payload_unit_start_indicator(pkt):
                            if pmt_active and pmt_buf:
                                pmt_buf.extend(prev)
                                emitted, pmt_cc = _flush_rewritten_pmt(
                                    pmt_buf,
                                    target_meta.program_number,
                                    pmt_pid,
                                    pmt_cc,
                                    target_cap_pid,
                                    caption_es_desc,
                                    existing_target_cap_pids,
                                )
                                for p188 in emitted:
                                    write_packet_188(out_f, p188, last_extra_hdr)
                                    pmt_packets_rewritten += 1
                            pmt_buf = bytearray(cur)
                            pmt_active = True
                        elif pmt_active:
                            pmt_buf.extend(cur)

                        if pmt_active and len(pmt_buf) >= 3:
                            sec_len = (((pmt_buf[1] & 0x0F) << 8) | pmt_buf[2]) + 3
                            if len(pmt_buf) >= sec_len:
                                emitted, pmt_cc = _flush_rewritten_pmt(
                                    pmt_buf,
                                    target_meta.program_number,
                                    pmt_pid,
                                    pmt_cc,
                                    target_cap_pid,
                                    caption_es_desc,
                                    existing_target_cap_pids,
                                )
                                for p188 in emitted:
                                    write_packet_188(out_f, p188, last_extra_hdr)
                                    pmt_packets_rewritten += 1
                                pmt_buf.clear()
                                pmt_active = False
                        continue

                    write_packet_188(out_f, pkt, last_extra_hdr)

            if last_pcr_u is not None:
                while sched_idx < total_sched and scheduled[sched_idx].inject_pcr <= last_pcr_u + 2 * PTS_HZ:
                    pkts, cap_cc = packetize_pes(scheduled[sched_idx].raw_pes, target_cap_pid, cap_cc)
                    for p188 in pkts:
                        write_packet_188(out_f, p188, last_extra_hdr)
                        injected_ts_packets += 1
                    sched_idx += 1

        if verify_output:
            verify_injected_ts(tmp_path, target_meta)

        with contextlib.suppress(OSError):
            os.chmod(tmp_path, stat.S_IMODE(target_path.stat().st_mode))
        os.replace(tmp_path, output_path)
    except Exception:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise

    injected_mgmt = sum(1 for s in scheduled[:sched_idx] if s.is_management)
    injected_stmt = sum(1 for s in scheduled[:sched_idx] if not s.is_management and not s.is_synthesized_clear)
    synth_clear = sum(1 for s in scheduled[:sched_idx] if s.is_synthesized_clear)

    return InjectionResult(
        source_path=source_path,
        target_path=target_path,
        output_path=output_path,
        caption_pid=target_cap_pid,
        source_caption_pes=len(source_captions),
        injected_management_pes=injected_mgmt,
        injected_statement_pes=injected_stmt,
        synthesized_clear_pes=synth_clear,
        dropped_unmatched_pes=dropped_unmatched + (total_sched - sched_idx),
        sync_result=sync_result,
        pmt_packets_rewritten=pmt_packets_rewritten,
        injected_ts_packets=injected_ts_packets,
    )
