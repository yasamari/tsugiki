"""ARIB MPEG-TS metadata inspection and caption PES extraction using `tsukumijima/ariblib`."""

from __future__ import annotations

import contextlib
import json
import math
import subprocess
from pathlib import Path

from ariblib import tsopen
from ariblib.descriptors import (
    DataComponentDescriptor,
    ServiceDescriptor,
    ShortEventDescriptor,
    StreamIdentifierDescriptor,
)
from ariblib.packet import (
    continuity_counter,
    has_adaptation,
    has_payload,
    payload_unit_start_indicator,
    transport_error_indicator,
    transport_scrambling_control,
)
from ariblib.packet import payload as get_payload
from ariblib.packet import pid as get_pid
from ariblib.sections import (
    EventInformationSection,
    ProgramAssociationSection,
    ProgramMapSection,
    ServiceDescriptionSection,
    TimeOffsetSection,
)

from tsugiki.models import CaptionPES, TSMetadata
from tsugiki.ts.caption import parse_arib_caption_pes_body
from tsugiki.ts.packets import PTS_HZ, PTSUnwrapper, extract_pcr_base, parse_pes_pts


def probe_ffprobe_timings(ts_path: Path) -> dict[str, object]:
    """Run ffprobe to obtain exact initial audio/video PTS and stream duration."""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        "-show_programs",
        str(ts_path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=30)
        return json.loads(proc.stdout)
    except Exception:
        return {}


def _extract_raw_pmt_caption_descriptors(pmt_section_bytes: bytes, caption_pid: int) -> bytes:
    """Extract ARIB caption ES descriptors (0x52 stream_identifier, 0xFD data_component) for `caption_pid`.

    Strips channel-specific descriptors such as CA_descriptor (0x09) so the injected
    PMT entry stays clean and broadcast-compliant across channels.
    """
    if len(pmt_section_bytes) < 16 or pmt_section_bytes[0] != 0x02:
        return b""
    section_length = ((pmt_section_bytes[1] & 0x0F) << 8) | pmt_section_bytes[2]
    section_end = min(3 + section_length - 4, len(pmt_section_bytes) - 4)
    program_info_len = ((pmt_section_bytes[10] & 0x0F) << 8) | pmt_section_bytes[11]
    pos = 12 + program_info_len
    while pos + 5 <= section_end:
        es_pid = ((pmt_section_bytes[pos + 1] & 0x1F) << 8) | pmt_section_bytes[pos + 2]
        es_info_len = ((pmt_section_bytes[pos + 3] & 0x0F) << 8) | pmt_section_bytes[pos + 4]
        desc_start = pos + 5
        desc_end = min(desc_start + es_info_len, section_end)
        if es_pid == caption_pid:
            raw_desc = pmt_section_bytes[desc_start:desc_end]
            kept = bytearray()
            dpos = 0
            while dpos + 2 <= len(raw_desc):
                dtag, dlen = raw_desc[dpos], raw_desc[dpos + 1]
                dend = dpos + 2 + dlen
                if dend > len(raw_desc):
                    break
                if dtag in (0x52, 0xFD):
                    kept.extend(raw_desc[dpos:dend])
                dpos = dend
            return bytes(kept)
        pos = desc_end
    return b""


def _select_main_program(
    pat: ProgramAssociationSection,
    ffprobe_data: dict[str, object],
) -> tuple[int | None, int | None]:
    """Select the main service program_number and PMT PID from PAT + ffprobe."""
    prog_to_pmt = {e.program_number: e.program_map_PID for e in pat.pids if e.program_number != 0}
    if not prog_to_pmt:
        return None, None

    programs = ffprobe_data.get("programs")
    if isinstance(programs, list):
        for prog in programs:
            if not isinstance(prog, dict):
                continue
            pnum = prog.get("program_num")
            streams = prog.get("streams")
            if isinstance(pnum, int) and pnum in prog_to_pmt and isinstance(streams, list):
                codec_types = {s.get("codec_type") for s in streams if isinstance(s, dict)}
                if "video" in codec_types and "audio" in codec_types:
                    return pnum, prog_to_pmt[pnum]

    first_prog = next(iter(prog_to_pmt))
    return first_prog, prog_to_pmt[first_prog]


def _scan_caption_stream(
    ts_path: Path,
    cap_pid: int | None,
    *,
    pcr_pid: int | None = None,
    used_pids_out: set[int] | None = None,
    meta_for_streams: TSMetadata | None = None,
) -> tuple[list[CaptionPES], int | None, int | None, int | None, float | None]:
    """Single sequential pass to reassemble caption PES packets on `cap_pid` and track PCR/PIDs.

    Returns `(captions, first_pcr_raw, first_pcr_unwrapped, last_pcr_unwrapped, pcr_duration_s)`.
    """
    pcr_unwrapper = PTSUnwrapper()
    pts_unwrapper = PTSUnwrapper()
    first_pcr_raw: int | None = None
    first_pcr_u: int | None = None
    last_pcr_u: int | None = None
    pcr_accum_ticks = 0

    pes_buf = bytearray()
    pes_arrival_pcr: int | None = None
    captions: list[CaptionPES] = []

    vid_pid = meta_for_streams.video_pid if meta_for_streams else None
    aud_pid = meta_for_streams.audio_pid if meta_for_streams else None
    vid_total = vid_unreadable = 0
    aud_total = aud_unreadable = 0
    cap_total = cap_unreadable = 0

    def finalize_pes(raw_bytes: bytes, arr_pcr: int | None) -> None:
        if len(raw_bytes) < 14 or raw_bytes[0:3] != b"\x00\x00\x01":
            return
        pes_len = int.from_bytes(raw_bytes[4:6], "big")
        if pes_len > 0:
            expected = pes_len + 6
            if len(raw_bytes) < expected:
                return
            raw_bytes = raw_bytes[:expected]

        raw_pts = parse_pes_pts(raw_bytes)
        if raw_pts is None:
            return
        parsed = parse_arib_caption_pes_body(raw_bytes)
        if parsed is None:
            return
        dgid, is_mgmt, is_clear, text = parsed
        pts_u = pts_unwrapper.map_near(raw_pts, arr_pcr) if arr_pcr is not None else pts_unwrapper.unwrap(raw_pts)
        captions.append(
            CaptionPES(
                pts_unwrapped=pts_u,
                pcr_unwrapped=arr_pcr,
                raw_pes=raw_bytes,
                data_group_id=dgid,
                is_management=is_mgmt,
                is_clear_only=is_clear,
                text=text,
            )
        )

    with tsopen(ts_path) as ts:
        last_cc: int | None = None
        for pkt in ts:
            p = get_pid(pkt)
            if transport_error_indicator(pkt):
                if cap_pid is not None and p == cap_pid:
                    pes_buf.clear()
                continue

            if used_pids_out is not None and p != 0x1FFF:
                used_pids_out.add(p)

            if meta_for_streams is not None:
                if vid_pid is not None and p == vid_pid and vid_total < 200:
                    vid_total += 1
                    if transport_scrambling_control(pkt) != 0:
                        vid_unreadable += 1
                elif aud_pid is not None and p == aud_pid and aud_total < 200:
                    aud_total += 1
                    if transport_scrambling_control(pkt) != 0:
                        aud_unreadable += 1

            if pcr_pid is None or p == pcr_pid:
                pcr = extract_pcr_base(pkt)
                if pcr is not None:
                    u = pcr_unwrapper.unwrap(pcr)
                    if first_pcr_u is None:
                        first_pcr_raw = pcr
                        first_pcr_u = u
                    elif last_pcr_u is not None:
                        step = u - last_pcr_u
                        if 0 < step <= 10 * PTS_HZ:
                            pcr_accum_ticks += step
                    last_pcr_u = u

            if cap_pid is None or p != cap_pid or not has_payload(pkt):
                continue

            cap_total += 1
            if transport_scrambling_control(pkt) != 0:
                cap_unreadable += 1
                pes_buf.clear()
                continue

            cc = continuity_counter(pkt)
            discont = bool(has_adaptation(pkt) and pkt[4] > 0 and (pkt[5] & 0x80))
            is_pusi = payload_unit_start_indicator(pkt)
            if last_cc is not None and not discont:
                if cc == last_cc:
                    continue
                if cc != ((last_cc + 1) & 0x0F):
                    pes_buf.clear()
            last_cc = cc

            _, cur = get_payload(pkt)
            if is_pusi:
                if pes_buf:
                    finalize_pes(bytes(pes_buf), pes_arrival_pcr)
                pes_buf = bytearray(cur)
                pes_arrival_pcr = last_pcr_u
            elif pes_buf:
                pes_buf.extend(cur)

            # Finalize as soon as the declared PES length has arrived.
            if len(pes_buf) >= 6 and pes_buf[0:3] == b"\x00\x00\x01":
                declared = int.from_bytes(pes_buf[4:6], "big")
                if declared > 0 and len(pes_buf) >= declared + 6:
                    finalize_pes(bytes(pes_buf), pes_arrival_pcr)
                    pes_buf = bytearray()

    if pes_buf:
        finalize_pes(bytes(pes_buf), pes_arrival_pcr)

    if meta_for_streams is not None:
        meta_for_streams.video_available = vid_total > 0 and (vid_unreadable / vid_total) <= 0.5
        meta_for_streams.audio_available = aud_total > 0 and (aud_unreadable / aud_total) <= 0.5
        meta_for_streams.caption_available = cap_total == 0 or (cap_unreadable / cap_total) <= 0.5

    pcr_duration_s: float | None = None
    if first_pcr_u is not None and last_pcr_u is not None:
        raw_span_s = (last_pcr_u - first_pcr_u) / PTS_HZ
        accum_s = pcr_accum_ticks / PTS_HZ
        if 0.0 < raw_span_s < 12 * 3600:
            if accum_s > 0.0 and abs(raw_span_s - accum_s) > max(30.0, 0.1 * accum_s):
                pcr_duration_s = accum_s
            else:
                pcr_duration_s = raw_span_s
        elif 0.0 < accum_s < 12 * 3600:
            pcr_duration_s = accum_s

    return captions, first_pcr_raw, first_pcr_u, last_pcr_u, pcr_duration_s


def _apply_caption_stats(
    meta: TSMetadata,
    captions: list[CaptionPES],
    first_pcr_raw: int | None,
    first_pcr_u: int | None,
    last_pcr_u: int | None,
    pcr_duration_s: float | None = None,
) -> None:
    """Populate caption presence metrics and preview samples on `meta`."""
    if first_pcr_raw is not None:
        meta.first_pcr = first_pcr_raw
    if pcr_duration_s is None and first_pcr_u is not None and last_pcr_u is not None:
        span_s = (last_pcr_u - first_pcr_u) / PTS_HZ
        if 0.0 < span_s < 12 * 3600:
            pcr_duration_s = span_s
    if pcr_duration_s is not None and 0.0 < pcr_duration_s < 12 * 3600:
        meta.stream_duration = max(meta.stream_duration or 0.0, pcr_duration_s)

    base_tick = first_pcr_u if first_pcr_u is not None else (captions[0].pts_unwrapped if captions else 0)
    total_dur = meta.stream_duration or 0.0
    # Exclude recording padding at head/tail without over-trimming 3-5 min shorts.
    margin = min(30.0, total_dur * 0.10) if total_dur >= 90.0 else 0.0
    inner_dur = max(1.0, total_dur - 2.0 * margin) if total_dur > 2.0 * margin else max(1.0, total_dur)

    bin_sec = 15.0
    n_bins = max(1, math.ceil(inner_dur / bin_sec))
    active_bins: set[int] = set()

    mgmt_count = 0
    stmt_count = 0
    main_body_count = 0
    samples: list[tuple[float, str]] = []

    for cap in captions:
        if cap.is_management:
            mgmt_count += 1
            continue
        if cap.is_clear_only:
            continue
        stmt_count += 1
        rel_sec = (cap.pts_unwrapped - base_tick) / PTS_HZ
        upper_bound = total_dur - margin if total_dur > 2.0 * margin else 1e9
        if margin <= rel_sec <= upper_bound:
            main_body_count += 1
            if total_dur > 0.0:
                bin_idx = min(n_bins - 1, max(0, int((rel_sec - margin) // bin_sec)))
                active_bins.add(bin_idx)
        if len(samples) < 8 and cap.text:
            samples.append((round(rel_sec, 2), cap.text))

    meta.caption_management_count = mgmt_count
    meta.caption_statement_count = stmt_count
    meta.caption_main_body_count = main_body_count
    meta.caption_samples = samples

    min_count = 5 if total_dur >= 180.0 else 3
    if total_dur >= 90.0:
        bin_coverage = len(active_bins) / n_bins
        stmts_per_min = main_body_count / (inner_dur / 60.0)
        min_bins = 3 if inner_dur >= 120.0 else 2
        meta.has_caption = (
            meta.caption_available
            and main_body_count >= min_count
            and len(active_bins) >= min_bins
            and bin_coverage >= 0.20
            and (stmts_per_min >= 2.5 or (bin_coverage >= 0.28 and stmts_per_min >= 1.2))
        )
    else:
        meta.has_caption = meta.caption_available and main_body_count >= min_count


def _inspect_ts_internal(ts_path: Path, *, scan_captions: bool) -> tuple[TSMetadata, list[CaptionPES]]:
    ts_path = Path(ts_path)
    file_size = ts_path.stat().st_size
    ffprobe_data = probe_ffprobe_timings(ts_path)

    meta = TSMetadata(path=ts_path, file_size=file_size, packet_size=188)

    fmt = ffprobe_data.get("format")
    if isinstance(fmt, dict) and fmt.get("duration") is not None:
        with contextlib.suppress(TypeError, ValueError):
            meta.stream_duration = float(fmt["duration"])

    streams = ffprobe_data.get("streams")
    if isinstance(streams, list):
        for st in streams:
            if not isinstance(st, dict):
                continue
            ctype = st.get("codec_type")
            start_pts = st.get("start_pts")
            if ctype == "audio" and meta.first_audio_pts is None and isinstance(start_pts, int):
                meta.first_audio_pts = start_pts
            elif ctype == "video" and meta.first_video_pts is None and isinstance(start_pts, int):
                meta.first_video_pts = start_pts

    with tsopen(ts_path) as ts:
        meta.packet_size = ts.packet_size

        # 1. PAT
        pat = next(ts.sections(ProgramAssociationSection), None)
        if pat is not None:
            meta.transport_stream_id = pat.transport_stream_id
            meta.program_number, meta.pmt_pid = _select_main_program(pat, ffprobe_data)

        # 2. SDT actual (0x42) and first TOT near start of recording
        ts.seek(0)
        max_early_bytes = min(file_size, 40 * 1024 * 1024)
        for section in ts.sections(ServiceDescriptionSection, TimeOffsetSection):
            if isinstance(section, ServiceDescriptionSection):
                if section.table_id == 0x42 and meta.service_name is None:
                    meta.original_network_id = section.original_network_id
                    if meta.transport_stream_id is None:
                        meta.transport_stream_id = section.transport_stream_id
                    for svc in section.services:
                        if meta.program_number is None or svc.service_id == meta.program_number:
                            for desc in svc.descriptors.get(ServiceDescriptor, []):
                                meta.service_name = str(desc.service_name).strip()
                                meta.service_provider = str(desc.service_provider_name).strip()
                            break
            elif (
                isinstance(section, TimeOffsetSection)
                and meta.tot_first_time is None
                and section.JST_time is not None
            ):
                meta.tot_first_time = section.JST_time
                if section.pcr is not None and meta.first_pcr is None:
                    meta.first_pcr = section.pcr
            if meta.service_name is not None and meta.tot_first_time is not None:
                break
            if ts.tell() > max_early_bytes:
                break

        # 3. EIT p/f actual (0x4E, section 0) sampled near 1/3, 1/2, or 15% of file
        for frac in (0.33, 0.50, 0.15):
            if meta.event_name is not None:
                break
            seek_pos = (int(file_size * frac) // meta.packet_size) * meta.packet_size
            ts.seek(seek_pos)
            limit_pos = min(file_size, seek_pos + 30 * 1024 * 1024)
            for eit in ts.sections(EventInformationSection):
                if (
                    eit.table_id == 0x4E
                    and eit.section_number == 0
                    and (meta.program_number is None or eit.service_id == meta.program_number)
                    and eit.events
                ):
                    ev = eit.events[0]
                    meta.event_id = ev.event_id
                    if ev.start_time is not None:
                        meta.start_time = ev.start_time
                    if ev.duration is not None:
                        meta.duration_seconds = ev.duration.total_seconds()
                    for desc in ev.descriptors.get(ShortEventDescriptor, []):
                        if desc.event_name_char is not None:
                            meta.event_name = str(desc.event_name_char).strip()
                        if desc.text_char is not None:
                            meta.event_description = str(desc.text_char).strip()
                    if meta.event_name is not None:
                        break
                if ts.tell() > limit_pos:
                    break

    # 4. Scan all PMT versions to discover full-seg Profile A caption PIDs (component_tag == 0x30)
    if meta.pmt_pid is not None:
        with tsopen(ts_path) as ts:
            seen_pmt_keys: set[tuple[int, tuple[tuple[int, int], ...]]] = set()
            for pmt in ts.sections(ProgramMapSection, pids=[meta.pmt_pid]):
                if meta.program_number is not None and pmt.program_number != meta.program_number:
                    continue
                if meta.pcr_pid is None:
                    meta.pcr_pid = pmt.PCR_PID
                key = (pmt.version_number, tuple((m.elementary_PID, m.stream_type) for m in pmt.maps))
                if key in seen_pmt_keys:
                    continue
                seen_pmt_keys.add(key)
                raw_pmt = bytes(pmt._packet)
                for m in pmt.maps:
                    meta.used_pids.add(m.elementary_PID)
                    if m.stream_type in (0x02, 0x1B, 0x24) and meta.video_pid is None:
                        meta.video_pid = m.elementary_PID
                    elif m.stream_type in (0x0F, 0x11, 0x03, 0x04) and meta.audio_pid is None:
                        meta.audio_pid = m.elementary_PID
                    elif m.stream_type == 0x06:
                        tags = [d.component_tag for d in m.descriptors.get(StreamIdentifierDescriptor, [])]
                        dids = [d.data_component_id for d in m.descriptors.get(DataComponentDescriptor, [])]
                        # Full-seg Profile A caption: component_tag == 0x30 (exclude superimpose 0x38)
                        if 0x30 in tags or (0x0008 in dids and 0x38 not in tags):
                            if m.elementary_PID not in meta.caption_pids:
                                meta.caption_pids.append(m.elementary_PID)
                            if not meta.caption_es_descriptors:
                                meta.caption_es_descriptors = _extract_raw_pmt_caption_descriptors(
                                    raw_pmt, m.elementary_PID
                                )

    # Match ffprobe start_pts to the selected program's exact audio/video PIDs when available
    # (prevents picking a 1seg stream in multi-service terrestrial TS).
    if isinstance(streams, list):
        matched_aud: int | None = None
        matched_vid: int | None = None
        for st in streams:
            if not isinstance(st, dict):
                continue
            start_pts = st.get("start_pts")
            if not isinstance(start_pts, int):
                continue
            sid_raw = st.get("id")
            st_pid: int | None = None
            if isinstance(sid_raw, str):
                with contextlib.suppress(ValueError):
                    st_pid = int(sid_raw, 0)
            if meta.audio_pid is not None and st_pid == meta.audio_pid and matched_aud is None:
                matched_aud = start_pts
            if meta.video_pid is not None and st_pid == meta.video_pid and matched_vid is None:
                matched_vid = start_pts
        if matched_aud is not None:
            meta.first_audio_pts = matched_aud
        if matched_vid is not None:
            meta.first_video_pts = matched_vid

    captions: list[CaptionPES] = []
    if scan_captions:
        primary_cap_pid = meta.caption_pids[0] if meta.caption_pids else None
        captions, first_pcr_raw, first_pcr_u, last_pcr_u, pcr_dur_s = _scan_caption_stream(
            ts_path,
            primary_cap_pid,
            pcr_pid=meta.pcr_pid,
            used_pids_out=meta.used_pids,
            meta_for_streams=meta,
        )
        _apply_caption_stats(meta, captions, first_pcr_raw, first_pcr_u, last_pcr_u, pcr_dur_s)

    return meta, captions


def inspect_ts(ts_path: Path, *, scan_captions: bool = True) -> TSMetadata:
    """Inspect an ARIB MPEG-TS file using `ariblib` and `ffprobe`."""
    meta, _ = _inspect_ts_internal(ts_path, scan_captions=scan_captions)
    return meta


def extract_captions(
    ts_path: Path,
    caption_pid: int | None = None,
    meta: TSMetadata | None = None,
) -> tuple[list[CaptionPES], TSMetadata]:
    """Extract all ARIB Profile A caption PES packets (management + statements) from `ts_path`."""
    if meta is None and caption_pid is None:
        meta, captions = _inspect_ts_internal(ts_path, scan_captions=True)
        if not meta.caption_pids:
            raise ValueError(f"No ARIB caption PID (component_tag=0x30) found in {ts_path}")
        return captions, meta

    if meta is None:
        meta = inspect_ts(ts_path, scan_captions=False)

    cap_pid = caption_pid if caption_pid is not None else (meta.caption_pids[0] if meta.caption_pids else None)
    if cap_pid is None:
        raise ValueError(f"No ARIB caption PID (component_tag=0x30) found in {ts_path}")

    captions, first_pcr_raw, first_pcr_u, last_pcr_u, pcr_dur_s = _scan_caption_stream(
        ts_path,
        cap_pid,
        pcr_pid=meta.pcr_pid,
        used_pids_out=meta.used_pids,
        meta_for_streams=meta,
    )
    _apply_caption_stats(meta, captions, first_pcr_raw, first_pcr_u, last_pcr_u, pcr_dur_s)
    return captions, meta
