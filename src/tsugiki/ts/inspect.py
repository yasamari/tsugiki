"""ARIB MPEG-TS metadata inspection and caption PES extraction using `tsukumijima/ariblib` + NumPy."""

from __future__ import annotations

import contextlib
import json
import math
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

import numpy as np
from ariblib import tsopen
from ariblib.descriptors import (
    ServiceDescriptor,
    ShortEventDescriptor,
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
from ariblib.sections import (
    EventInformationSection,
    ProgramAssociationSection,
    ServiceDescriptionSection,
    TimeOffsetSection,
)

from tsugiki.models import CaptionPES, TSMetadata
from tsugiki.ts.caption import parse_arib_caption_pes_body
from tsugiki.ts.packets import PTS_HZ, PTSUnwrapper, extract_pcr_base, parse_pes_pts

CHUNK_PACKETS = 65536  # ~12.3 MB per sequential read chunk
FAST_INDEX_MIN_BYTES = 40 * 1024 * 1024
FAST_INDEX_OFFSETS = (0.12, 0.23, 0.34, 0.45, 0.56, 0.67, 0.78, 0.89)
FAST_INDEX_MIN_HIT_WINDOWS = 3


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


def _detect_ts_layout(f: BinaryIO) -> tuple[int, int, int]:
    """Detect `(packet_size, header_offset, first_packet_pos)` for 188B TS or 192B M2TS."""
    f.seek(0)
    head = f.read(192 * 16)
    for pkt_size, hdr_off in ((188, 0), (192, 4)):
        limit = min(len(head) - pkt_size * 3 - hdr_off, pkt_size * 2)
        for pos in range(max(0, limit)):
            if (
                head[pos + hdr_off] == 0x47
                and head[pos + pkt_size + hdr_off] == 0x47
                and head[pos + 2 * pkt_size + hdr_off] == 0x47
            ):
                return pkt_size, hdr_off, pos
    return 188, 0, 0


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


def _parse_pmt_section_into_meta(
    sec: bytes,
    meta: TSMetadata,
    seen_pmt_keys: set[tuple[int, int, tuple[tuple[int, int], ...]]],
) -> bool:
    """Parse a raw PMT section (starting at `table_id=0x02`) into `meta`.

    Returns True if a new caption PID was discovered.
    """
    if len(sec) < 16 or sec[0] != 0x02:
        return False
    section_length = ((sec[1] & 0x0F) << 8) | sec[2]
    total_len = 3 + section_length
    if total_len > len(sec) or total_len < 16:
        return False

    prog_num = (sec[3] << 8) | sec[4]
    if meta.program_number is not None and prog_num != meta.program_number:
        return False

    version_number = (sec[5] >> 1) & 0x1F
    pcr_pid = ((sec[8] & 0x1F) << 8) | sec[9]
    if meta.pcr_pid is None and pcr_pid != 0x1FFF:
        meta.pcr_pid = pcr_pid

    section_end = total_len - 4  # exclude CRC32
    program_info_len = ((sec[10] & 0x0F) << 8) | sec[11]
    pos = 12 + program_info_len
    if pos > section_end:
        return False

    es_entries: list[tuple[int, int, bytes]] = []
    while pos + 5 <= section_end:
        stream_type = sec[pos]
        es_pid = ((sec[pos + 1] & 0x1F) << 8) | sec[pos + 2]
        es_info_len = ((sec[pos + 3] & 0x0F) << 8) | sec[pos + 4]
        desc_start = pos + 5
        desc_end = min(desc_start + es_info_len, section_end)
        es_entries.append((es_pid, stream_type, sec[desc_start:desc_end]))
        pos = desc_end

    key = (prog_num, version_number, tuple((p, st) for p, st, _ in es_entries))
    if key in seen_pmt_keys:
        return False
    seen_pmt_keys.add(key)

    found_new_cap = False
    for es_pid, stream_type, raw_desc in es_entries:
        meta.used_pids.add(es_pid)
        if stream_type in (0x02, 0x1B, 0x24) and meta.video_pid is None:
            meta.video_pid = es_pid
        elif stream_type in (0x0F, 0x11, 0x03, 0x04) and meta.audio_pid is None:
            meta.audio_pid = es_pid
        elif stream_type == 0x06:
            tags: list[int] = []
            dids: list[int] = []
            dpos = 0
            while dpos + 2 <= len(raw_desc):
                dtag, dlen = raw_desc[dpos], raw_desc[dpos + 1]
                dend = dpos + 2 + dlen
                if dend > len(raw_desc):
                    break
                if dtag == 0x52 and dlen >= 1:
                    tags.append(raw_desc[dpos + 2])
                elif dtag == 0xFD and dlen >= 2:
                    dids.append((raw_desc[dpos + 2] << 8) | raw_desc[dpos + 3])
                dpos = dend
            # Full-seg Profile A caption: component_tag == 0x30 (exclude superimpose 0x38)
            if 0x30 in tags or (0x0008 in dids and 0x38 not in tags):
                if es_pid not in meta.caption_pids:
                    meta.caption_pids.append(es_pid)
                    found_new_cap = True
                if not meta.caption_es_descriptors:
                    meta.caption_es_descriptors = _extract_raw_pmt_caption_descriptors(
                        sec[:total_len], es_pid
                    )
    return found_new_cap


class _PsiAccumulator:
    """Minimal PSI section reassembler for a single PID (e.g. PMT)."""

    __slots__ = ("_buf", "_expected")

    def __init__(self) -> None:
        self._buf = bytearray()
        self._expected = 0

    def reset(self) -> None:
        self._buf.clear()
        self._expected = 0

    def feed(self, pkt: bytes) -> bytes | None:
        if transport_error_indicator(pkt) or not has_payload(pkt):
            return None
        prev_pay, cur_pay = get_payload(pkt)

        completed: bytes | None = None
        if payload_unit_start_indicator(pkt):
            if self._buf and prev_pay:
                self._buf.extend(prev_pay)
                if self._expected > 0 and len(self._buf) >= self._expected:
                    completed = bytes(self._buf[: self._expected])
            self._buf = bytearray(cur_pay)
            if len(self._buf) >= 3:
                self._expected = 3 + (((self._buf[1] & 0x0F) << 8) | self._buf[2])
            else:
                self._expected = 0
        elif self._buf:
            self._buf.extend(cur_pay)
            if self._expected == 0 and len(self._buf) >= 3:
                self._expected = 3 + (((self._buf[1] & 0x0F) << 8) | self._buf[2])

        if completed is None and self._expected > 0 and len(self._buf) >= self._expected:
            completed = bytes(self._buf[: self._expected])
            self.reset()
        return completed


def _select_main_program(
    pat: ProgramAssociationSection,
    ffprobe_data: dict[str, object],
) -> tuple[int | None, int | None]:
    """Select the main service program_number and PMT PID from PAT + optional ffprobe."""
    prog_to_pmt = {e.program_number: e.program_map_PID for e in pat.pids if e.program_number != 0}
    if not prog_to_pmt:
        return None, None

    if len(prog_to_pmt) == 1:
        pnum, pmt_pid = next(iter(prog_to_pmt.items()))
        return pnum, pmt_pid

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
    pmt_pid: int | None = None,
    collect_captions: bool = True,
) -> tuple[list[CaptionPES], int | None, int | None, int | None, float | None]:
    """Single-pass NumPy-accelerated scan for PMT updates, PCR, stream health, and caption PES.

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

    vid_total = vid_unreadable = 0
    aud_total = aud_unreadable = 0
    cap_total = cap_unreadable = 0
    last_cc: int | None = None

    pmt_acc = _PsiAccumulator()
    seen_pmt_keys: set[tuple[int, int, tuple[tuple[int, int], ...]]] = set()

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

    with open(ts_path, "rb") as f:
        pkt_size, hdr_off, start_pos = _detect_ts_layout(f)
        f.seek(start_pos)
        chunk_bytes = CHUNK_PACKETS * pkt_size
        leftover = b""

        while True:
            raw = f.read(chunk_bytes)
            if not raw:
                break
            if leftover:
                raw = leftover + raw
            n_pkts = len(raw) // pkt_size
            if n_pkts == 0:
                leftover = raw
                break
            used_len = n_pkts * pkt_size
            leftover = raw[used_len:]

            arr = np.frombuffer(raw, dtype=np.uint8, count=used_len).reshape(n_pkts, pkt_size)
            ts_arr = arr[:, hdr_off : hdr_off + 188] if hdr_off else arr
            pids = ((ts_arr[:, 1].astype(np.uint16) & 0x1F) << 8) | ts_arr[:, 2]

            if used_pids_out is not None:
                for u_pid in np.unique(pids):
                    val = int(u_pid)
                    if val != 0x1FFF:
                        used_pids_out.add(val)

            # 1. Process PMT packets in this chunk first so newly appearing caption/video/audio/PCR PIDs
            #    are discovered before processing the chunk's caption packets.
            if pmt_pid is not None and meta_for_streams is not None:
                pmt_indices = np.flatnonzero(pids == pmt_pid)
                for idx in pmt_indices:
                    sec = pmt_acc.feed(ts_arr[idx].tobytes())
                    if sec is not None:
                        _parse_pmt_section_into_meta(sec, meta_for_streams, seen_pmt_keys)
                if collect_captions and cap_pid is None and meta_for_streams.caption_pids:
                    cap_pid = meta_for_streams.caption_pids[0]
                if pcr_pid is None and meta_for_streams.pcr_pid is not None:
                    pcr_pid = meta_for_streams.pcr_pid

            # 2. Sample video/audio scrambling status (first 200 packets of each)
            if meta_for_streams is not None:
                vid_pid = meta_for_streams.video_pid
                aud_pid = meta_for_streams.audio_pid
                if vid_pid is not None and vid_total < 200:
                    need = 200 - vid_total
                    v_idx = np.flatnonzero(pids == vid_pid)[:need]
                    if len(v_idx):
                        vid_total += len(v_idx)
                        vid_unreadable += int(np.count_nonzero(ts_arr[v_idx, 3] & 0xC0))
                if aud_pid is not None and aud_total < 200:
                    need = 200 - aud_total
                    a_idx = np.flatnonzero(pids == aud_pid)[:need]
                    if len(a_idx):
                        aud_total += len(a_idx)
                        aud_unreadable += int(np.count_nonzero(ts_arr[a_idx, 3] & 0xC0))

            # 3. Build combined mask of PCR packets and caption packets so arrival order is preserved
            has_pcr_flag = ((ts_arr[:, 3] & 0x20) != 0) & (ts_arr[:, 4] >= 7) & ((ts_arr[:, 5] & 0x10) != 0)
            if pcr_pid is not None:
                pcr_mask = (pids == pcr_pid) & has_pcr_flag
            else:
                pcr_mask = has_pcr_flag

            if cap_pid is not None:
                interesting = np.flatnonzero(pcr_mask | (pids == cap_pid))
            else:
                interesting = np.flatnonzero(pcr_mask)

            for idx in interesting:
                pkt = ts_arr[idx].tobytes()
                p = int(pids[idx])

                if transport_error_indicator(pkt):
                    if cap_pid is not None and p == cap_pid:
                        pes_buf.clear()
                    continue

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


def _sample_window_captions(
    ts_arr: np.ndarray,
    pids: np.ndarray,
    cap_pid: int,
) -> tuple[int, int, int, list[str]]:
    """Extract caption statement count and scrambling stats from a single sampled chunk.

    Returns `(stmt_count, cap_total, cap_unreadable, sample_texts)`.
    """
    cap_indices = np.flatnonzero(pids == cap_pid)
    if len(cap_indices) == 0:
        return 0, 0, 0, []

    pes_buf = bytearray()
    last_cc: int | None = None
    stmt_count = 0
    cap_total = 0
    cap_unreadable = 0
    texts: list[str] = []

    def consume_pes(raw_bytes: bytes) -> None:
        nonlocal stmt_count
        if len(raw_bytes) < 14 or raw_bytes[0:3] != b"\x00\x00\x01":
            return
        pes_len = int.from_bytes(raw_bytes[4:6], "big")
        if pes_len > 0:
            expected = pes_len + 6
            if len(raw_bytes) < expected:
                return
            raw_bytes = raw_bytes[:expected]
        if parse_pes_pts(raw_bytes) is None:
            return
        parsed = parse_arib_caption_pes_body(raw_bytes)
        if parsed is None:
            return
        _, is_mgmt, is_clear, text = parsed
        if not is_mgmt and not is_clear:
            stmt_count += 1
            if len(texts) < 2 and text:
                texts.append(text)

    for idx in cap_indices:
        pkt = ts_arr[idx].tobytes()
        if transport_error_indicator(pkt):
            pes_buf.clear()
            continue
        if not has_payload(pkt):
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
                consume_pes(bytes(pes_buf))
            pes_buf = bytearray(cur)
        elif pes_buf:
            pes_buf.extend(cur)

        if len(pes_buf) >= 6 and pes_buf[0:3] == b"\x00\x00\x01":
            declared = int.from_bytes(pes_buf[4:6], "big")
            if declared > 0 and len(pes_buf) >= declared + 6:
                consume_pes(bytes(pes_buf))
                pes_buf = bytearray()

    if pes_buf:
        consume_pes(bytes(pes_buf))

    return stmt_count, cap_total, cap_unreadable, texts


def _fast_sample_streams_and_captions(ts_path: Path, meta: TSMetadata) -> bool:
    """Seek-sample 8 interior windows to detect PMT, stream health, and caption presence.

    Returns True if the result is decisive, or False if the caller should fall back to
    a full 1-pass scan (borderline caption presence).
    """
    file_size = meta.file_size
    if file_size < FAST_INDEX_MIN_BYTES or meta.pmt_pid is None:
        return False

    win_bytes = max(2 * 1024 * 1024, min(4 * 1024 * 1024, file_size // 150))
    seen_pmt_keys: set[tuple[int, int, tuple[tuple[int, int], ...]]] = set()
    pmt_pid = meta.pmt_pid

    vid_total = vid_unreadable = 0
    aud_total = aud_unreadable = 0
    cap_total = cap_unreadable = 0
    hit_windows = 0
    total_stmts = 0
    samples: list[tuple[float, str]] = []
    first_pcr_raw: int | None = None
    last_pcr_raw: int | None = None

    with open(ts_path, "rb") as f:
        pkt_size, hdr_off, start_pos = _detect_ts_layout(f)
        win_pkts = win_bytes // pkt_size
        aligned_win = win_pkts * pkt_size

        def read_window(offset: int) -> tuple[np.ndarray, np.ndarray] | None:
            aligned = start_pos + ((max(0, offset - start_pos)) // pkt_size) * pkt_size
            if aligned >= file_size:
                return None
            f.seek(aligned)
            raw = f.read(aligned_win)
            n = len(raw) // pkt_size
            if n == 0:
                return None
            arr = np.frombuffer(raw, dtype=np.uint8, count=n * pkt_size).reshape(n, pkt_size)
            ts_arr = arr[:, hdr_off : hdr_off + 188] if hdr_off else arr
            pids = ((ts_arr[:, 1].astype(np.uint16) & 0x1F) << 8) | ts_arr[:, 2]
            return ts_arr, pids

        # Sample interior windows for PMT + stream health + caption activity
        window_buffers: list[tuple[float, np.ndarray, np.ndarray]] = []
        for frac in FAST_INDEX_OFFSETS:
            win = read_window(int(file_size * frac))
            if win is None:
                continue
            ts_arr, pids = win
            pmt_acc = _PsiAccumulator()
            for idx in np.flatnonzero(pids == pmt_pid):
                sec = pmt_acc.feed(ts_arr[idx].tobytes())
                if sec is not None:
                    _parse_pmt_section_into_meta(sec, meta, seen_pmt_keys)
            window_buffers.append((frac, ts_arr, pids))

        # Also check head/tail PCR for duration estimate when EIT duration is missing
        if meta.duration_seconds is not None and meta.stream_duration is None:
            meta.stream_duration = meta.duration_seconds

        pcr_pid = meta.pcr_pid
        for pos_offset, take_first in ((start_pos, True), (max(start_pos, file_size - 2 * 1024 * 1024), False)):
            win = read_window(pos_offset)
            if win is None:
                continue
            ts_arr, pids = win
            has_pcr = ((ts_arr[:, 3] & 0x20) != 0) & (ts_arr[:, 4] >= 7) & ((ts_arr[:, 5] & 0x10) != 0)
            pcr_idx = np.flatnonzero((pids == pcr_pid) & has_pcr) if pcr_pid is not None else np.flatnonzero(has_pcr)
            if len(pcr_idx):
                chosen = pcr_idx[0] if take_first else pcr_idx[-1]
                pcr_val = extract_pcr_base(ts_arr[chosen].tobytes())
                if take_first and pcr_val is not None:
                    first_pcr_raw = pcr_val
                elif not take_first and pcr_val is not None:
                    last_pcr_raw = pcr_val

        if first_pcr_raw is not None:
            meta.first_pcr = first_pcr_raw
            if last_pcr_raw is not None:
                u = PTSUnwrapper()
                u0 = u.unwrap(first_pcr_raw)
                u1 = u.unwrap(last_pcr_raw)
                span_s = (u1 - u0) / PTS_HZ
                if 0.0 < span_s < 12 * 3600:
                    meta.stream_duration = max(meta.stream_duration or 0.0, span_s)

        vid_pid = meta.video_pid
        aud_pid = meta.audio_pid
        cap_pid = meta.caption_pids[0] if meta.caption_pids else None

        for frac, ts_arr, pids in window_buffers:
            if vid_pid is not None and vid_total < 200:
                v_idx = np.flatnonzero(pids == vid_pid)[: 200 - vid_total]
                if len(v_idx):
                    vid_total += len(v_idx)
                    vid_unreadable += int(np.count_nonzero(ts_arr[v_idx, 3] & 0xC0))
            if aud_pid is not None and aud_total < 200:
                a_idx = np.flatnonzero(pids == aud_pid)[: 200 - aud_total]
                if len(a_idx):
                    aud_total += len(a_idx)
                    aud_unreadable += int(np.count_nonzero(ts_arr[a_idx, 3] & 0xC0))

            if cap_pid is not None:
                stmts, c_tot, c_unr, texts = _sample_window_captions(ts_arr, pids, cap_pid)
                cap_total += c_tot
                cap_unreadable += c_unr
                if stmts > 0:
                    hit_windows += 1
                    total_stmts += stmts
                    est_sec = round((meta.stream_duration or 0.0) * frac, 1)
                    for txt in texts:
                        if len(samples) < 8:
                            samples.append((est_sec, txt))

    meta.video_available = vid_total > 0 and (vid_unreadable / vid_total) <= 0.5
    meta.audio_available = aud_total > 0 and (aud_unreadable / aud_total) <= 0.5
    meta.caption_available = cap_total == 0 or (cap_unreadable / cap_total) <= 0.5

    if not meta.caption_pids:
        meta.has_caption = False
        return True

    if hit_windows == 0:
        meta.has_caption = False
        return True

    if hit_windows >= FAST_INDEX_MIN_HIT_WINDOWS and meta.caption_available:
        meta.has_caption = True
        meta.caption_statement_count = total_stmts
        meta.caption_main_body_count = total_stmts
        meta.caption_samples = samples
        return True

    # Borderline (1..2 hit windows or unreadable caption packets): fall back to full 1-pass scan
    return False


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


def _inspect_ts_internal(
    ts_path: Path,
    *,
    scan_captions: bool,
    fast_index: bool = False,
    skip_captions_if: Callable[[TSMetadata], bool] | None = None,
) -> tuple[TSMetadata, list[CaptionPES]]:
    ts_path = Path(ts_path)
    file_size = ts_path.stat().st_size
    ffprobe_data: dict[str, object] = {} if fast_index else probe_ffprobe_timings(ts_path)

    meta = TSMetadata(path=ts_path, file_size=file_size, packet_size=188)

    def _apply_ffprobe_streams(data: dict[str, object]) -> None:
        fmt = data.get("format")
        if isinstance(fmt, dict) and fmt.get("duration") is not None:
            with contextlib.suppress(TypeError, ValueError):
                meta.stream_duration = float(fmt["duration"])

        streams = data.get("streams")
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

    if ffprobe_data:
        _apply_ffprobe_streams(ffprobe_data)

    with tsopen(ts_path) as ts:
        meta.packet_size = ts.packet_size

        # 1. PAT
        pat = next(ts.sections(ProgramAssociationSection), None)
        if pat is not None:
            meta.transport_stream_id = pat.transport_stream_id
            progs_in_pat = [e for e in pat.pids if e.program_number != 0]
            if len(progs_in_pat) > 1 and not ffprobe_data:
                ffprobe_data = probe_ffprobe_timings(ts_path)
                _apply_ffprobe_streams(ffprobe_data)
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

        # Early exit for excluded channels before EIT / caption scanning
        if skip_captions_if is not None and skip_captions_if(meta):
            return meta, []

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

    # 4. Fast sampled path for bulk indexing (falls back to 1-pass full scan on borderline cases)
    if fast_index and scan_captions:
        if _fast_sample_streams_and_captions(ts_path, meta):
            return meta, []

    # 5. Single-pass NumPy scan for PMT + PCR + stream health + (optional) caption PES
    captions: list[CaptionPES] = []
    if scan_captions:
        captions, first_pcr_raw, first_pcr_u, last_pcr_u, pcr_dur_s = _scan_caption_stream(
            ts_path,
            meta.caption_pids[0] if meta.caption_pids else None,
            pcr_pid=meta.pcr_pid,
            used_pids_out=meta.used_pids,
            meta_for_streams=meta,
            pmt_pid=meta.pmt_pid,
        )
        _apply_caption_stats(meta, captions, first_pcr_raw, first_pcr_u, last_pcr_u, pcr_dur_s)
    elif meta.pmt_pid is not None:
        # When scan_captions=False, still discover PMT/video/audio/caption PIDs in one NumPy pass
        _scan_caption_stream(
            ts_path,
            None,
            pcr_pid=meta.pcr_pid,
            used_pids_out=meta.used_pids,
            meta_for_streams=meta,
            pmt_pid=meta.pmt_pid,
            collect_captions=False,
        )

    # Match ffprobe start_pts to the selected program's exact audio/video PIDs when available
    streams = ffprobe_data.get("streams")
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

    return meta, captions


def inspect_ts(
    ts_path: Path,
    *,
    scan_captions: bool = True,
    fast_index: bool = False,
    skip_captions_if: Callable[[TSMetadata], bool] | None = None,
) -> TSMetadata:
    """Inspect an ARIB MPEG-TS file using `ariblib` and NumPy."""
    meta, _ = _inspect_ts_internal(
        ts_path,
        scan_captions=scan_captions,
        fast_index=fast_index,
        skip_captions_if=skip_captions_if,
    )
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
