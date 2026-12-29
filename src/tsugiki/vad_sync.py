"""Chapter + Silero-VAD (ONNX) caption synchronization when source audio is unavailable.

When a source TS provides readable ARIB captions (`component_tag=0x30`) but its audio
stream is unavailable for waveform matching, we align the source caption timeline against
Silero-VAD human speech probabilities extracted from the target TS's non-CM program parts
(defined by the target's `.chapter.txt`).
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.fft import irfft, next_fast_len, rfft
from scipy.ndimage import uniform_filter1d

from tsugiki.audio_sync import extract_mono_audio
from tsugiki.chapters import ProgramPart, extract_program_parts, parse_chapter_file
from tsugiki.models import AlignmentSegment, CaptionPES, SyncResult, TSMetadata
from tsugiki.ts.inspect import extract_captions, inspect_ts
from tsugiki.ts.packets import PTS_HZ, PTSUnwrapper

logger = logging.getLogger(__name__)

VAD_SAMPLE_RATE = 16000
VAD_CHUNK_SAMPLES = 512  # 32 ms @ 16 kHz
VAD_CONTEXT_SAMPLES = 64
ALIGN_FPS = 20  # 50 ms grid for FFT cross-correlation

# Japanese broadcast anime closed captions are typically displayed ~0.5s before speech onset
# (字幕の先出し), and anime dialogue runs ~7 chars/sec (~0.14s/char).
DEFAULT_CAPTION_LEAD_SEC = 0.50
DEFAULT_SEC_PER_CHAR = 0.14
_BRACKET_SFX_RE = re.compile(r"（[^）]*）|\([^)]*\)")


def resolve_vad_model_path(explicit_path: Path | None = None) -> Path:
    """Resolve the path to `silero_vad.onnx`."""
    if explicit_path is not None:
        if not explicit_path.is_file():
            raise FileNotFoundError(f"Silero VAD ONNX model not found: {explicit_path}")
        return explicit_path

    env_path = os.environ.get("TSUGIKI_SILERO_VAD_MODEL")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p

    raise FileNotFoundError(
        "Silero VAD ONNX model not found. Set TSUGIKI_SILERO_VAD_MODEL or run inside the Nix flake environment."
    )


class SileroVADOnnx:
    """Minimal pure-NumPy + ONNX Runtime wrapper for Silero VAD v5 (`silero_vad.onnx`)."""

    def __init__(self, model_path: Path, *, num_threads: int = 1) -> None:
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = max(1, num_threads)
        self._session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )
        self._sr = np.array(VAD_SAMPLE_RATE, dtype=np.int64)

    def predict_segment(self, audio_16k: np.ndarray) -> np.ndarray:
        """Compute per-32ms speech probability in `[0, 1]` for a 16 kHz mono float32 segment."""
        n = audio_16k.size
        if n == 0:
            return np.zeros((0,), dtype=np.float32)

        pad = (-n) % VAD_CHUNK_SAMPLES
        if pad:
            audio = np.pad(audio_16k, (0, pad), mode="constant").astype(np.float32, copy=False)
        else:
            audio = audio_16k.astype(np.float32, copy=False)

        n_chunks = audio.size // VAD_CHUNK_SAMPLES
        probs = np.empty(n_chunks, dtype=np.float32)
        state = np.zeros((2, 1, 128), dtype=np.float32)
        context = np.zeros((1, VAD_CONTEXT_SAMPLES), dtype=np.float32)

        for i in range(n_chunks):
            chunk = audio[i * VAD_CHUNK_SAMPLES : (i + 1) * VAD_CHUNK_SAMPLES].reshape(1, VAD_CHUNK_SAMPLES)
            inp = np.concatenate((context, chunk), axis=1)
            out, state = self._session.run(None, {"input": inp, "state": state, "sr": self._sr})
            probs[i] = float(np.asarray(out).reshape(-1)[0])
            context = inp[:, -VAD_CONTEXT_SAMPLES:]

        return probs


def resample_to_grid(
    values: np.ndarray,
    src_hz: float,
    dst_hz: int,
    duration_sec: float,
) -> np.ndarray:
    """Linearly resample a 1D curve from `src_hz` onto a uniform `dst_hz` grid of `duration_sec`."""
    n_dst = max(1, int(round(duration_sec * dst_hz)))
    if values.size == 0:
        return np.zeros(n_dst, dtype=np.float32)
    src_t = (np.arange(values.size, dtype=np.float64) + 0.5) / src_hz
    dst_t = (np.arange(n_dst, dtype=np.float64) + 0.5) / dst_hz
    return np.interp(dst_t, src_t, values).astype(np.float32)


def build_caption_activity(
    captions: list[CaptionPES],
    src_anchor_pcr: int,
    src_duration: float,
    fps: int = ALIGN_FPS,
    *,
    caption_lead_sec: float = DEFAULT_CAPTION_LEAD_SEC,
    sec_per_char: float = DEFAULT_SEC_PER_CHAR,
    tail_pad_sec: float = 45.0,
) -> np.ndarray:
    """Build a `[0, 1]` expected-speech activity curve at `fps` Hz from ARIB caption PES packets.

    Strips parenthetical speaker/SFX markers (e.g. `（話者名）`, `（水の音）`) so non-speech SFX
    captions do not pollute speech correlation, estimates spoken duration from Japanese character
    count, and shifts by `caption_lead_sec` to account for standard broadcast caption anticipation.
    Adds `tail_pad_sec` of trailing zeros so short source tail margins never clip correlation lags.
    """
    n = max(1, int(round((src_duration + max(0.0, tail_pad_sec)) * fps)) + 1)
    sig = np.zeros(n, dtype=np.float32)

    stmts: list[tuple[float, bool, str]] = []
    for cap in captions:
        if cap.is_management:
            continue
        t = (cap.pts_unwrapped - src_anchor_pcr) / PTS_HZ
        stmts.append((t, cap.is_clear_only, cap.text))
    stmts.sort(key=lambda x: x[0])

    for idx, (t, is_clear, text) in enumerate(stmts):
        if is_clear:
            continue
        spoken = _BRACKET_SFX_RE.sub("", text).strip()
        if text and not spoken:
            # Pure sound-effect caption (e.g. "（水の音）"): not human speech
            continue
        est_dur = min(4.0, max(0.5, len(spoken) * sec_per_char)) if spoken else 2.2
        if idx + 1 < len(stmts):
            next_gap = stmts[idx + 1][0] - t
            if next_gap > 0.0:
                est_dur = min(est_dur, max(0.3, next_gap))

        # Broadcast captions appear ~caption_lead_sec before the spoken voice onset
        speech_t0 = t + caption_lead_sec
        speech_t1 = speech_t0 + est_dur
        i0 = max(0, int(round(speech_t0 * fps)))
        i1 = min(n, int(round(speech_t1 * fps)))
        if i1 > i0:
            sig[i0:i1] = 1.0

    return uniform_filter1d(sig, size=max(3, int(0.3 * fps))).astype(np.float32)


def _compute_ncc_curve(
    needle: np.ndarray,
    haystack: np.ndarray,
) -> np.ndarray | None:
    """Compute normalized cross-correlation across all valid lags `[0 .. n_hay - n_needle]`."""
    n_needle = needle.size
    n_hay = haystack.size
    if n_needle == 0 or n_hay < n_needle:
        return None
    x = (needle - float(np.mean(needle))).astype(np.float64)
    y = (haystack - float(np.mean(haystack))).astype(np.float64)
    x_norm = float(np.linalg.norm(x))
    if x_norm < 1e-6:
        return None

    fft_len = next_fast_len(n_hay + n_needle)
    corr_full = np.asarray(irfft(rfft(y, n=fft_len) * np.conj(rfft(x, n=fft_len)), n=fft_len))
    n_lags = n_hay - n_needle + 1
    valid = corr_full[:n_lags]

    y_sq_csum = np.concatenate(([0.0], np.cumsum(y * y)))
    idx = np.arange(n_lags)
    y_win_norm = np.sqrt(np.maximum(y_sq_csum[idx + n_needle] - y_sq_csum[idx], 1e-12))
    return valid / (x_norm * y_win_norm)


def _robust_bg_stats(
    ncc_full: np.ndarray,
    lo: int,
    hi: int,
    peak_k: int,
    *,
    fps: int = ALIGN_FPS,
) -> tuple[float, float]:
    """Estimate background median and MAD excluding +/-5s around `peak_k`.

    When the restricted window `[lo, hi]` is narrow (< 40s), uses the full lag curve
    so the autocorrelation peak itself cannot inflate the background median/MAD.
    """
    min_bg_frames = int(round(40.0 * fps))
    if (hi - lo + 1) < min_bg_frames and ncc_full.size > (hi - lo + 1):
        bg_lo, bg_hi = 0, ncc_full.size - 1
    else:
        bg_lo, bg_hi = lo, hi

    excl = int(round(5.0 * fps))
    bg_slice = ncc_full[bg_lo : bg_hi + 1]
    rel_peak = peak_k - bg_lo
    mask = np.ones(bg_slice.size, dtype=bool)
    e0 = max(0, rel_peak - excl)
    e1 = min(bg_slice.size, rel_peak + excl + 1)
    mask[e0:e1] = False
    bg = bg_slice[mask] if np.count_nonzero(mask) >= 10 else bg_slice

    med = float(np.median(bg))
    mad = float(np.median(np.abs(bg - med))) * 1.4826 + 1e-6
    return med, mad


def _correlate_1d(
    needle: np.ndarray,
    haystack: np.ndarray,
    *,
    min_lag: int = 0,
    max_lag: int | None = None,
    fps: int = ALIGN_FPS,
) -> tuple[int, float, float]:
    """Find best start index `k` in `haystack` maximizing normalized correlation with `needle`.

    Returns `(best_k, peak_corr, z_score)`.
    """
    ncc_full = _compute_ncc_curve(needle, haystack)
    if ncc_full is None:
        return max(0, min_lag), 0.0, 0.0

    lo = max(0, min_lag)
    hi = min(ncc_full.size - 1, max_lag if max_lag is not None else (ncc_full.size - 1))
    if hi < lo:
        return lo, 0.0, 0.0

    sub = ncc_full[lo : hi + 1]
    rel_best = int(np.argmax(sub))
    best_k = lo + rel_best
    peak = float(sub[rel_best])
    med, mad = _robust_bg_stats(ncc_full, lo, hi, best_k, fps=fps)
    z = (peak - med) / mad
    return best_k, peak, z


def _correlate_1d_top_peaks(
    needle: np.ndarray,
    haystack: np.ndarray,
    *,
    min_lag: int = 0,
    max_lag: int | None = None,
    fps: int = ALIGN_FPS,
    max_peaks: int = 3,
    min_sep_sec: float = 15.0,
) -> list[tuple[int, float, float]]:
    """Return up to `max_peaks` well-separated local peaks `(k, peak_corr, z_score)`."""
    ncc_full = _compute_ncc_curve(needle, haystack)
    if ncc_full is None:
        return []

    lo = max(0, min_lag)
    hi = min(ncc_full.size - 1, max_lag if max_lag is not None else (ncc_full.size - 1))
    if hi < lo:
        return []

    sub = ncc_full[lo : hi + 1].copy()
    sep = max(1, int(round(min_sep_sec * fps)))
    peaks: list[tuple[int, float, float]] = []
    for _ in range(max_peaks):
        rel = int(np.argmax(sub))
        val = float(sub[rel])
        if val <= -1e8:
            break
        k = lo + rel
        med, mad = _robust_bg_stats(ncc_full, lo, hi, k, fps=fps)
        z = (val - med) / mad
        peaks.append((k, val, z))
        s0 = max(0, rel - sep)
        s1 = min(sub.size, rel + sep + 1)
        sub[s0:s1] = -1e9
    return peaks


def align_captions_to_vad_parts(
    cap_sig: np.ndarray,
    part_vads: list[tuple[ProgramPart, np.ndarray]],
    *,
    src_duration: float,
    tgt_duration: float,
    fps: int = ALIGN_FPS,
    local_refine_sec: float = 20.0,
) -> SyncResult:
    """Align source caption activity against target Silero-VAD program parts.

    Handles both CM-free sources (e.g. AT-X) and CM-containing sources (e.g. terrestrial):
    1. Computes independent top-k correlation peaks for every speech-bearing part.
    2. Checks Stage-1 global CM-free alignment (`virtual_vad`) and accepts it ONLY when
       every major speech part independently agrees within `+/-3.5s` of the CM-free prior.
    3. For CM-containing sources, selects the globally optimal strictly monotonic chain of
       independent part matches via DP (maximizing `duration * peak_corr`), then performs
       bracketed re-search for any skipped/low-speech parts between confirmed anchors.
    """
    if not part_vads or cap_sig.size == 0:
        return SyncResult(
            segments=[],
            source_duration=src_duration,
            target_duration=tgt_duration,
            matched_source_seconds=0.0,
            mean_confidence=0.0,
            source_anchor="pcr",
        )

    smooth_win = max(3, int(0.3 * fps))
    smoothed_parts: list[tuple[ProgramPart, np.ndarray]] = [
        (part, uniform_filter1d(vad, size=smooth_win).astype(np.float32)) for part, vad in part_vads
    ]
    n_parts = len(smoothed_parts)
    speech_ratios = [
        float(np.mean(vad > 0.35)) if vad.size > 0 else 0.0 for _, vad in smoothed_parts
    ]

    cum_u: list[int] = []
    acc = 0
    for _, vad in smoothed_parts:
        cum_u.append(acc)
        acc += vad.size

    indep_peaks: dict[int, list[tuple[int, float, float]]] = {}
    for idx, (part, vad) in enumerate(smoothed_parts):
        if part.duration >= 20.0 and speech_ratios[idx] >= 0.08:
            indep_peaks[idx] = _correlate_1d_top_peaks(vad, cap_sig, fps=fps, max_peaks=3)

    virtual_vad = np.concatenate([v for _, v in smoothed_parts])
    global_k, global_peak, global_z = _correlate_1d(virtual_vad, cap_sig, fps=fps)
    logger.debug(
        "VAD Stage 1 global CM-free correlation: src_start=%.2fs, corr=%.3f, z=%.2f",
        global_k / fps,
        global_peak,
        global_z,
    )

    major_indices = [
        i
        for i, (part, _) in enumerate(smoothed_parts)
        if part.duration >= 45.0 and speech_ratios[i] >= 0.10
    ]
    use_global_prior = global_z >= 4.0 and global_peak >= 0.15
    if use_global_prior and major_indices:
        tol_frames = int(round(3.5 * fps))
        for idx in major_indices:
            expected_k = global_k + cum_u[idx]
            peaks = indep_peaks.get(idx, [])
            agrees = any(
                abs(k - expected_k) <= tol_frames and z >= 3.0 and corr >= 0.15
                for k, corr, z in peaks
            )
            if not agrees:
                logger.debug(
                    "VAD Stage 1 CM-free prior rejected: part %d (%s) independent=%s vs expected=%.2fs",
                    idx,
                    smoothed_parts[idx][0].label,
                    [(round(k / fps, 1), round(c, 3), round(z, 1)) for k, c, z in peaks[:2]],
                    expected_k / fps,
                )
                use_global_prior = False
                break

    if use_global_prior:
        # A confident peak on a short part that contradicts the global prior invalidates it.
        tol_frames = int(round(3.5 * fps))
        for idx, peaks in indep_peaks.items():
            if idx in major_indices or not peaks:
                continue
            top_k, top_corr, top_z = max(peaks, key=lambda p: p[1])
            if top_z >= 4.0 and top_corr >= 0.30 and abs(top_k - (global_k + cum_u[idx])) > tol_frames:
                logger.debug(
                    "VAD Stage 1 global prior rejected: minor part %d (%s) has a strong independent peak "
                    "at %.2fs (corr=%.3f, z=%.1f) vs expected %.2fs",
                    idx,
                    smoothed_parts[idx][0].label,
                    top_k / fps,
                    top_corr,
                    top_z,
                    (global_k + cum_u[idx]) / fps,
                )
                use_global_prior = False
                break

    chosen_by_idx: dict[int, tuple[int, float]] = {}

    if use_global_prior:
        prev_src_end = 0.0
        for idx, (part, vad) in enumerate(smoothed_parts):
            expected_src_k = global_k + cum_u[idx]
            if speech_ratios[idx] >= 0.12 and part.duration >= 60.0:
                margin = int(round(local_refine_sec * fps))
                loc_k, loc_peak, loc_z = _correlate_1d(
                    vad,
                    cap_sig,
                    min_lag=max(int(round(prev_src_end * fps)), expected_src_k - margin),
                    max_lag=expected_src_k + margin,
                    fps=fps,
                )
                if loc_z >= 3.5 and loc_peak >= 0.15:
                    chosen_k, conf = loc_k, loc_peak
                else:
                    chosen_k, conf = expected_src_k, max(global_peak, loc_peak)
            else:
                chosen_k, conf = expected_src_k, global_peak
            chosen_by_idx[idx] = (chosen_k, conf)
            prev_src_end = max(prev_src_end, chosen_k / fps + part.duration - 1.0)
    else:
        nodes: list[tuple[int, int, float, float]] = []
        for idx, peaks in indep_peaks.items():
            part = smoothed_parts[idx][0]
            for k, corr, z in peaks:
                if z >= 3.5 and corr >= 0.15:
                    nodes.append((idx, k, corr, part.duration * corr))
        nodes.sort(key=lambda x: (x[0], x[1]))

        if nodes:
            m = len(nodes)
            dp = [node[3] for node in nodes]
            prev = [-1] * m
            tol_frames = int(round(1.0 * fps))
            for i in range(m):
                pi, ki, _, wi = nodes[i]
                for j in range(i):
                    pj, kj, _, _ = nodes[j]
                    if pj >= pi:
                        continue
                    end_j = kj + smoothed_parts[pj][1].size
                    if end_j <= ki + tol_frames:
                        cand = dp[j] + wi
                        if cand > dp[i]:
                            dp[i] = cand
                            prev[i] = j
            best_i = max(range(m), key=lambda i: dp[i])
            cur = best_i
            while cur != -1:
                p_idx, k_val, corr_val, _ = nodes[cur]
                chosen_by_idx[p_idx] = (k_val, corr_val)
                cur = prev[cur]

        for idx in range(n_parts):
            if idx in chosen_by_idx:
                continue
            part, vad = smoothed_parts[idx]
            if part.duration < 15.0:
                continue
            prev_anchors = [j for j in chosen_by_idx if j < idx]
            next_anchors = [j for j in chosen_by_idx if j > idx]
            lo_k = 0
            if prev_anchors:
                pj = max(prev_anchors)
                lo_k = max(0, chosen_by_idx[pj][0] + smoothed_parts[pj][1].size - int(round(1.0 * fps)))
            hi_k = cap_sig.size - vad.size
            if next_anchors:
                nj = min(next_anchors)
                hi_k = min(hi_k, chosen_by_idx[nj][0] - vad.size + int(round(1.0 * fps)))
            if hi_k < lo_k:
                continue
            loc_k, loc_peak, loc_z = _correlate_1d(vad, cap_sig, min_lag=lo_k, max_lag=hi_k, fps=fps)
            min_z = 3.0 if speech_ratios[idx] >= 0.08 else 3.5
            min_corr = 0.15 if speech_ratios[idx] >= 0.08 else 0.20
            if loc_z >= min_z and loc_peak >= min_corr:
                chosen_by_idx[idx] = (loc_k, loc_peak)

    segments: list[AlignmentSegment] = []
    for idx in sorted(chosen_by_idx):
        part, _ = smoothed_parts[idx]
        chosen_k, conf = chosen_by_idx[idx]
        src_start = chosen_k / fps
        src_end = src_start + part.duration
        offset = part.start - src_start
        segments.append(
            AlignmentSegment(
                src_start=src_start,
                src_end=src_end,
                offset=offset,
                slope=1.0,
                intercept=offset,
                confidence=round(float(conf), 3),
                jitter_ms=0.0,
            )
        )

    matched_sec = sum(s.duration for s in segments)
    mean_conf = (
        sum(s.confidence * s.duration for s in segments) / matched_sec if matched_sec > 0 else 0.0
    )

    return SyncResult(
        segments=segments,
        source_duration=src_duration,
        target_duration=tgt_duration,
        matched_source_seconds=matched_sec,
        mean_confidence=mean_conf,
        source_anchor="pcr",
    )


def synchronize_with_chapters_vad(
    source_path: Path,
    target_path: Path,
    chapter_path: Path,
    *,
    source_meta: TSMetadata | None = None,
    target_meta: TSMetadata | None = None,
    source_captions: list[CaptionPES] | None = None,
    vad_model_path: Path | None = None,
    num_threads: int = 1,
) -> SyncResult:
    """Synchronize a source TS to `target_path` using `.chapter.txt` + Silero VAD without source audio."""
    if source_captions is None or source_meta is None:
        source_captions, source_meta = extract_captions(source_path, meta=source_meta)
    if target_meta is None:
        target_meta = inspect_ts(target_path, scan_captions=False)

    if source_meta.first_pcr is None:
        raise ValueError(f"Could not determine first PCR in source TS: {source_path}")
    if target_meta.first_audio_pts is None:
        raise ValueError(f"Could not determine first_audio_pts in target TS: {target_path}")

    # Convert OGM chapter timestamps (video-relative) into target audio-relative seconds
    # using 33-bit wrap-safe PTS arithmetic.
    vid_to_aud_sec = 0.0
    if target_meta.first_video_pts is not None:
        vid_pts_near = PTSUnwrapper().map_near(target_meta.first_video_pts, target_meta.first_audio_pts)
        vid_to_aud_sec = (vid_pts_near - target_meta.first_audio_pts) / PTS_HZ

    chapters = parse_chapter_file(chapter_path, total_duration=target_meta.stream_duration)
    raw_parts = extract_program_parts(chapters)
    if not raw_parts:
        raise ValueError(f"No non-CM program parts found in chapter file: {chapter_path}")

    audio_parts = [
        ProgramPart(
            start=max(0.0, p.start + vid_to_aud_sec),
            end=max(0.0, p.end + vid_to_aud_sec),
            names=p.names,
        )
        for p in raw_parts
    ]

    logger.info(
        "Running Silero-VAD on %d non-CM program part(s) from %s...",
        len(audio_parts),
        chapter_path.name,
    )
    tgt_audio_16k = extract_mono_audio(
        target_path,
        sample_rate=VAD_SAMPLE_RATE,
        audio_pid=target_meta.audio_pid,
        program_number=target_meta.program_number,
    )
    tgt_duration = float(tgt_audio_16k.size) / VAD_SAMPLE_RATE

    model_path = resolve_vad_model_path(vad_model_path)
    vad = SileroVADOnnx(model_path, num_threads=num_threads)

    part_vads: list[tuple[ProgramPart, np.ndarray]] = []
    vad_hz = VAD_SAMPLE_RATE / VAD_CHUNK_SAMPLES  # 31.25 Hz
    for part in audio_parts:
        s0 = int(round(part.start * VAD_SAMPLE_RATE))
        s1 = min(tgt_audio_16k.size, int(round(part.end * VAD_SAMPLE_RATE)))
        if s1 <= s0:
            continue
        clipped_part = ProgramPart(
            start=s0 / VAD_SAMPLE_RATE,
            end=s1 / VAD_SAMPLE_RATE,
            names=part.names,
        )
        probs = vad.predict_segment(tgt_audio_16k[s0:s1])
        grid_probs = resample_to_grid(probs, src_hz=vad_hz, dst_hz=ALIGN_FPS, duration_sec=clipped_part.duration)
        part_vads.append((clipped_part, grid_probs))

    src_duration = source_meta.stream_duration or 1810.0
    cap_sig = build_caption_activity(
        source_captions,
        src_anchor_pcr=source_meta.first_pcr,
        src_duration=src_duration,
        fps=ALIGN_FPS,
    )

    return align_captions_to_vad_parts(
        cap_sig,
        part_vads,
        src_duration=src_duration,
        tgt_duration=tgt_duration,
        fps=ALIGN_FPS,
    )
