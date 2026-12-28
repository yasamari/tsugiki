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
from tsugiki.ts.packets import PTS_HZ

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
) -> np.ndarray:
    """Build a `[0, 1]` expected-speech activity curve at `fps` Hz from ARIB caption PES packets.

    Strips parenthetical speaker/SFX markers (e.g. `（話者名）`, `（水の音）`) so non-speech SFX
    captions do not pollute speech correlation, estimates spoken duration from Japanese character
    count, and shifts by `caption_lead_sec` to account for standard broadcast caption anticipation.
    """
    n = max(1, int(round(src_duration * fps)) + 1)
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


def _correlate_1d(
    needle: np.ndarray,
    haystack: np.ndarray,
    *,
    min_lag: int = 0,
    max_lag: int | None = None,
) -> tuple[int, float, float]:
    """Find best start index `k` in `haystack` maximizing normalized correlation with `needle`.

    Returns `(best_k, peak_corr, z_score)`.
    """
    n_needle = needle.size
    n_hay = haystack.size
    if n_needle == 0 or n_hay < n_needle:
        return 0, 0.0, 0.0

    lo = max(0, min_lag)
    hi = min(n_hay - n_needle, max_lag if max_lag is not None else (n_hay - n_needle))
    if hi < lo:
        return lo, 0.0, 0.0

    x = (needle - float(np.mean(needle))).astype(np.float64)
    y = (haystack - float(np.mean(haystack))).astype(np.float64)
    x_norm = float(np.linalg.norm(x))
    if x_norm < 1e-6:
        return lo, 0.0, 0.0

    fft_len = next_fast_len(n_hay + n_needle)
    corr_full = np.asarray(irfft(rfft(y, n=fft_len) * np.conj(rfft(x, n=fft_len)), n=fft_len))
    valid = corr_full[lo : hi + 1]

    # Local window norm of haystack for true Pearson-like normalization
    y_sq_csum = np.concatenate(([0.0], np.cumsum(y * y)))
    idx = np.arange(lo, hi + 1)
    y_win_norm = np.sqrt(np.maximum(y_sq_csum[idx + n_needle] - y_sq_csum[idx], 1e-12))
    ncc = valid / (x_norm * y_win_norm)

    rel_best = int(np.argmax(ncc))
    best_k = lo + rel_best
    peak = float(ncc[rel_best])
    med = float(np.median(ncc))
    mad = float(np.median(np.abs(ncc - med))) * 1.4826 + 1e-6
    z = (peak - med) / mad
    return best_k, peak, z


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

    Stage 1: Concatenates all non-CM program parts into a single virtual CM-free timeline
    and performs global FFT correlation (ideal for CM-free sources such as AT-X).
    Stage 2: Refines each dialogue-bearing part locally within `+/- local_refine_sec`
    (or falls back to monotonic per-part global search if Stage 1 peak is weak, e.g.
    when the source channel also contains mid-episode CMs).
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

    # Smooth VAD curves slightly (0.3s) to match broadcast caption cadence
    smooth_win = max(3, int(0.3 * fps))
    smoothed_parts: list[tuple[ProgramPart, np.ndarray]] = [
        (part, uniform_filter1d(vad, size=smooth_win).astype(np.float32)) for part, vad in part_vads
    ]

    # Stage 1: Global alignment on virtual CM-free timeline
    virtual_vad = np.concatenate([v for _, v in smoothed_parts])
    global_k, global_peak, global_z = _correlate_1d(virtual_vad, cap_sig)
    logger.debug(
        "VAD Stage 1 global CM-free correlation: src_start=%.2fs, corr=%.3f, z=%.2f",
        global_k / fps,
        global_peak,
        global_z,
    )

    # Compute initial per-part source start positions from Stage 1
    use_global_prior = global_z >= 4.0 and global_peak >= 0.15
    cumulative_u = 0
    segments: list[AlignmentSegment] = []

    prev_src_end = 0.0
    for part, vad in smoothed_parts:
        part_frames = vad.size
        speech_ratio = float(np.mean(vad > 0.35)) if part_frames > 0 else 0.0

        if use_global_prior:
            expected_src_k = global_k + cumulative_u
            cumulative_u += part_frames
            # Only locally refine parts that actually have substantial speech (e.g. A-part, B-part);
            # pure music/OP parts inherit the global CM-free alignment directly.
            if speech_ratio >= 0.12 and part.duration >= 60.0:
                margin = int(round(local_refine_sec * fps))
                loc_k, loc_peak, loc_z = _correlate_1d(
                    vad,
                    cap_sig,
                    min_lag=max(int(round(prev_src_end * fps)), expected_src_k - margin),
                    max_lag=expected_src_k + margin,
                )
                # Accept local refinement if strong; if within 0.35s of global CM-free prior,
                # keep global lock when global peak is strong, or blend smoothly.
                if loc_z >= 3.5 and loc_peak >= 0.15:
                    chosen_k = loc_k
                    conf = loc_peak
                else:
                    chosen_k = expected_src_k
                    conf = max(global_peak, loc_peak)
            else:
                chosen_k = expected_src_k
                conf = global_peak
        else:
            # Fallback for sources that ALSO contain mid-episode CMs: monotonic per-part search
            if speech_ratio < 0.08 or part.duration < 45.0:
                continue
            loc_k, loc_peak, loc_z = _correlate_1d(
                vad,
                cap_sig,
                min_lag=int(round(prev_src_end * fps)),
            )
            if loc_z < 3.5 or loc_peak < 0.15:
                continue
            chosen_k = loc_k
            conf = loc_peak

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
        prev_src_end = max(prev_src_end, src_end - 1.0)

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
    vid_to_aud_sec = 0.0
    if target_meta.first_video_pts is not None:
        vid_to_aud_sec = (target_meta.first_video_pts - target_meta.first_audio_pts) / PTS_HZ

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
    tgt_audio_16k = extract_mono_audio(target_path, sample_rate=VAD_SAMPLE_RATE)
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
