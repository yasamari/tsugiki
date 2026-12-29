"""Piecewise audio synchronization for cross-channel TV anime MPEG-TS recordings.

Handles differing commercial breaks (CMs), missing CMs (e.g. AT-X vs BS11/BS朝日),
and broadcast audio loudness/EQ differences via a two-stage coarse-to-fine pipeline:
1. Coarse multi-segment discovery using frequency-normalized log-spectral features,
   FFT windowed probing, candidate offset clustering, and Viterbi segmentation.
2. Fine sub-millisecond refinement using GCC-PHAT waveform cross-correlation.
"""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

import numpy as np
from scipy.fft import irfft, next_fast_len, rfft
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from tsugiki.models import AlignmentSegment, SyncResult, TSMetadata

logger = logging.getLogger(__name__)

SAMPLE_RATE = 8000
FRAME_HZ = 20  # 50 ms hop
HOP_SAMPLES = SAMPLE_RATE // FRAME_HZ  # 400 samples
N_FFT = 512
N_BANDS = 20


def extract_mono_audio(
    ts_path: Path,
    sample_rate: int = SAMPLE_RATE,
    *,
    audio_pid: int | None = None,
    program_number: int | None = None,
) -> np.ndarray:
    """Decode primary audio stream of `ts_path` into mono float32 PCM at `sample_rate` Hz.

    Uses `aresample=async=1` so minor MPEG-TS packet drops are padded with silence,
    keeping sample index locked to presentation timestamp (PTS).
    When `audio_pid` or `program_number` is supplied, explicitly selects that full-seg
    audio stream (preventing 1seg stream mismatches in multi-service terrestrial TS).
    """
    map_candidates: list[str] = []
    if audio_pid is not None:
        map_candidates.append(f"0:i:0x{audio_pid:x}")
    if program_number is not None:
        map_candidates.append(f"0:p:{program_number}:a:0")
    map_candidates.append("0:a:0")

    last_err = ""
    for stream_spec in map_candidates:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(ts_path),
            "-vn",
            "-sn",
            "-dn",
            "-map",
            stream_spec,
            "-af",
            "aresample=async=1",
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.stdout:
            audio = np.frombuffer(proc.stdout, dtype=np.float32)
            if audio.size > 0:
                return audio.copy()
        last_err = proc.stderr.decode("utf-8", errors="replace").strip()

    raise RuntimeError(f"ffmpeg audio extraction failed for {ts_path}: {last_err}")


def _make_log_filterbank(sample_rate: int, n_fft: int, n_bands: int) -> np.ndarray:
    """Create triangular log-spaced filterbank covering 180 Hz .. 3600 Hz."""
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    edges = np.geomspace(180.0, min(3600.0, sample_rate * 0.45), n_bands + 2)
    fb = np.zeros((n_bands, freqs.size), dtype=np.float32)
    for b in range(n_bands):
        left, center, right = edges[b], edges[b + 1], edges[b + 2]
        up = (freqs - left) / max(center - left, 1e-6)
        down = (right - freqs) / max(right - center, 1e-6)
        fb[b] = np.maximum(0.0, np.minimum(up, down))
    # Normalize each band weight sum
    sums = fb.sum(axis=1, keepdims=True)
    fb /= np.maximum(sums, 1e-6)
    return fb


def compute_spectral_features(
    audio: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    hop: int = HOP_SAMPLES,
    n_fft: int = N_FFT,
    n_bands: int = N_BANDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute loudness-invariant normalized log-band spectrogram and per-frame RMS energy.

    Returns:
        features: shape (n_frames, n_bands), L2-normalized along bands (mean-subtracted)
        energy: shape (n_frames,), RMS amplitude per frame
    """
    if audio.size < n_fft:
        return np.zeros((0, n_bands), dtype=np.float32), np.zeros((0,), dtype=np.float32)

    n_frames = 1 + (audio.size - n_fft) // hop
    # Strided framing view (zero-copy)
    strides = (audio.strides[0] * hop, audio.strides[0])
    frames = np.lib.stride_tricks.as_strided(audio, shape=(n_frames, n_fft), strides=strides)

    energy = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1)).astype(np.float32)
    window = np.hanning(n_fft).astype(np.float32)
    spec = np.abs(rfft(frames * window, n=n_fft, axis=1)).astype(np.float32)

    fb = _make_log_filterbank(sample_rate, n_fft, n_bands)
    band_mag = spec @ fb.T  # (n_frames, n_bands)
    log_band = np.log1p(band_mag * 20.0)

    # Subtract per-frame spectral mean and per-band rolling mean (high-pass in time)
    # so static broadcaster EQ differences cancel out completely!
    log_band -= log_band.mean(axis=1, keepdims=True)
    # Also subtract slow time mean (15s window) per band to make features robust to EQ tilt
    if n_frames > FRAME_HZ * 4:
        slow = uniform_filter1d(log_band, size=min(n_frames, FRAME_HZ * 15), axis=0, mode="nearest")
        log_band = log_band - slow

    # L2-normalize each frame vector
    norms = np.linalg.norm(log_band, axis=1, keepdims=True)
    silent = (energy < 1e-4) | (norms[:, 0] < 1e-5)
    feats = log_band / np.maximum(norms, 1e-6)
    feats[silent] = 0.0
    return feats.astype(np.float32), energy


def _discover_candidate_offsets(
    src_feats: np.ndarray,
    src_energy: np.ndarray,
    tgt_feats: np.ndarray,
    frame_hz: int = FRAME_HZ,
    probe_sec: float = 12.0,
    step_sec: float = 4.0,
) -> list[float]:
    """Find candidate constant offsets (tgt_time - src_time) via FFT windowed cross-correlation."""
    n_src, n_bands = src_feats.shape
    n_tgt = tgt_feats.shape[0]
    probe_len = min(int(probe_sec * frame_hz), n_src, n_tgt)
    step = max(1, int(step_sec * frame_hz))
    if probe_len < frame_hz * 2:
        return []

    fft_len = next_fast_len(n_tgt + probe_len)
    # Precompute target FFT across all bands: shape (n_bands, fft_len//2 + 1)
    tgt_fft = np.asarray(rfft(tgt_feats.T, n=fft_len, axis=1))

    # Precompute active frame count in target for normalization
    tgt_active = (np.linalg.norm(tgt_feats, axis=1) > 0.1).astype(np.float32)
    tgt_active_csum = np.concatenate(([0.0], np.cumsum(tgt_active)))

    # Collect (offset_frames, zscore, ncc) votes
    votes: list[tuple[int, float, float]] = []
    valid_len = n_tgt - probe_len + 1
    if valid_len <= 0:
        return []

    for start in range(0, n_src - probe_len + 1, step):
        win = src_feats[start : start + probe_len]
        active_src = float(np.count_nonzero(src_energy[start : start + probe_len] > 5e-4))
        if active_src < probe_len * 0.25:
            continue

        # Cross-correlate win against tgt_feats: reverse win along time for FFT convolution
        win_fft = np.asarray(rfft(win[::-1].T, n=fft_len, axis=1))
        corr_full = np.asarray(irfft(np.sum(tgt_fft * win_fft, axis=0), n=fft_len))
        # Lag `j` in corr_full[probe_len - 1 + j] corresponds to tgt[j : j + probe_len]
        corr = corr_full[probe_len - 1 : probe_len - 1 + valid_len]

        # Normalize by geometric mean of active frames in window
        tgt_win_active = tgt_active_csum[probe_len : probe_len + valid_len] - tgt_active_csum[:valid_len]
        denom = np.sqrt(np.maximum(active_src * np.maximum(tgt_win_active, 1.0), 1.0))
        ncc = corr / denom

        # Extract top 2 non-overlapping peaks for this probe (handles repeated eyecatches/jingles)
        mean_val = float(np.mean(ncc))
        std_val = float(np.std(ncc)) + 1e-6
        work = ncc.copy()
        for _ in range(2):
            best_j = int(np.argmax(work))
            peak_ncc = float(work[best_j])
            z = (peak_ncc - mean_val) / std_val
            if peak_ncc >= 0.18 and z >= 5.0:
                offset_frames = best_j - start
                votes.append((offset_frames, z, peak_ncc))
            # Suppress neighborhood (+/- 2 seconds)
            lo = max(0, best_j - frame_hz * 2)
            hi = min(valid_len, best_j + frame_hz * 2 + 1)
            work[lo:hi] = -1e9

    if not votes:
        return []

    # Cluster offset votes within +/- 0.5 seconds
    tol = max(2, int(0.5 * frame_hz))
    votes.sort(key=lambda v: v[0])
    clusters: list[list[tuple[int, float, float]]] = []
    for v in votes:
        if not clusters or (v[0] - clusters[-1][-1][0]) > tol:
            clusters.append([v])
        else:
            clusters[-1].append(v)

    # Keep clusters with >= 2 votes, or a single very confident vote (e.g. short C-part/preview)
    candidates: list[tuple[float, float]] = []  # (offset_sec, total_weight)
    for cl in clusters:
        max_ncc = max(v[2] for v in cl)
        max_z = max(v[1] for v in cl)
        if len(cl) >= 2 or (max_ncc >= 0.35 and max_z >= 8.0):
            weights = np.array([v[1] * v[2] for v in cl], dtype=np.float64)
            offsets = np.array([v[0] for v in cl], dtype=np.float64)
            weighted_off = float(np.sum(offsets * weights) / np.sum(weights))
            candidates.append((weighted_off / frame_hz, float(np.sum(weights))))

    # Sort by weight descending, keep top 16 candidate offsets
    candidates.sort(key=lambda c: c[1], reverse=True)
    # Deduplicate any close candidates after weighted averaging
    dedup: list[float] = []
    for off_sec, _ in candidates:
        if all(abs(off_sec - existing) > 0.6 for existing in dedup):
            dedup.append(off_sec)
        if len(dedup) >= 16:
            break
    dedup.sort()
    return dedup


def _segment_with_viterbi(
    src_feats: np.ndarray,
    tgt_feats: np.ndarray,
    candidate_offsets: list[float],
    frame_hz: int = FRAME_HZ,
    min_confidence: float = 0.25,
) -> list[tuple[int, int, float, float]]:
    """Use Viterbi DP over {UNMATCHED, offset_0, ..., offset_K-1} to segment the episode.

    Returns list of (src_start_frame, src_end_frame, coarse_offset_sec, mean_sim).
    """
    n_src = src_feats.shape[0]
    n_tgt = tgt_feats.shape[0]
    k = len(candidate_offsets)
    if k == 0 or n_src == 0:
        return []

    # Compute smoothed cosine similarity curve for each candidate offset: shape (k, n_src)
    sim_matrix = np.full((k, n_src), -0.2, dtype=np.float32)
    raw_sim_matrix = np.zeros((k, n_src), dtype=np.float32)
    smooth_win = max(3, int(1.5 * frame_hz))

    for idx, off_sec in enumerate(candidate_offsets):
        d = int(round(off_sec * frame_hz))
        src_lo = max(0, -d)
        src_hi = min(n_src, n_tgt - d)
        if src_hi <= src_lo:
            continue
        dots = np.sum(src_feats[src_lo:src_hi] * tgt_feats[src_lo + d : src_hi + d], axis=1)
        raw_sim_matrix[idx, src_lo:src_hi] = dots
        # Smooth similarity while treating silent frames neutrally
        smoothed = uniform_filter1d(dots, size=smooth_win, mode="nearest")
        sim_matrix[idx, src_lo:src_hi] = smoothed

    # States: 0..k-1 are matched offsets; state k is UNMATCHED.
    # Threshold for preferring matched over unmatched:
    # slightly below min_confidence so dialogue pauses stay smoothly bridged,
    # while CM breaks (cosine sim ~ 0.0) drop cleanly into UNMATCHED.
    match_thresh = max(0.10, min_confidence * 0.60)
    switch_penalty = 3.0  # requires ~3.0 cumulative excess similarity to enter/switch state

    n_states = k + 1
    unmatched_state = k

    # Emission rewards: shape (n_src, n_states)
    emissions = np.zeros((n_src, n_states), dtype=np.float32)
    emissions[:, :k] = sim_matrix.T - match_thresh
    emissions[:, unmatched_state] = 0.0

    dp = np.zeros(n_states, dtype=np.float64)
    backptr = np.zeros((n_src, n_states), dtype=np.int16)

    # Initialize t=0
    dp[:] = emissions[0]
    dp[:k] -= switch_penalty * 0.5  # slight prior toward unmatched unless genuinely matched

    for t in range(1, n_src):
        best_prev_state = int(np.argmax(dp))
        best_prev_val = dp[best_prev_state]
        # Either stay in state s (no penalty) or transition from best_prev_state (minus switch_penalty)
        stay_scores = dp
        switch_scores = best_prev_val - switch_penalty
        use_stay = stay_scores >= switch_scores
        new_dp = np.where(use_stay, stay_scores, switch_scores) + emissions[t]
        backptr[t] = np.where(use_stay, np.arange(n_states, dtype=np.int16), best_prev_state)
        dp = new_dp

    # Backtrack optimal state sequence
    states = np.empty(n_src, dtype=np.int16)
    states[-1] = int(np.argmax(dp))
    for t in range(n_src - 2, -1, -1):
        states[t] = backptr[t + 1, states[t + 1]]

    # Extract contiguous matched runs
    min_seg_frames = max(frame_hz * 3, 1)  # >= 3 seconds
    segments: list[tuple[int, int, float, float]] = []
    t = 0
    while t < n_src:
        st = int(states[t])
        if st == unmatched_state:
            t += 1
            continue
        start = t
        while t < n_src and int(states[t]) == st:
            t += 1
        end = t
        if end - start < min_seg_frames:
            continue
        # Trim low-similarity edges so CM cut boundaries are crisp!
        seg_sim = sim_matrix[st, start:end]
        edge_thresh = match_thresh * 0.85
        good = np.flatnonzero(seg_sim >= edge_thresh)
        if good.size < min_seg_frames:
            continue
        trim_start = start + int(good[0])
        trim_end = start + int(good[-1]) + 1

        # Compute confidence using active frames inside the trimmed segment
        raw_seg = raw_sim_matrix[st, trim_start:trim_end]
        active = raw_seg != 0.0
        mean_sim = float(np.mean(raw_seg[active])) if np.any(active) else 0.0
        p75_sim = float(np.percentile(raw_seg[active], 75)) if np.any(active) else 0.0
        score = max(mean_sim, 0.5 * (mean_sim + p75_sim))
        if score >= min_confidence:
            segments.append((trim_start, trim_end, candidate_offsets[st], mean_sim))

    return segments


def _gcc_phat_offset(
    src_wave: np.ndarray,
    tgt_wave: np.ndarray,
    sample_rate: int,
    max_lag_sec: float,
) -> tuple[float, float] | None:
    """Compute sub-millisecond fine lag between equal-length waveforms using GCC-PHAT.

    Returns (lag_sec, peak_zscore) where positive lag means tgt is delayed relative to src.
    """
    n = min(src_wave.size, tgt_wave.size)
    if n < sample_rate:
        return None
    x = src_wave[:n].astype(np.float64)
    y = tgt_wave[:n].astype(np.float64)
    if np.std(x) < 1e-4 or np.std(y) < 1e-4:
        return None

    fft_len = next_fast_len(2 * n)
    X = rfft(x, n=fft_len)
    Y = rfft(y, n=fft_len)
    R = Y * np.conj(X)
    # Regularized PHAT weighting (suppresses pure noise bins)
    mag = np.abs(R)
    eps = np.percentile(mag, 25) * 0.1 + 1e-12
    cc = irfft(R / (mag + eps), n=fft_len)

    max_shift = min(int(round(max_lag_sec * sample_rate)), n // 2)
    # Assemble [-max_shift .. +max_shift]
    window = np.concatenate((cc[-max_shift:], cc[: max_shift + 1]))
    peak_idx = int(np.argmax(window))
    peak_val = float(window[peak_idx])
    med = float(np.median(window))
    mad = float(np.median(np.abs(window - med))) * 1.4826 + 1e-9
    z = (peak_val - med) / mad

    # Parabolic sub-sample interpolation around peak
    fine_idx = float(peak_idx)
    if 0 < peak_idx < window.size - 1:
        y0, y1, y2 = window[peak_idx - 1], window[peak_idx], window[peak_idx + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            fine_idx += 0.5 * (y0 - y2) / denom

    lag_samples = fine_idx - max_shift
    return lag_samples / sample_rate, z


def _refine_segment_waveform(
    src_bp: np.ndarray,
    tgt_bp: np.ndarray,
    src_start_sec: float,
    src_end_sec: float,
    coarse_offset: float,
    coarse_conf: float,
    sample_rate: int = SAMPLE_RATE,
) -> tuple[AlignmentSegment, float] | None:
    """Refine a coarse segment offset to sub-millisecond accuracy via GCC-PHAT.

    Returns `(AlignmentSegment, max_gcc_z)` or `None` if waveform correlation fails
    to confirm any match inside the segment (eliminating false coarse CM fragments).
    """
    dur = src_end_sec - src_start_sec
    win_sec = min(16.0, max(4.0, dur * 0.5))
    step_sec = max(8.0, min(25.0, dur / 6.0))
    max_lag_sec = 0.6

    # Probe multiple sub-windows along the segment to check consistency & any clock drift
    probe_centers: list[float] = []
    if dur <= win_sec * 1.3:
        probe_centers = [0.5 * (src_start_sec + src_end_sec)]
    else:
        t = src_start_sec + win_sec * 0.5
        while t <= src_end_sec - win_sec * 0.5 + 1e-6:
            probe_centers.append(t)
            t += step_sec
        if not probe_centers:
            probe_centers = [0.5 * (src_start_sec + src_end_sec)]

    measurements: list[tuple[float, float, float]] = []  # (src_t, total_offset_sec, zscore)
    for center in probe_centers:
        s0 = int(round((center - win_sec * 0.5) * sample_rate))
        s1 = int(round((center + win_sec * 0.5) * sample_rate))
        t0 = int(round((center - win_sec * 0.5 + coarse_offset) * sample_rate))
        t1 = int(round((center + win_sec * 0.5 + coarse_offset) * sample_rate))
        if s0 < 0 or t0 < 0 or s1 > src_bp.size or t1 > tgt_bp.size:
            continue
        res = _gcc_phat_offset(src_bp[s0:s1], tgt_bp[t0:t1], sample_rate, max_lag_sec=max_lag_sec)
        if res is not None and res[1] >= 6.0:
            fine_delta, z = res
            measurements.append((center, coarse_offset + fine_delta, z))

    # For short segments (< 16s), retry once across the full segment before discarding
    if not measurements and dur < 16.0:
        s0 = max(0, int(round(src_start_sec * sample_rate)))
        s1 = min(src_bp.size, int(round(src_end_sec * sample_rate)))
        t0 = max(0, int(round((src_start_sec + coarse_offset) * sample_rate)))
        t1 = min(tgt_bp.size, int(round((src_end_sec + coarse_offset) * sample_rate)))
        n_full = min(s1 - s0, t1 - t0)
        if n_full >= sample_rate:
            res = _gcc_phat_offset(
                src_bp[s0 : s0 + n_full],
                tgt_bp[t0 : t0 + n_full],
                sample_rate,
                max_lag_sec=max_lag_sec,
            )
            if res is not None and res[1] >= 6.0:
                measurements.append((0.5 * (src_start_sec + src_end_sec), coarse_offset + res[0], res[1]))

    if not measurements:
        logger.debug(
            "Dropping unverified coarse segment src=[%.1f..%.1f] off=%+.2fs conf=%.3f (no GCC-PHAT lock)",
            src_start_sec,
            src_end_sec,
            coarse_offset,
            coarse_conf,
        )
        return None

    max_gcc_z = max(m[2] for m in measurements)

    offsets = np.array([m[1] for m in measurements], dtype=np.float64)
    times = np.array([m[0] for m in measurements], dtype=np.float64)
    med_off = float(np.median(offsets))

    # Reject outliers > 50 ms from median
    inliers = np.abs(offsets - med_off) <= 0.050
    if np.count_nonzero(inliers) >= 2:
        times_in = times[inliers]
        offs_in = offsets[inliers]
    else:
        times_in = times
        offs_in = offsets

    final_off = float(np.median(offs_in))
    const_resid_ms = float(np.std(offs_in) * 1000.0) if offs_in.size > 1 else 0.0

    # Check if there is a genuine linear clock drift (e.g. > 15ms across segment)
    slope = 1.0
    intercept = final_off
    jitter_ms = const_resid_ms
    if offs_in.size >= 4 and (times_in[-1] - times_in[0]) >= 60.0:
        # Fit offset(t) = a * t + b  =>  tgt(t) = (1 + a) * t + b
        a, b = np.polyfit(times_in, offs_in, 1)
        lin_resid_ms = float(np.std(offs_in - (a * times_in + b)) * 1000.0)
        total_drift_ms = abs(a * dur) * 1000.0
        # Only use non-unit slope if drift is clearly significant (>15ms) and reasonable (<1%)
        if total_drift_ms > 15.0 and abs(a) < 0.01 and lin_resid_ms < const_resid_ms * 0.5:
            slope = float(1.0 + a)
            intercept = float(b)
            final_off = float(a * 0.5 * (src_start_sec + src_end_sec) + b)
            jitter_ms = lin_resid_ms

    return (
        AlignmentSegment(
            src_start=src_start_sec,
            src_end=src_end_sec,
            offset=final_off,
            slope=slope,
            intercept=intercept,
            confidence=coarse_conf,
            jitter_ms=round(jitter_ms, 2),
        ),
        max_gcc_z,
    )


def _merge_consistent_segments(
    segments: list[tuple[AlignmentSegment, float]],
) -> list[tuple[AlignmentSegment, float]]:
    """Merge adjacent segments that share virtually identical offsets across a short silence gap."""
    if len(segments) <= 1:
        return segments
    merged: list[tuple[AlignmentSegment, float]] = [segments[0]]
    for seg, seg_z in segments[1:]:
        prev, prev_z = merged[-1]
        gap = seg.src_start - prev.src_end
        off_diff = abs(seg.map_time(seg.src_start) - prev.map_time(seg.src_start))
        # Bridge short gaps (< 12s) if both sides have the exact same offset (within 25ms)
        if gap <= 12.0 and off_diff <= 0.025 and abs(prev.slope - seg.slope) < 1e-4:
            total_dur = prev.duration + seg.duration
            w_prev = prev.duration / max(total_dur, 1e-6)
            w_seg = seg.duration / max(total_dur, 1e-6)
            merged[-1] = (
                AlignmentSegment(
                    src_start=prev.src_start,
                    src_end=seg.src_end,
                    offset=w_prev * prev.offset + w_seg * seg.offset,
                    slope=w_prev * prev.slope + w_seg * seg.slope,
                    intercept=w_prev * prev.intercept + w_seg * seg.intercept,
                    confidence=w_prev * prev.confidence + w_seg * seg.confidence,
                    jitter_ms=max(prev.jitter_ms, seg.jitter_ms),
                ),
                max(prev_z, seg_z),
            )
        else:
            merged.append((seg, seg_z))
    return merged


def _bandpass_speech(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Bandpass filter 150 Hz - 3500 Hz for clean GCC-PHAT waveform correlation."""
    sos = butter(4, [150.0, min(3500.0, sample_rate * 0.45)], btype="bandpass", fs=sample_rate, output="sos")
    return sosfiltfilt(sos, audio.astype(np.float64)).astype(np.float32)


def _select_monotonic_coarse_segments(
    segments: list[tuple[int, int, float, float]],
    frame_hz: int = FRAME_HZ,
) -> list[tuple[int, int, float, float]]:
    """Select the highest-weight subset of segments that is strictly monotonic in BOTH source and target time.

    Eliminates false out-of-order matches caused by repeated music phrases, jingles, or sponsor audio.
    """
    if len(segments) <= 1:
        return segments

    n = len(segments)
    # Precompute target frame intervals and weights (duration * confidence)
    tgt_intervals = [
        (s[0] + s[2] * frame_hz, s[1] + s[2] * frame_hz) for s in segments
    ]
    weights = [(s[1] - s[0]) * max(s[3], 0.05) for s in segments]

    dp = list(weights)
    prev = [-1] * n
    tol = frame_hz * 1.0  # allow up to 1.0s overlap tolerance at cut edges

    for i in range(n):
        src_start_i = segments[i][0]
        tgt_start_i = tgt_intervals[i][0]
        for j in range(i):
            src_end_j = segments[j][1]
            tgt_end_j = tgt_intervals[j][1]
            if src_end_j <= src_start_i + tol and tgt_end_j <= tgt_start_i + tol:
                cand = dp[j] + weights[i]
                if cand > dp[i]:
                    dp[i] = cand
                    prev[i] = j

    best_idx = max(range(n), key=lambda i: dp[i])
    chosen: list[tuple[int, int, float, float]] = []
    cur = best_idx
    while cur != -1:
        chosen.append(segments[cur])
        cur = prev[cur]
    chosen.reverse()
    return chosen


def align_audio_arrays(
    src_audio: np.ndarray,
    tgt_audio: np.ndarray,
    *,
    sample_rate: int = SAMPLE_RATE,
    min_confidence: float = 0.25,
) -> SyncResult:
    """Align two mono PCM waveforms into piecewise-continuous matched segments."""
    src_dur = float(src_audio.size) / sample_rate
    tgt_dur = float(tgt_audio.size) / sample_rate

    src_feats, src_energy = compute_spectral_features(src_audio, sample_rate=sample_rate)
    tgt_feats, _ = compute_spectral_features(tgt_audio, sample_rate=sample_rate)

    candidates = _discover_candidate_offsets(src_feats, src_energy, tgt_feats, frame_hz=FRAME_HZ)
    logger.debug("Coarse candidate offsets (s): %s", [round(c, 2) for c in candidates])

    coarse_segments = _segment_with_viterbi(
        src_feats,
        tgt_feats,
        candidates,
        frame_hz=FRAME_HZ,
        min_confidence=min_confidence,
    )

    # Pass 2: Enforce chronological monotonicity in target time and re-segment cleanly
    # with only the surviving monotonic offsets so interrupted segments heal seamlessly.
    if coarse_segments:
        mono_segments = _select_monotonic_coarse_segments(coarse_segments, frame_hz=FRAME_HZ)
        surviving_offsets = sorted({s[2] for s in mono_segments})
        if len(surviving_offsets) < len(candidates) and surviving_offsets:
            coarse_segments = _segment_with_viterbi(
                src_feats,
                tgt_feats,
                surviving_offsets,
                frame_hz=FRAME_HZ,
                min_confidence=min_confidence,
            )
            coarse_segments = _select_monotonic_coarse_segments(coarse_segments, frame_hz=FRAME_HZ)

    if not coarse_segments:
        return SyncResult(
            segments=[],
            source_duration=src_dur,
            target_duration=tgt_dur,
            matched_source_seconds=0.0,
            mean_confidence=0.0,
        )

    src_bp = _bandpass_speech(src_audio, sample_rate=sample_rate)
    tgt_bp = _bandpass_speech(tgt_audio, sample_rate=sample_rate)

    refined_with_z: list[tuple[AlignmentSegment, float]] = []
    for f_start, f_end, coarse_off, coarse_conf in coarse_segments:
        res = _refine_segment_waveform(
            src_bp,
            tgt_bp,
            src_start_sec=f_start / FRAME_HZ,
            src_end_sec=f_end / FRAME_HZ,
            coarse_offset=coarse_off,
            coarse_conf=coarse_conf,
            sample_rate=sample_rate,
        )
        if res is not None:
            refined_with_z.append(res)

    refined_with_z = _merge_consistent_segments(refined_with_z)

    # Filter out isolated short low-confidence fragments (e.g. stray 5s CM jingles)
    # AFTER merging so legitimate pre-silence dialogue fragments are absorbed first.
    min_short_conf = max(0.45, min_confidence + 0.20)
    refined: list[AlignmentSegment] = []
    for seg, max_z in refined_with_z:
        if seg.duration < 12.0 and not (
            seg.confidence >= min_short_conf and max_z >= 10.0 and seg.jitter_ms <= 15.0
        ):
            logger.debug(
                "Dropping isolated short segment src=[%.1f..%.1f] dur=%.1fs conf=%.3f z=%.1f jitter=%.1fms",
                seg.src_start,
                seg.src_end,
                seg.duration,
                seg.confidence,
                max_z,
                seg.jitter_ms,
            )
            continue
        refined.append(seg)

    matched_sec = sum(s.duration for s in refined)
    mean_conf = (
        sum(s.confidence * s.duration for s in refined) / matched_sec if matched_sec > 0 else 0.0
    )

    return SyncResult(
        segments=refined,
        source_duration=src_dur,
        target_duration=tgt_dur,
        matched_source_seconds=matched_sec,
        mean_confidence=mean_conf,
    )


def synchronize_ts_audio(
    source_path: Path,
    target_path: Path,
    *,
    min_confidence: float = 0.25,
    source_meta: TSMetadata | None = None,
    target_meta: TSMetadata | None = None,
) -> SyncResult:
    """Extract primary audio from two TS files and compute piecewise audio synchronization."""
    logger.info("Extracting audio from source: %s", source_path.name)
    src_audio = extract_mono_audio(
        source_path,
        sample_rate=SAMPLE_RATE,
        audio_pid=source_meta.audio_pid if source_meta else None,
        program_number=source_meta.program_number if source_meta else None,
    )
    logger.info("Extracting audio from target: %s", target_path.name)
    tgt_audio = extract_mono_audio(
        target_path,
        sample_rate=SAMPLE_RATE,
        audio_pid=target_meta.audio_pid if target_meta else None,
        program_number=target_meta.program_number if target_meta else None,
    )
    return align_audio_arrays(
        src_audio,
        tgt_audio,
        sample_rate=SAMPLE_RATE,
        min_confidence=min_confidence,
    )
