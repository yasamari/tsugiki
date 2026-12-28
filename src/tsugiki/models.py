"""Data models for tsugiki."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Literal


@dataclass(slots=True)
class CaptionPES:
    """Single ARIB caption PES packet extracted from a source TS."""

    pts_unwrapped: int  # 90kHz monotonic unwrapped ticks
    pcr_unwrapped: int | None  # 90kHz unwrapped arrival PCR (or None if unseen)
    raw_pes: bytes  # Complete PES packet bytes (starting with 0x000001BD)
    data_group_id: int  # 6-bit ARIB data_group_id (0x00/0x20 = management, others = statement)
    is_management: bool
    is_clear_only: bool
    text: str  # Decoded ARIB text preview (empty for management or clear-only packets)

    @property
    def lead_ticks(self) -> int:
        if self.pcr_unwrapped is None:
            return 45000  # 0.5s fallback
        lead = self.pts_unwrapped - self.pcr_unwrapped
        # Clamp to sensible ARIB broadcast range [0.15s, 1.2s]
        return max(13500, min(lead, 108000))


@dataclass(slots=True)
class TSMetadata:
    """Broadcast metadata and stream layout extracted from an ARIB MPEG-TS file."""

    path: Path
    file_size: int
    packet_size: int  # 188 or 192
    program_number: int | None = None
    pmt_pid: int | None = None
    pcr_pid: int | None = None
    video_pid: int | None = None
    audio_pid: int | None = None
    caption_pids: list[int] = field(default_factory=list)
    caption_es_descriptors: bytes = b""
    used_pids: set[int] = field(default_factory=set)

    # Broadcast PSI/SI info
    original_network_id: int | None = None
    transport_stream_id: int | None = None
    service_name: str | None = None
    service_provider: str | None = None
    event_id: int | None = None
    event_name: str | None = None
    event_description: str | None = None
    start_time: datetime | None = None  # JST naive datetime
    duration_seconds: float | None = None
    tot_first_time: datetime | None = None

    # Timeline anchors (90kHz ticks)
    first_pcr: int | None = None
    first_audio_pts: int | None = None
    first_video_pts: int | None = None
    stream_duration: float | None = None

    # Stream availability (False when packets are absent or unreadable)
    video_available: bool = True
    audio_available: bool = True
    caption_available: bool = True

    # Caption presence metrics
    caption_management_count: int = 0
    caption_statement_count: int = 0
    caption_main_body_count: int = 0
    caption_samples: list[tuple[float, str]] = field(default_factory=list)
    has_caption: bool = False


@dataclass(slots=True)
class AlignmentSegment:
    """A continuous time segment matched between source and target audio."""

    src_start: float  # Seconds relative to source audio start
    src_end: float  # Seconds relative to source audio start
    offset: float  # target_time ≈ slope * src_time + intercept (or src_time + offset)
    slope: float = 1.0
    intercept: float = 0.0
    confidence: float = 0.0
    jitter_ms: float = 0.0

    def map_time(self, src_time: float) -> float:
        return self.slope * src_time + self.intercept

    @property
    def tgt_start(self) -> float:
        return self.map_time(self.src_start)

    @property
    def tgt_end(self) -> float:
        return self.map_time(self.src_end)

    @property
    def duration(self) -> float:
        return self.src_end - self.src_start


@dataclass(slots=True)
class SyncResult:
    """Result of piecewise audio alignment between source and target TS."""

    segments: list[AlignmentSegment]
    source_duration: float
    target_duration: float
    matched_source_seconds: float
    mean_confidence: float
    source_anchor: Literal["audio", "pcr"] = "audio"

    def map_time(self, src_time: float, clear_grace: float = 0.0) -> tuple[float, AlignmentSegment] | None:
        """Map a source audio-relative timestamp to target audio-relative time.

        If `clear_grace > 0`, timestamps up to `clear_grace` seconds after a segment end
        are mapped using that segment (clamped before the next segment start) so clear-screen
        packets right at a CM cut are preserved.
        """
        for idx, seg in enumerate(self.segments):
            if seg.src_start <= src_time <= seg.src_end:
                return seg.map_time(src_time), seg
            if clear_grace > 0.0 and seg.src_end < src_time <= seg.src_end + clear_grace:
                mapped = seg.map_time(src_time)
                if idx + 1 < len(self.segments):
                    next_tgt = self.segments[idx + 1].tgt_start
                    if mapped >= next_tgt - 0.05:
                        mapped = max(seg.tgt_end, next_tgt - 0.05)
                return mapped, seg
        return None


@dataclass(slots=True)
class SyoboiMatch:
    """Matched Syoboi Calendar program/episode metadata resolved via ServiceId -> ChID."""

    tid: int
    count: int
    title: str
    subtitle: str
    ch_id: int
    service_id: int
    ch_name: str
    pid: int
    start_delta_seconds: float


@dataclass(slots=True)
class InjectionResult:
    """Summary of caption extraction, synchronization, and TS injection."""

    source_path: Path
    target_path: Path
    output_path: Path
    caption_pid: int
    source_caption_pes: int
    injected_management_pes: int
    injected_statement_pes: int
    synthesized_clear_pes: int
    dropped_unmatched_pes: int
    sync_result: SyncResult
    pmt_packets_rewritten: int
    injected_ts_packets: int


OutputMode = Literal["output-dir", "in-place", "suffix"]
