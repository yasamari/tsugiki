"""ARIB MPEG-TS inspection, caption extraction, and synchronized caption injection."""

from tsugiki.ts.caption import (
    DEFAULT_MANAGEMENT_DATA_GROUP,
    build_clear_caption_pes,
    build_management_caption_pes,
    parse_arib_caption_pes_body,
)
from tsugiki.ts.inject import choose_target_caption_pid, inject_captions
from tsugiki.ts.inspect import extract_captions, inspect_ts, probe_ffprobe_timings
from tsugiki.ts.packets import (
    DEFAULT_CAPTION_ES_DESCRIPTORS,
    PTS_HALF,
    PTS_HZ,
    PTS_MOD,
    PTSUnwrapper,
    crc16_ccitt,
    encode_pts_bytes,
    extract_pcr_base,
    mpeg2_crc32,
    packetize_pes,
    packetize_psi_section,
    parse_pes_pts,
    rewrite_pes_pts,
    rewrite_pmt_section,
)

__all__ = [
    "DEFAULT_CAPTION_ES_DESCRIPTORS",
    "DEFAULT_MANAGEMENT_DATA_GROUP",
    "PTS_HALF",
    "PTS_HZ",
    "PTS_MOD",
    "PTSUnwrapper",
    "build_clear_caption_pes",
    "build_management_caption_pes",
    "choose_target_caption_pid",
    "crc16_ccitt",
    "encode_pts_bytes",
    "extract_captions",
    "extract_pcr_base",
    "inject_captions",
    "inspect_ts",
    "mpeg2_crc32",
    "packetize_pes",
    "packetize_psi_section",
    "parse_arib_caption_pes_body",
    "parse_pes_pts",
    "probe_ffprobe_timings",
    "rewrite_pes_pts",
    "rewrite_pmt_section",
]
