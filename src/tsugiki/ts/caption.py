"""ARIB STD-B24 (Profile A) caption PES data-group parsing, preview decoding, and synthesis."""

from __future__ import annotations

from ariblib.aribstr import AribString

from tsugiki.ts.packets import crc16_ccitt, encode_pts_bytes, rewrite_pes_pts

# ARIB STD-B24 Profile A minimal management data group (language 1 = jpn, TMD=00)
DEFAULT_MANAGEMENT_DATA_GROUP = bytes(
    [
        0x80,  # data_identifier (synchronized PES)
        0xFF,  # private_stream_id
        0xF0,  # reserved(4) + PES_data_packet_header_length(4)=0
        0x00,  # data_group_id=0x00 (management), version=0
        0x00,  # data_group_link_number
        0x00,  # last_data_group_link_number
        0x00,
        0x0A,  # data_group_size = 10
        0x3F,  # TMD=00 (free) + reserved
        0x01,  # num_languages = 1
        0x1A,  # language_tag=0, reserved=0, DMF=0b1010
        0x6A,
        0x70,
        0x6E,  # "jpn"
        0x80,  # format=8 (960x540), TCS=0, rollup=0
        0x00,
        0x00,
        0x00,  # data_unit_loop_length = 0
        0xB0,
        0x78,  # CRC16-CCITT of data_group
    ]
)


def build_clear_caption_pes(pts_ticks: int, template_pes: bytes | None = None) -> bytes:
    """Build a valid ARIB STD-B24 Profile A clear-screen (CS = 0x0C) caption PES packet."""
    data_unit = bytes([0x1F, 0x20, 0x00, 0x00, 0x01, 0x0C])
    stmt_body = bytes([0x3F, 0x00, 0x00, len(data_unit)]) + data_unit
    dg_header = bytes([0x04, 0x00, 0x00]) + len(stmt_body).to_bytes(2, "big")
    dg_without_crc = dg_header + stmt_body
    dg_crc = crc16_ccitt(dg_without_crc).to_bytes(2, "big")
    pes_data_packet = bytes([0x80, 0xFF, 0xF0]) + dg_without_crc + dg_crc

    if template_pes is not None and len(template_pes) >= 14 and template_pes[0:3] == b"\x00\x00\x01":
        hdr_len = template_pes[8]
        if len(template_pes) >= 9 + hdr_len and hdr_len >= 5:
            header_ext = bytearray(template_pes[6 : 9 + hdr_len])
            header_ext[1] = (header_ext[1] & 0x3F) | 0x80
            header_ext[3:8] = encode_pts_bytes(pts_ticks, prefix_bits=0b0010)
            pes_len = len(header_ext) + len(pes_data_packet)
            return b"\x00\x00\x01\xbd" + pes_len.to_bytes(2, "big") + bytes(header_ext) + pes_data_packet

    pts_bytes = encode_pts_bytes(pts_ticks, prefix_bits=0b0010)
    opt_hdr = bytes([0x80, 0x80, 0x05]) + pts_bytes
    pes_len = len(opt_hdr) + len(pes_data_packet)
    return b"\x00\x00\x01\xbd" + pes_len.to_bytes(2, "big") + opt_hdr + pes_data_packet


def build_management_caption_pes(pts_ticks: int, template_mgmt_pes: bytes | None = None) -> bytes:
    """Build an ARIB caption management PES packet with updated PTS."""
    if template_mgmt_pes is not None:
        return rewrite_pes_pts(template_mgmt_pes, pts_ticks)
    pts_bytes = encode_pts_bytes(pts_ticks, prefix_bits=0b0010)
    opt_hdr = bytes([0x80, 0x80, 0x05]) + pts_bytes
    pes_len = len(opt_hdr) + len(DEFAULT_MANAGEMENT_DATA_GROUP)
    return b"\x00\x00\x01\xbd" + pes_len.to_bytes(2, "big") + opt_hdr + DEFAULT_MANAGEMENT_DATA_GROUP


def parse_arib_caption_pes_body(raw_pes: bytes) -> tuple[int, bool, bool, str] | None:
    """Parse ARIB STD-B24 Profile A synchronized PES data_group.

    Returns `(data_group_id, is_management, is_clear_only, preview_text)`,
    or `None` if not a valid ARIB synchronized caption PES.
    """
    if len(raw_pes) < 15 or raw_pes[0:3] != b"\x00\x00\x01" or raw_pes[3] != 0xBD:
        return None
    off = 9 + raw_pes[8]
    if off + 8 > len(raw_pes) or raw_pes[off] != 0x80 or raw_pes[off + 1] != 0xFF:
        return None
    dg_off = off + 3 + (raw_pes[off + 2] & 0x0F)
    if dg_off + 5 > len(raw_pes):
        return None

    data_group_id = (raw_pes[dg_off] >> 2) & 0x3F
    dg_size = int.from_bytes(raw_pes[dg_off + 3 : dg_off + 5], "big")
    body_start = dg_off + 5
    body_end = min(body_start + dg_size, len(raw_pes))

    if data_group_id in (0x00, 0x20):
        return data_group_id, True, False, ""

    pos = body_start
    if pos >= body_end:
        return data_group_id, False, True, ""
    tmd = (raw_pes[pos] >> 6) & 0x03
    pos += 6 if tmd in (0b01, 0b10) else 1  # optional 40-bit STM
    if pos + 3 > body_end:
        return data_group_id, False, True, ""
    du_loop_len = int.from_bytes(raw_pes[pos : pos + 3], "big")
    pos += 3
    loop_end = min(pos + du_loop_len, body_end)

    texts: list[str] = []
    has_non_clear_data = False
    while pos + 5 <= loop_end and raw_pes[pos] == 0x1F:
        param = raw_pes[pos + 1]
        size = int.from_bytes(raw_pes[pos + 2 : pos + 5], "big")
        pos += 5
        unit_data = raw_pes[pos : min(pos + size, loop_end)]
        pos += size
        if param == 0x20:  # Statement body
            if _is_clear_only_statement(unit_data):
                continue
            has_non_clear_data = True
            decoded = _decode_arib_preview(unit_data)
            if decoded:
                texts.append(decoded)
        elif param in (0x30, 0x31, 0x35):  # DRCS / bitmap
            has_non_clear_data = True

    combined = " ".join(t for t in texts if t).strip()
    return data_group_id, False, (not has_non_clear_data and not combined), combined


def _is_clear_only_statement(unit_data: bytes) -> bool:
    """Return True if an ARIB statement body only contains control/clear codes (e.g. CS 0x0C)."""
    i, n = 0, len(unit_data)
    while i < n:
        b = unit_data[i]
        if b in (0x0C, 0x0D, 0x0A, 0x20, 0x00) or 0x80 <= b <= 0x8F:
            i += 1
        elif b == 0x9B:  # CSI sequence: 0x9B ... final byte (0x40..0x7E)
            i += 1
            while i < n and not (0x40 <= unit_data[i] <= 0x7E):
                i += 1
            i += 1
        elif b == 0x9D:  # TIME control (2 parameter bytes)
            i += 3
        elif b in (0x90, 0x91, 0x92, 0x93, 0x94, 0x95, 0x97, 0x98):
            i += 2
        else:
            return False
    return True


def _decode_arib_preview(unit_data: bytes) -> str:
    """Decode ARIB Profile A statement bytes into a readable preview string (stripping CSI/TIME)."""
    out = bytearray()
    i, n = 0, len(unit_data)
    while i < n:
        b = unit_data[i]
        if b == 0x9B:
            i += 1
            while i < n and not (0x40 <= unit_data[i] <= 0x7E):
                i += 1
            i += 1
        elif b == 0x9D:
            i += 3
        elif b == 0x0C:
            i += 1
        else:
            out.append(b)
            i += 1
    if not out:
        return ""
    try:
        return " ".join(str(AribString(bytes(out))).split())
    except Exception:
        return ""
