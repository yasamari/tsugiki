"""Low-level MPEG-TS, PES, PMT, PCR/PTS, and CRC primitives.

Uses `tsukumijima/ariblib` packet helpers and `BIT_REVERSE_TABLE` for MPEG-2 CRC32.
"""

from __future__ import annotations

import zlib

from ariblib.packet import BIT_REVERSE_TABLE, has_adaptation

PTS_HZ = 90000
PTS_MOD = 1 << 33
PTS_HALF = 1 << 32

# Default ARIB STD-B24 Profile A caption ES descriptors:
# - stream_identifier_descriptor (tag=0x52, len=1, component_tag=0x30)
# - data_component_descriptor (tag=0xFD, len=3, data_component_id=0x0008, additional=0x3D)
DEFAULT_CAPTION_ES_DESCRIPTORS = bytes([0x52, 0x01, 0x30, 0xFD, 0x03, 0x00, 0x08, 0x3D])


def mpeg2_crc32(data: bytes | bytearray) -> int:
    """Compute MPEG-2 CRC-32 (poly 0x04C11DB7, init 0xFFFFFFFF, no reflect, no xorout)."""
    rev = zlib.crc32(data.translate(BIT_REVERSE_TABLE), 0) ^ 0xFFFFFFFF
    b0 = BIT_REVERSE_TABLE[rev & 0xFF]
    b1 = BIT_REVERSE_TABLE[(rev >> 8) & 0xFF]
    b2 = BIT_REVERSE_TABLE[(rev >> 16) & 0xFF]
    b3 = BIT_REVERSE_TABLE[(rev >> 24) & 0xFF]
    return (b0 << 24) | (b1 << 16) | (b2 << 8) | b3


def crc16_ccitt(data: bytes | bytearray) -> int:
    """Compute CRC-16/CCITT-FALSE (poly 0x1021, init 0x0000) used by ARIB STD-B24 data_group."""
    crc = 0x0000
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return crc


class PTSUnwrapper:
    """Monotonically unwraps 33-bit MPEG-TS 90kHz PCR/PTS counters."""

    def __init__(self, initial_raw: int | None = None) -> None:
        self._last_unwrapped: int | None = initial_raw % PTS_MOD if initial_raw is not None else None

    def unwrap(self, raw_33bit: int) -> int:
        raw = raw_33bit % PTS_MOD
        if self._last_unwrapped is None:
            self._last_unwrapped = raw
            return raw
        last_mod = self._last_unwrapped % PTS_MOD
        diff = raw - last_mod
        if diff < -PTS_HALF:
            diff += PTS_MOD
        elif diff > PTS_HALF:
            diff -= PTS_MOD
        val = self._last_unwrapped + diff
        self._last_unwrapped = val
        return val

    def map_near(self, raw_33bit: int, reference_unwrapped: int) -> int:
        """Unwrap a 33-bit timestamp closest to a known unwrapped reference."""
        raw = raw_33bit % PTS_MOD
        ref_mod = reference_unwrapped % PTS_MOD
        diff = raw - ref_mod
        if diff < -PTS_HALF:
            diff += PTS_MOD
        elif diff > PTS_HALF:
            diff -= PTS_MOD
        return reference_unwrapped + diff


def extract_pcr_base(packet: bytes | bytearray) -> int | None:
    """Extract 33-bit PCR base (90kHz ticks) from a 188-byte TS packet if present."""
    if has_adaptation(packet) and packet[4] >= 7 and (packet[5] & 0x10):
        return (
            (packet[6] << 25)
            | (packet[7] << 17)
            | (packet[8] << 9)
            | (packet[9] << 1)
            | ((packet[10] & 0x80) >> 7)
        )
    return None


def parse_pes_pts(pes: bytes | bytearray) -> int | None:
    """Extract 33-bit PTS from a PES packet header."""
    if len(pes) < 14 or pes[0:3] != b"\x00\x00\x01":
        return None
    pts_dts_flags = (pes[7] >> 6) & 0x03
    if pts_dts_flags not in (0b10, 0b11):
        return None
    if pes[8] < 5:
        return None
    p0, p1, p2, p3, p4 = pes[9], pes[10], pes[11], pes[12], pes[13]
    return (
        ((p0 >> 1) & 0x07) << 30
        | (p1 << 22)
        | ((p2 >> 1) & 0x7F) << 15
        | (p3 << 7)
        | ((p4 >> 1) & 0x7F)
    )


def encode_pts_bytes(pts_ticks: int, prefix_bits: int = 0b0010) -> bytes:
    """Encode a 33-bit PTS into the 5-byte MPEG-2 PES PTS format."""
    pts = int(round(pts_ticks)) % PTS_MOD
    b0 = ((prefix_bits & 0x0F) << 4) | (((pts >> 30) & 0x07) << 1) | 0x01
    b1 = (pts >> 22) & 0xFF
    b2 = (((pts >> 15) & 0x7F) << 1) | 0x01
    b3 = (pts >> 7) & 0xFF
    b4 = ((pts & 0x7F) << 1) | 0x01
    return bytes((b0, b1, b2, b3, b4))


def rewrite_pes_pts(raw_pes: bytes, new_pts_ticks: int) -> bytes:
    """Return a copy of `raw_pes` with its 5-byte PTS updated to `new_pts_ticks`."""
    if len(raw_pes) < 14 or raw_pes[0:3] != b"\x00\x00\x01":
        raise ValueError("Invalid PES packet")
    pts_dts_flags = (raw_pes[7] >> 6) & 0x03
    if pts_dts_flags not in (0b10, 0b11):
        raise ValueError(f"PES packet has no PTS (pts_dts_flags={pts_dts_flags})")
    prefix = 0b0011 if pts_dts_flags == 0b11 else 0b0010
    out = bytearray(raw_pes)
    out[9:14] = encode_pts_bytes(new_pts_ticks, prefix_bits=prefix)
    return bytes(out)


def rewrite_pmt_section(
    pmt_section: bytes,
    caption_pid: int,
    caption_es_descriptors: bytes,
    existing_caption_pids: set[int],
) -> bytes:
    """Add or update the ARIB caption ES entry (stream_type=0x06) in a raw PMT section."""
    if len(pmt_section) < 16 or pmt_section[0] != 0x02:
        return pmt_section

    section_length = ((pmt_section[1] & 0x0F) << 8) | pmt_section[2]
    total_len = 3 + section_length
    if total_len > len(pmt_section) or total_len < 16:
        return pmt_section

    body_no_crc = pmt_section[: total_len - 4]
    program_info_len = ((body_no_crc[10] & 0x0F) << 8) | body_no_crc[11]
    es_start = 12 + program_info_len
    if es_start > len(body_no_crc):
        return pmt_section

    es_desc = caption_es_descriptors or DEFAULT_CAPTION_ES_DESCRIPTORS
    new_caption_entry = (
        bytes(
            [
                0x06,  # stream_type: private PES
                0xE0 | ((caption_pid >> 8) & 0x1F),
                caption_pid & 0xFF,
                0xF0 | ((len(es_desc) >> 8) & 0x0F),
                len(es_desc) & 0xFF,
            ]
        )
        + es_desc
    )

    rebuilt_es = bytearray()
    pos = es_start
    inserted = False
    while pos + 5 <= len(body_no_crc):
        st = body_no_crc[pos]
        es_pid = ((body_no_crc[pos + 1] & 0x1F) << 8) | body_no_crc[pos + 2]
        es_info_len = ((body_no_crc[pos + 3] & 0x0F) << 8) | body_no_crc[pos + 4]
        entry_end = pos + 5 + es_info_len
        if entry_end > len(body_no_crc):
            break
        if es_pid == caption_pid or (st == 0x06 and es_pid in existing_caption_pids):
            if not inserted:
                rebuilt_es.extend(new_caption_entry)
                inserted = True
        else:
            rebuilt_es.extend(body_no_crc[pos:entry_end])
        pos = entry_end

    if not inserted:
        rebuilt_es.extend(new_caption_entry)

    new_body = bytearray(body_no_crc[:es_start])
    new_body.extend(rebuilt_es)
    new_section_length = len(new_body) - 3 + 4  # +4 for CRC32
    new_body[1] = (new_body[1] & 0xF0) | ((new_section_length >> 8) & 0x0F)
    new_body[2] = new_section_length & 0xFF

    crc = mpeg2_crc32(new_body)
    new_body.extend(crc.to_bytes(4, "big"))
    return bytes(new_body)


def packetize_psi_section(section: bytes, pid_val: int, cc: int) -> tuple[list[bytes], int]:
    """Packetize a PSI section (e.g., PMT) into one or more 188-byte TS packets."""
    packets: list[bytes] = []
    payload_data = b"\x00" + section  # pointer_field = 0x00
    offset = 0
    first = True
    while offset < len(payload_data):
        chunk = payload_data[offset : offset + 184]
        offset += len(chunk)
        if len(chunk) < 184:
            chunk = chunk + (b"\xff" * (184 - len(chunk)))
        b1 = (0x40 if first else 0x00) | ((pid_val >> 8) & 0x1F)
        b2 = pid_val & 0xFF
        b3 = 0x10 | (cc & 0x0F)  # payload only
        packets.append(bytes((0x47, b1, b2, b3)) + chunk)
        cc = (cc + 1) & 0x0F
        first = False
    return packets, cc


def packetize_pes(raw_pes: bytes, pid_val: int, cc: int) -> tuple[list[bytes], int]:
    """Packetize a PES packet into one or more 188-byte TS packets."""
    packets: list[bytes] = []
    offset = 0
    total = len(raw_pes)
    first = True
    while offset < total:
        remaining = total - offset
        b1 = (0x40 if first else 0x00) | ((pid_val >> 8) & 0x1F)
        b2 = pid_val & 0xFF
        if remaining >= 184:
            chunk = raw_pes[offset : offset + 184]
            offset += 184
            b3 = 0x10 | (cc & 0x0F)  # payload only
            packets.append(bytes((0x47, b1, b2, b3)) + chunk)
        else:
            stuffing_total = 184 - remaining
            b3 = 0x30 | (cc & 0x0F)  # adaptation + payload
            if stuffing_total == 1:
                adapt = b"\x00"  # adaptation_field_length = 0 (1 byte total)
            else:
                adapt = bytes((stuffing_total - 1, 0x00)) + (b"\xff" * (stuffing_total - 2))
            chunk = raw_pes[offset:total]
            offset = total
            packets.append(bytes((0x47, b1, b2, b3)) + adapt + chunk)
        cc = (cc + 1) & 0x0F
        first = False
    return packets, cc
