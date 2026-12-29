"""Unit tests for tsugiki (runs offline without external testdata)."""

from __future__ import annotations

import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
from ariblib.packet import BIT_REVERSE_TABLE, continuity_counter
from ariblib.packet import pid as get_pid

from tsugiki.audio_sync import SAMPLE_RATE, align_audio_arrays
from tsugiki.chapters import ProgramPart, extract_program_parts, find_chapter_file, parse_chapter_file
from tsugiki.config import TsugikiConfig, load_config
from tsugiki.models import CaptionPES, SyoboiMatch, TSMetadata
from tsugiki.scanner import TsugikiScanner, build_output_path
from tsugiki.state import StateStore
from tsugiki.syoboi import SyoboiClient, _plan_fetch_windows, load_station_table
from tsugiki.ts.caption import build_clear_caption_pes, build_management_caption_pes
from tsugiki.ts.inject import verify_injected_ts
from tsugiki.ts.packets import (
    DEFAULT_CAPTION_ES_DESCRIPTORS,
    PTS_HZ,
    PTS_MOD,
    PTSUnwrapper,
    crc16_ccitt,
    mpeg2_crc32,
    packetize_pes,
    packetize_psi_section,
    parse_pes_pts,
    rewrite_pes_pts,
    rewrite_pmt_section,
)
from tsugiki.vad_sync import ALIGN_FPS, align_captions_to_vad_parts, build_caption_activity


def test_mpeg2_crc32_matches_ariblib() -> None:
    body = bytes.fromhex("02b0170097c10000e111f00024e140f0000fe141f000")
    crc = mpeg2_crc32(body)
    unit = body + crc.to_bytes(4, "big")
    assert zlib.crc32(unit.translate(BIT_REVERSE_TABLE)) == 0xFFFFFFFF


def test_pts_encode_decode_and_wrap() -> None:
    for pts in (0, 1, 90000, 7888890161, PTS_MOD - 1):
        pes = build_management_caption_pes(pts)
        assert parse_pes_pts(pes) == pts
        shifted = (pts + 123456) % PTS_MOD
        rewritten = rewrite_pes_pts(pes, shifted)
        assert parse_pes_pts(rewritten) == shifted
        # Payload bytes after header must remain identical
        assert rewritten[14:] == pes[14:]


def test_pts_unwrapper_handles_33bit_wraparound() -> None:
    u = PTSUnwrapper()
    t0 = u.unwrap(PTS_MOD - 90000)  # 1s before wrap
    t1 = u.unwrap(90000)  # 1s after wrap
    assert t1 - t0 == 180000


def test_build_clear_caption_pes_valid_crc16() -> None:
    pes = build_clear_caption_pes(900000)
    assert pes[:4] == b"\x00\x00\x01\xbd"
    assert parse_pes_pts(pes) == 900000
    # Verify CRC16 over data_group (after 9+5=14 header + 3 PES_data_packet bytes = offset 17)
    dg = pes[17:]
    assert crc16_ccitt(dg[:-2]) == int.from_bytes(dg[-2:], "big")


def test_rewrite_pmt_section_adds_and_deduplicates_caption_es() -> None:
    # Minimal PMT: prog=151, PCR=0x111, video=0x140 (0x24), audio=0x141 (0x0F)
    body = bytearray(
        bytes.fromhex(
            "02b0000097c10000e111f000"
            "24e140f000"
            "0fe141f000"
        )
    )
    sec_len = len(body) - 3 + 4
    body[1] = (body[1] & 0xF0) | ((sec_len >> 8) & 0x0F)
    body[2] = sec_len & 0xFF
    orig_pmt = bytes(body) + mpeg2_crc32(body).to_bytes(4, "big")

    rewritten = rewrite_pmt_section(
        orig_pmt,
        caption_pid=0x0145,
        caption_es_descriptors=DEFAULT_CAPTION_ES_DESCRIPTORS,
        existing_caption_pids=set(),
    )
    # Valid CRC32 per ariblib
    assert zlib.crc32(rewritten.translate(BIT_REVERSE_TABLE)) == 0xFFFFFFFF
    assert DEFAULT_CAPTION_ES_DESCRIPTORS in rewritten

    # Rewriting again with existing_caption_pids={0x0145} must not duplicate
    rewritten2 = rewrite_pmt_section(
        rewritten,
        caption_pid=0x0145,
        caption_es_descriptors=DEFAULT_CAPTION_ES_DESCRIPTORS,
        existing_caption_pids={0x0145},
    )
    assert rewritten2 == rewritten


def test_packetize_pes_and_psi() -> None:
    pes = build_clear_caption_pes(123456)
    pkts, next_cc = packetize_pes(pes, 0x0145, 14)
    assert len(pkts) == 1
    assert len(pkts[0]) == 188
    assert pkts[0][0] == 0x47
    assert get_pid(pkts[0]) == 0x0145
    assert continuity_counter(pkts[0]) == 14
    assert next_cc == 15

    # Multi-packet PES (> 184 bytes)
    big_pes = pes + (b"\xaa" * 300)
    pkts2, next_cc2 = packetize_pes(big_pes, 0x0145, 15)
    assert len(pkts2) == 2
    assert [continuity_counter(p) for p in pkts2] == [15, 0]
    assert next_cc2 == 1

    psi_pkts, psi_cc = packetize_psi_section(b"\x02\xb0\x0d" + b"\x00" * 13, 0x0101, 3)
    assert len(psi_pkts) == 1
    assert len(psi_pkts[0]) == 188
    assert psi_cc == 4


def test_piecewise_audio_sync_with_inserted_cm() -> None:
    """Synthetic two-part anime test: target inserts a 25s CM break between Part A and Part B."""
    rng = np.random.default_rng(42)
    sr = SAMPLE_RATE

    def make_textured_signal(seconds: float) -> np.ndarray:
        n = int(seconds * sr)
        t = np.arange(n, dtype=np.float32) / sr
        # Filtered noise + time-varying harmonic melody (mimics anime dialogue + BGM)
        noise = rng.normal(0.0, 0.25, size=n).astype(np.float32)
        env = 0.5 + 0.5 * np.sin(2.0 * np.pi * (0.37 * t + 0.13 * np.sin(0.2 * t)))
        melody = 0.3 * np.sin(2.0 * np.pi * (440.0 + 180.0 * np.sin(0.9 * t)) * t)
        return (noise * env + melody).astype(np.float32)

    part_a = make_textured_signal(40.0)
    part_b = make_textured_signal(45.0)
    cm_break = make_textured_signal(25.0)

    # Source: 5s lead-in + Part A + Part B + 5s tail
    src = np.concatenate([make_textured_signal(5.0), part_a, part_b, make_textured_signal(5.0)])
    # Target: 8.125s lead-in + Part A + 25s CM + Part B + 5s tail (different loudness *0.6)
    tgt = np.concatenate(
        [make_textured_signal(8.125), part_a * 0.6, cm_break, part_b * 0.6, make_textured_signal(5.0)]
    )

    res = align_audio_arrays(src, tgt, sample_rate=sr, min_confidence=0.25)
    assert len(res.segments) == 2
    # Part A offset should be +3.125s (8.125 - 5.0) within 2ms
    assert abs(res.segments[0].offset - 3.125) < 0.002
    # Part B offset should be +28.125s (3.125 + 25.0) within 2ms
    assert abs(res.segments[1].offset - 28.125) < 0.002


def test_station_table_and_offline_service_id_matching() -> None:
    stations = load_station_table(extra_service_ch_ids={99999: 123})
    # Verify bundled channels.json entries
    assert stations[151].ch_id == 18  # BS朝日
    assert stations[211].ch_id == 128  # BS11イレブン
    assert stations[333].ch_id == 20  # AT-X
    assert stations[23608].ch_id == 19  # TOKYO MX
    assert stations[99999].ch_id == 123  # user override

    import xml.etree.ElementTree as ET

    prog_xml = ET.fromstring(
        """
        <ProgLookupResponse>
          <Result><Code>200</Code></Result>
          <ProgItems>
            <ProgItem>
              <PID>100001</PID>
              <TID>1234</TID>
              <ChID>18</ChID>
              <StTime>2026-01-10 23:00:00</StTime>
              <EdTime>2026-01-10 23:30:00</EdTime>
              <Count>1</Count>
              <SubTitle></SubTitle>
              <STSubTitle>第1話 サブタイトル</STSubTitle>
              <Deleted>0</Deleted>
            </ProgItem>
          </ProgItems>
        </ProgLookupResponse>
        """
    )
    title_xml = ET.fromstring(
        """
        <TitleLookupResponse>
          <Result><Code>200</Code></Result>
          <TitleItems>
            <TitleItem>
              <TID>1234</TID>
              <Title>サンプルアニメ</Title>
              <ShortTitle></ShortTitle>
            </TitleItem>
          </TitleItems>
        </TitleLookupResponse>
        """
    )

    with SyoboiClient(request_interval_seconds=0.0) as client:
        client._request_xml = lambda params: prog_xml if params["Command"] == "ProgLookup" else title_xml  # type: ignore[method-assign]

        # Notice: no event_name/title parsing needed at all — resolved purely by ServiceId + start_time!
        meta = TSMetadata(
            path=Path("recording.ts"),
            file_size=1000,
            packet_size=188,
            program_number=151,
            start_time=datetime(2026, 1, 10, 23, 0, 0),
        )
        res = client.resolve_recording(meta)
        assert res.error is None
        m = res.match
        assert m is not None
        assert m.tid == 1234
        assert m.count == 1
        assert m.ch_id == 18
        assert m.service_id == 151
        assert m.ch_name == "BS朝日"
        assert m.title == "サンプルアニメ"
        assert m.start_delta_seconds == 0.0

        # Unknown ServiceId returns None cleanly
        unknown_meta = TSMetadata(
            path=Path("unknown.ts"),
            file_size=1000,
            packet_size=188,
            program_number=55555,
            start_time=datetime(2026, 1, 10, 23, 0, 0),
        )
        unknown_res = client.resolve_recording(unknown_meta)
        assert unknown_res.match is None
        assert unknown_res.error is None


def test_syoboi_batch_prefetch_and_cache_reuse() -> None:
    """Multiple channels and dates collapse into one ProgLookup + one TitleLookup and hit cache thereafter."""
    import xml.etree.ElementTree as ET

    calls: list[dict[str, str]] = []

    def fake_request(params: dict[str, str]) -> ET.Element:
        calls.append(dict(params))
        if params["Command"] == "ProgLookup":
            return ET.fromstring(
                """
                <ProgLookupResponse>
                  <Result><Code>200</Code></Result>
                  <ProgItems>
                    <ProgItem>
                      <PID>1</PID><TID>1001</TID><ChID>18</ChID>
                      <StTime>2026-04-01 23:00:00</StTime><EdTime>2026-04-01 23:30:00</EdTime>
                      <Count>1</Count><SubTitle></SubTitle><STSubTitle>ep1</STSubTitle><Deleted>0</Deleted>
                    </ProgItem>
                    <ProgItem>
                      <PID>2</PID><TID>1001</TID><ChID>20</ChID>
                      <StTime>2026-04-03 21:00:00</StTime><EdTime>2026-04-03 21:30:00</EdTime>
                      <Count>1</Count><SubTitle></SubTitle><STSubTitle>ep1</STSubTitle><Deleted>0</Deleted>
                    </ProgItem>
                    <ProgItem>
                      <PID>3</PID><TID>1002</TID><ChID>128</ChID>
                      <StTime>2026-04-08 24:00:00</StTime><EdTime>2026-04-08 24:30:00</EdTime>
                      <Count>2</Count><SubTitle></SubTitle><STSubTitle>ep2</STSubTitle><Deleted>0</Deleted>
                    </ProgItem>
                    <ProgItem>
                      <PID>4</PID><TID>1002</TID><ChID>128</ChID>
                      <StTime>2026-04-09 00:00:00</StTime><EdTime>2026-04-09 00:30:00</EdTime>
                      <Count>2</Count><SubTitle></SubTitle><STSubTitle>ep2</STSubTitle><Deleted>0</Deleted>
                    </ProgItem>
                  </ProgItems>
                </ProgLookupResponse>
                """
            )
        assert params["Command"] == "TitleLookup"
        return ET.fromstring(
            """
            <TitleLookupResponse>
              <Result><Code>200</Code></Result>
              <TitleItems>
                <TitleItem><TID>1001</TID><Title>作品A</Title><ShortTitle></ShortTitle></TitleItem>
                <TitleItem><TID>1002</TID><Title>作品B</Title><ShortTitle></ShortTitle></TitleItem>
              </TitleItems>
            </TitleLookupResponse>
            """
        )

    metas = [
        TSMetadata(path=Path("a_bsa.ts"), file_size=1000, packet_size=188, program_number=151, start_time=datetime(2026, 4, 1, 23, 0, 0)),
        TSMetadata(path=Path("a_atx.ts"), file_size=1000, packet_size=188, program_number=333, start_time=datetime(2026, 4, 3, 21, 0, 0)),
        TSMetadata(path=Path("b_bs11.ts"), file_size=1000, packet_size=188, program_number=211, start_time=datetime(2026, 4, 9, 0, 0, 0)),
    ]

    with SyoboiClient(request_interval_seconds=0.0) as client:
        client._request_xml = fake_request  # type: ignore[method-assign]
        resolutions = client.resolve_recordings(metas)

        assert len(resolutions) == 3
        assert [r.match.tid for r in resolutions if r.match] == [1001, 1001, 1002]
        assert [r.match.title for r in resolutions if r.match] == ["作品A", "作品A", "作品B"]

        # Exactly 1 ProgLookup (all 3 ChIDs) + 1 TitleLookup (both TIDs)
        assert len(calls) == 2
        assert calls[0]["Command"] == "ProgLookup"
        assert calls[0]["ChID"] == "18,20,128"
        assert calls[1]["Command"] == "TitleLookup"
        assert calls[1]["TID"] == "1001,1002"

        # Subsequent single lookup inside the already-fetched range must make 0 API calls
        again = client.resolve_recording(metas[1])
        assert again.match is not None and again.match.tid == 1001
        assert len(calls) == 2


def test_syoboi_window_clustering_split_and_partial_error(monkeypatch) -> None:
    """Distant dates split into separate windows; 5000-item cap splits window; one window error isolates cleanly."""
    import xml.etree.ElementTree as ET

    import tsugiki.syoboi as syoboi_mod

    # 1. Clustering: two distant groups -> two windows
    windows = _plan_fetch_windows(
        [
            (18, datetime(2026, 1, 5, 22, 0, 0)),
            (20, datetime(2026, 1, 10, 22, 0, 0)),
            (128, datetime(2026, 4, 1, 22, 0, 0)),
        ]
    )
    assert len(windows) == 2
    assert windows[0][0] == [18, 20]
    assert windows[1][0] == [128]

    # 2. Split on threshold + partial window error isolation
    monkeypatch.setattr(syoboi_mod, "PROGLOOKUP_SPLIT_THRESHOLD", 2)
    prog_ranges: list[str] = []

    def fake_request(params: dict[str, str]) -> ET.Element:
        if params["Command"] == "TitleLookup":
            return ET.fromstring(
                "<TitleLookupResponse><Result><Code>200</Code></Result>"
                "<TitleItems><TitleItem><TID>55</TID><Title>分割テスト</Title><ShortTitle/></TitleItem></TitleItems>"
                "</TitleLookupResponse>"
            )
        rng = params["Range"]
        prog_ranges.append(rng)
        if "202604" in rng:
            raise RuntimeError("simulated outage")
        # First (wide) call returns 2 items -> triggers split; sub-windows return 1 item each
        if rng == "20260104_230000-20260111_010000":
            return ET.fromstring(
                "<ProgLookupResponse><Result><Code>200</Code></Result><ProgItems>"
                "<ProgItem><PID>10</PID><TID>55</TID><ChID>18</ChID><StTime>2026-01-05 22:00:00</StTime><EdTime>2026-01-05 22:30:00</EdTime><Count>1</Count><Deleted>0</Deleted></ProgItem>"
                "<ProgItem><PID>11</PID><TID>55</TID><ChID>18</ChID><StTime>2026-01-10 22:00:00</StTime><EdTime>2026-01-10 22:30:00</EdTime><Count>2</Count><Deleted>0</Deleted></ProgItem>"
                "</ProgItems></ProgLookupResponse>"
            )
        return ET.fromstring(
            "<ProgLookupResponse><Result><Code>200</Code></Result><ProgItems>"
            "<ProgItem><PID>10</PID><TID>55</TID><ChID>18</ChID><StTime>2026-01-05 22:00:00</StTime><EdTime>2026-01-05 22:30:00</EdTime><Count>1</Count><Deleted>0</Deleted></ProgItem>"
            "</ProgItems></ProgLookupResponse>"
        )

    metas = [
        TSMetadata(path=Path("jan1.ts"), file_size=1000, packet_size=188, program_number=151, start_time=datetime(2026, 1, 5, 22, 0, 0)),
        TSMetadata(path=Path("jan2.ts"), file_size=1000, packet_size=188, program_number=151, start_time=datetime(2026, 1, 10, 22, 0, 0)),
        TSMetadata(path=Path("apr1.ts"), file_size=1000, packet_size=188, program_number=211, start_time=datetime(2026, 4, 1, 22, 0, 0)),
    ]

    with SyoboiClient(request_interval_seconds=0.0) as client:
        client._request_xml = fake_request  # type: ignore[method-assign]
        res = client.resolve_recordings(metas)

        # Wide January window split into 2 sub-windows + 1 failed April window
        assert len(prog_ranges) == 4
        assert res[0].match is not None and res[0].match.tid == 55 and res[0].match.title == "分割テスト"
        assert res[1].error is None  # no error on Jan window
        assert res[2].match is None and res[2].error == "simulated outage"


def test_config_and_output_path(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.toml"
    cfg_file.write_text(
        'watch_dirs = ["/rec"]\noutput_mode = "output-dir"\noutput_dir = "/out"\nadd_caption_mark = true\n',
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg.watch_dirs == [Path("/rec")]
    assert cfg.output_dir == Path("/out")
    out = build_output_path(Path("/rec/anime #08.hevc.ts"), cfg)
    assert out == Path("/out/anime #08 [字].hevc.ts")

    cfg.output_mode = "in-place"
    assert build_output_path(Path("/rec/anime #08.hevc.ts"), cfg) == Path("/rec/anime #08.hevc.ts")


def test_state_store_pairing(tmp_path: Path) -> None:
    db = tmp_path / "state.db"
    src_f = tmp_path / "src.ts"
    tgt_f = tmp_path / "tgt.ts"
    out_f = tmp_path / "out.ts"
    src_f.write_bytes(b"\x47" * 188)
    tgt_f.write_bytes(b"\x47" * 188)
    out_f.write_bytes(b"\x47" * 188)

    with StateStore(db) as store:
        m = SyoboiMatch(
            tid=1234,
            count=1,
            title="サンプルアニメ",
            subtitle="",
            ch_id=20,
            service_id=333,
            ch_name="AT-X",
            pid=1,
            start_delta_seconds=0.0,
        )
        store.upsert_indexed(
            TSMetadata(
                path=src_f,
                file_size=188,
                packet_size=188,
                program_number=333,
                has_caption=True,
                caption_main_body_count=300,
            ),
            m,
            mtime=1.0,
        )
        store.upsert_indexed(
            TSMetadata(
                path=tgt_f,
                file_size=188,
                packet_size=188,
                program_number=151,
                has_caption=False,
                caption_main_body_count=0,
            ),
            m,
            mtime=1.0,
        )
        assert store.list_pending_episodes() == [(1234, 1)]
        store.mark_injected(tgt_f, out_f, src_f)
        assert store.list_pending_episodes() == []


def test_scanner_settle_skips_growing_and_accepts_finished(tmp_path: Path) -> None:
    watch_dir = tmp_path / "rec"
    watch_dir.mkdir()
    stable = watch_dir / "finished.ts"
    growing = watch_dir / "recording.ts"
    stable.write_bytes(b"\x47" * (188 * 200))
    growing.write_bytes(b"\x47" * (188 * 200))

    cfg = TsugikiConfig(
        watch_dirs=[watch_dir],
        output_dir=tmp_path / "out",
        state_db=tmp_path / "state.db",
        settle_seconds=5,
    )

    def simulate_recording_growth(_secs: float) -> None:
        # Simulate recorder appending more TS packets while settle check sleeps
        with open(growing, "ab") as f:
            f.write(b"\x47" * (188 * 10))

    with TsugikiScanner(cfg) as scanner:
        settled = scanner.filter_settled_candidates(
            [stable, growing],
            sleep_fn=simulate_recording_growth,
        )
        assert settled == [stable]


def test_verify_injected_ts_catches_truncation(tmp_path: Path) -> None:
    tmp_ts = tmp_path / "truncated.ts"
    tmp_ts.write_bytes(b"\x47" * 188)
    target_meta = TSMetadata(path=tmp_path / "orig.ts", file_size=188 * 1000, packet_size=188)

    import pytest

    with pytest.raises(RuntimeError, match="size check failed"):
        verify_injected_ts(tmp_ts, target_meta)


def test_chapter_parser_and_discovery(tmp_path: Path) -> None:
    ts_file = tmp_path / "show.hevc.ts"
    ts_file.write_bytes(b"")
    ch_file = tmp_path / "show.hevc.chapter.txt"
    ch_file.write_text(
        "\n".join(
            [
                "CHAPTER01=00:00:00.000",
                "CHAPTER01NAME=CM?",
                "CHAPTER02=00:00:10.000",
                "CHAPTER02NAME=A90Sec",
                "CHAPTER03=00:01:40.000",
                "CHAPTER03NAME=A",
                "CHAPTER04=00:01:50.000",
                "CHAPTER04NAME=A15Sec",
                "CHAPTER05=00:02:05.000",
                "CHAPTER05NAME=CM",
                "CHAPTER06=00:02:50.000",
                "CHAPTER06NAME=B",
                "CHAPTER07=00:11:50.000",
                "CHAPTER07NAME=CM",
                "CHAPTER08=00:12:50.000",
                "CHAPTER08NAME=C",
                "CHAPTER09=00:26:00.000",
                "CHAPTER09NAME=C15Sec",
                "CHAPTER10=00:26:15.000",
                "CHAPTER10NAME=CM",
                "CHAPTER11=00:27:00.000",
                "CHAPTER11NAME=D10Sec",
                "CHAPTER12=00:27:10.000",
                "CHAPTER12NAME=CM",
            ]
        ),
        encoding="utf-8",
    )

    assert find_chapter_file(ts_file) == ch_file
    chapters = parse_chapter_file(ch_file, total_duration=1800.0)
    parts = extract_program_parts(chapters)
    assert len(parts) == 3
    assert parts[0].label == "A90Sec+A"
    assert abs(parts[0].start - 10.0) < 1e-3
    assert parts[1].label == "B"
    assert abs(parts[1].start - 170.0) < 1e-3
    assert parts[2].label == "C"
    assert abs(parts[2].start - 770.0) < 1e-3


def test_vad_caption_alignment_with_cm_gap() -> None:
    """Synthetic CM-free caption stream vs target VAD with a 60s mid-episode CM."""
    rng = np.random.default_rng(7)
    fps = ALIGN_FPS
    src_dur = 500.0
    # Generate 40 realistic dialogue captions across two 180s parts starting at src t=20s
    caps: list[CaptionPES] = []
    speech_intervals: list[tuple[float, float]] = []
    t = 25.0
    while t < 370.0:
        dur = float(rng.uniform(1.2, 2.8))
        # Caption appears 0.5s before speech onset (standard ARIB anticipation)
        cap_t = t - 0.5
        n_chars = max(5, int(round(dur / 0.14)))
        caps.append(
            CaptionPES(
                pts_unwrapped=int(round(cap_t * PTS_HZ)),
                pcr_unwrapped=None,
                raw_pes=b"",
                data_group_id=1,
                is_management=False,
                is_clear_only=False,
                text="あ" * n_chars,
            )
        )
        speech_intervals.append((t, t + dur))
        t += dur + float(rng.uniform(1.5, 5.0))

    cap_sig = build_caption_activity(caps, src_anchor_pcr=0, src_duration=src_dur, fps=fps)

    # Target Part 1: tgt [30..210] corresponds to src [20..200] (offset = +10.0s)
    # Target CM:     tgt [210..270] (60s)
    # Target Part 2: tgt [270..450] corresponds to src [200..380] (offset = +70.0s)
    def make_part_vad(src_lo: float, src_hi: float) -> np.ndarray:
        n = int(round((src_hi - src_lo) * fps))
        arr = np.zeros(n, dtype=np.float32)
        for s0, s1 in speech_intervals:
            i0 = max(0, int(round((s0 - src_lo) * fps)))
            i1 = min(n, int(round((s1 - src_lo) * fps)))
            if i1 > i0:
                arr[i0:i1] = 0.95
        return arr

    part1 = ProgramPart(start=30.0, end=210.0, names=["B"])
    part2 = ProgramPart(start=270.0, end=450.0, names=["C"])
    res = align_captions_to_vad_parts(
        cap_sig,
        [(part1, make_part_vad(20.0, 200.0)), (part2, make_part_vad(200.0, 380.0))],
        src_duration=src_dur,
        tgt_duration=500.0,
        fps=fps,
    )
    assert res.source_anchor == "pcr"
    assert len(res.segments) == 2
    assert abs(res.segments[0].offset - 10.0) <= 0.15
    assert abs(res.segments[1].offset - 70.0) <= 0.15


def test_vad_alignment_cm_containing_source_rejects_false_global_prior() -> None:
    """When source ALSO contains mid-episode CMs, VAD sync must align each part independently."""
    rng = np.random.default_rng(19)
    fps = ALIGN_FPS
    src_dur = 700.0
    # Part 1 in source: [20..200], Source CM: [200..290] (90s), Part 2 in source: [290..620] (330s)
    caps: list[CaptionPES] = []
    part1_speech: list[tuple[float, float]] = []
    part2_speech: list[tuple[float, float]] = []

    def populate(t0: float, t1: float, bucket: list[tuple[float, float]]) -> None:
        t = t0 + 3.0
        while t < t1 - 5.0:
            dur = float(rng.uniform(1.2, 2.6))
            cap_t = t - 0.5
            n_chars = max(5, int(round(dur / 0.14)))
            caps.append(
                CaptionPES(
                    pts_unwrapped=int(round(cap_t * PTS_HZ)),
                    pcr_unwrapped=None,
                    raw_pes=b"",
                    data_group_id=1,
                    is_management=False,
                    is_clear_only=False,
                    text="あ" * n_chars,
                )
            )
            bucket.append((t, t + dur))
            t += dur + float(rng.uniform(1.4, 4.5))

    populate(20.0, 200.0, part1_speech)
    populate(290.0, 620.0, part2_speech)

    cap_sig = build_caption_activity(caps, src_anchor_pcr=0, src_duration=src_dur, fps=fps)

    def make_vad(src_lo: float, src_hi: float, intervals: list[tuple[float, float]]) -> np.ndarray:
        n = int(round((src_hi - src_lo) * fps))
        arr = np.zeros(n, dtype=np.float32)
        for s0, s1 in intervals:
            i0 = max(0, int(round((s0 - src_lo) * fps)))
            i1 = min(n, int(round((s1 - src_lo) * fps)))
            if i1 > i0:
                arr[i0:i1] = 0.95
        return arr

    # Target Part 1: [10..190] (offset = -10s), Target CM: [190..350] (160s), Target Part 2: [350..680] (offset = +60s)
    part1 = ProgramPart(start=10.0, end=190.0, names=["B"])
    part2 = ProgramPart(start=350.0, end=680.0, names=["C"])
    res = align_captions_to_vad_parts(
        cap_sig,
        [(part1, make_vad(20.0, 200.0, part1_speech)), (part2, make_vad(290.0, 620.0, part2_speech))],
        src_duration=src_dur,
        tgt_duration=700.0,
        fps=fps,
    )
    assert len(res.segments) == 2
    assert abs(res.segments[0].offset - (-10.0)) <= 0.2
    assert abs(res.segments[1].offset - 60.0) <= 0.2


def test_caption_stats_rejects_cm_only_and_accepts_real_and_short() -> None:
    """15s-bin coverage rejects clustered mid-roll CM captions while accepting normal & short anime."""
    from tsugiki.ts.inspect import _apply_caption_stats

    def make_cap(t_sec: float) -> CaptionPES:
        return CaptionPES(
            pts_unwrapped=int(round(t_sec * PTS_HZ)),
            pcr_unwrapped=int(round(t_sec * PTS_HZ)),
            raw_pes=b"",
            data_group_id=1,
            is_management=False,
            is_clear_only=False,
            text="テスト字幕",
        )

    # 1. 30-min recording with 45 CM-only captions clustered into 3 CM breaks -> False
    cm_caps = (
        [make_cap(235.0 + i * 2.0) for i in range(15)]
        + [make_cap(720.0 + i * 2.0) for i in range(15)]
        + [make_cap(1560.0 + i * 2.0) for i in range(15)]
    )
    meta_cm = TSMetadata(path=Path("cm.ts"), file_size=100, packet_size=188, stream_duration=1800.0)
    _apply_caption_stats(meta_cm, cm_caps, 0, 0, int(1800 * PTS_HZ), pcr_duration_s=1800.0)
    assert meta_cm.caption_main_body_count == 45
    assert meta_cm.has_caption is False

    # 2. Write_SubOnly CM-only TS where ffprobe reported 75s, PCR is 1800s -> must use PCR duration and reject
    meta_subonly_cm = TSMetadata(path=Path("sub_cm.ts"), file_size=100, packet_size=188, stream_duration=75.0)
    _apply_caption_stats(
        meta_subonly_cm,
        [make_cap(40.0 + i * 2.0) for i in range(15)],
        0,
        0,
        int(1800 * PTS_HZ),
        pcr_duration_s=1800.0,
    )
    assert meta_subonly_cm.stream_duration == 1800.0
    assert meta_subonly_cm.has_caption is False

    # 3. Normal 30-min anime (~300 captions spread across 1400s) -> True
    anime_caps = [make_cap(60.0 + i * 5.0) for i in range(300)]
    meta_anime = TSMetadata(path=Path("anime.ts"), file_size=100, packet_size=188, stream_duration=1800.0)
    _apply_caption_stats(meta_anime, anime_caps, 0, 0, int(1800 * PTS_HZ), pcr_duration_s=1800.0)
    assert meta_anime.has_caption is True

    # 4. 5-min short anime (~40 captions spread across 240s) -> True
    short_caps = [make_cap(35.0 + i * 5.5) for i in range(40)]
    meta_short = TSMetadata(path=Path("short.ts"), file_size=100, packet_size=188, stream_duration=300.0)
    _apply_caption_stats(meta_short, short_caps, 0, 0, int(300 * PTS_HZ), pcr_duration_s=300.0)
    assert meta_short.has_caption is True


def test_syoboi_bs4k_and_subchannel_lookup() -> None:
    with SyoboiClient(request_interval_seconds=0.0) as client:
        # Nationwide GR / BS / CS stations from bundled channels.json
        assert client.lookup_station(1024) is not None
        assert client.lookup_station(1024).ch_id == 1  # type: ignore[union-attr]
        assert client.lookup_station(23608) is not None
        assert client.lookup_station(23608).ch_id == 19  # type: ignore[union-attr]
        assert client.lookup_station(333) is not None
        assert client.lookup_station(333).ch_id == 20  # type: ignore[union-attr]

        # Terrestrial subchannel fallback (e.g. NTV subch 1041 -> 1040, NHK E subch 1033 -> 1032)
        sub_ntv = client.lookup_station(1041, onid=0x7FE0)
        assert sub_ntv is not None and sub_ntv.ch_id == 4
        sub_etv = client.lookup_station(1033, onid=0x7FE0)
        assert sub_etv is not None and sub_etv.ch_id == 2

        # BS2K subchannel (e.g. BS Asahi 152 -> 151)
        sub_bsa = client.lookup_station(152, onid=4)
        assert sub_bsa is not None and sub_bsa.ch_id == 18

        # BS4K (ONID=11) collision guard
        bs4k_nhk = client.lookup_station(101, onid=11)
        assert bs4k_nhk is not None and bs4k_nhk.ch_id == 283
        assert client.lookup_station(211, onid=11) is None  # Shop Channel 4K != BS11




def test_scan_caption_stream_keeps_complete_pes_before_packet_loss(tmp_path: Path) -> None:
    """A lost packet after a complete PES must not discard it."""
    from tsugiki.ts.inspect import _scan_caption_stream

    pid = 0x0145
    pes_list = [
        build_management_caption_pes(90000 * 10),
        build_clear_caption_pes(90000 * 11),
        build_management_caption_pes(90000 * 12),
        build_clear_caption_pes(90000 * 13),
        build_clear_caption_pes(90000 * 14),
        build_management_caption_pes(90000 * 15),
    ]
    packets: list[bytes] = []
    cc = 0
    for idx, pes in enumerate(pes_list):
        pkts, new_cc = packetize_pes(pes, pid, cc)
        if idx not in (2, 4):
            packets.extend(pkts)
        cc = new_cc
    path = tmp_path / "loss.ts"
    path.write_bytes(b"".join(packets))

    captions, *_ = _scan_caption_stream(path, pid)
    assert [c.pts_unwrapped // 90000 for c in captions] == [10, 11, 13, 15]
    assert [c.is_management for c in captions] == [True, False, False, True]


def test_psi_accumulator_parses_packetized_pmt_with_caption() -> None:
    """_PsiAccumulator + _parse_pmt_section_into_meta must recover video/audio/caption PIDs from packetized PMT."""
    from tsugiki.ts.inspect import _PsiAccumulator, _parse_pmt_section_into_meta

    body = bytearray(
        bytes.fromhex(
            "02b0000097c10000e111f000"
            "24e140f000"
            "0fe141f000"
        )
    )
    sec_len = len(body) - 3 + 4
    body[1] = (body[1] & 0xF0) | ((sec_len >> 8) & 0x0F)
    body[2] = sec_len & 0xFF
    orig_pmt = bytes(body) + mpeg2_crc32(body).to_bytes(4, "big")
    pmt_with_cap = rewrite_pmt_section(
        orig_pmt,
        caption_pid=0x0145,
        caption_es_descriptors=DEFAULT_CAPTION_ES_DESCRIPTORS,
        existing_caption_pids=set(),
    )
    pkts, _ = packetize_psi_section(pmt_with_cap, 0x0101, 0)

    acc = _PsiAccumulator()
    sec = None
    for pkt in pkts:
        sec = acc.feed(pkt)
    assert sec == pmt_with_cap

    meta = TSMetadata(path=Path("dummy.ts"), file_size=188, packet_size=188, program_number=151, pmt_pid=0x0101)
    assert _parse_pmt_section_into_meta(sec, meta, set()) is True
    assert meta.pcr_pid == 0x0111
    assert meta.video_pid == 0x0140
    assert meta.audio_pid == 0x0141
    assert meta.caption_pids == [0x0145]
    assert meta.caption_es_descriptors == DEFAULT_CAPTION_ES_DESCRIPTORS


def test_rich_progress_reporter_tty_and_non_tty_and_summary() -> None:
    """RichProgressReporter works cleanly in both TTY and non-TTY consoles and renders ScanSummary."""
    import io

    from rich.console import Console

    from tsugiki.progress import RichProgressReporter, ScanSummary, format_elapsed, render_scan_summary

    assert format_elapsed(12.34) == "12.3s"
    assert format_elapsed(125.0) == "2m 05s"
    assert format_elapsed(3665.0) == "1h 01m 05s"

    # Non-TTY console automatically disables live progress
    buf_non_tty = io.StringIO()
    c_non_tty = Console(file=buf_non_tty, force_terminal=False)
    with RichProgressReporter(c_non_tty, enabled=True) as rep:
        assert rep.is_live is False
        rep.on_discover(10, 5)
        rep.on_index_start(5)
        rep.on_inspect_file(Path("a.ts"))
        rep.on_index_item("inspected")
        rep.on_syoboi_batch(1)
        rep.on_index_item("matched", advance=0)
        rep.on_index_end()

    # Forced-TTY console drives live progress & counters cleanly
    buf_tty = io.StringIO()
    c_tty = Console(file=buf_tty, force_terminal=True, width=100)
    with RichProgressReporter(c_tty, enabled=True) as rep:
        assert rep.is_live is True
        rep.on_discover(3, 2)
        rep.on_index_start(2)
        rep.on_inspect_file(Path("a.ts"))
        rep.on_index_item("inspected")
        rep.on_inspect_file(Path("b.ts"))
        rep.on_index_item("excluded")
        rep.on_syoboi_batch(1)
        rep.on_index_item("matched", advance=0)
        rep.on_index_end()
        rep.on_inject_start(1)
        rep.on_inject_item_start("作品A #1 -> BS11")
        rep.on_inject_item_done(success=True)
        rep.on_inject_end()

    summary = ScanSummary(
        discovered=100,
        already_indexed=50,
        newly_indexed=50,
        matched=45,
        unmatched=3,
        excluded=2,
        injected=12,
        failed=1,
        elapsed_seconds=95.0,
    )
    render_scan_summary(c_non_tty, summary)
    rendered = buf_non_tty.getvalue()
    assert "Scan Summary" in rendered
    assert "1m 35s" in rendered
    assert "12" in rendered


def test_vad_alignment_short_part_contradicting_global_prior() -> None:
    """A short part must not be forced onto the global prior when an excluded gap precedes later parts."""
    rng = np.random.default_rng(3)
    fps = ALIGN_FPS
    src_dur = 520.0
    caps: list[CaptionPES] = []
    speech_intervals: list[tuple[float, float]] = []
    t = 22.0
    while t < 470.0:
        dur = float(rng.uniform(1.2, 2.8))
        n_chars = max(5, int(round(dur / 0.14)))
        caps.append(
            CaptionPES(
                pts_unwrapped=int(round((t - 0.5) * PTS_HZ)),
                pcr_unwrapped=None,
                raw_pes=b"",
                data_group_id=1,
                is_management=False,
                is_clear_only=False,
                text="あ" * n_chars,
            )
        )
        speech_intervals.append((t, t + dur))
        t += dur + float(rng.uniform(1.0, 4.0))

    cap_sig = build_caption_activity(caps, src_anchor_pcr=0, src_duration=src_dur, fps=fps)

    def make_part_vad(src_lo: float, src_hi: float) -> np.ndarray:
        n = int(round((src_hi - src_lo) * fps))
        arr = np.zeros(n, dtype=np.float32)
        for s0, s1 in speech_intervals:
            i0 = max(0, int(round((s0 - src_lo) * fps)))
            i1 = min(n, int(round((s1 - src_lo) * fps)))
            if i1 > i0:
                arr[i0:i1] = 0.95
        return arr

    part_a = ProgramPart(start=30.0, end=60.0, names=["A"])
    part_b = ProgramPart(start=100.0, end=300.0, names=["B"])
    part_c = ProgramPart(start=340.0, end=540.0, names=["C"])
    res = align_captions_to_vad_parts(
        cap_sig,
        [
            (part_a, make_part_vad(20.0, 50.0)),
            (part_b, make_part_vad(60.0, 260.0)),
            (part_c, make_part_vad(260.0, 460.0)),
        ],
        src_duration=src_dur,
        tgt_duration=600.0,
        fps=fps,
    )
    offsets = [round(s.offset, 1) for s in res.segments]
    assert len(offsets) == 3
    assert abs(offsets[0] - 10.0) <= 0.15
    assert abs(offsets[1] - 40.0) <= 0.15
    assert abs(offsets[2] - 80.0) <= 0.15
