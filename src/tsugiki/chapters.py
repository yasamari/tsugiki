"""OGM `.chapter.txt` parser and CM/program part extractor."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_CH_TIME_RE = re.compile(r"^CHAPTER(\d+)\s*=\s*(\d{1,2}):(\d{2}):(\d{2}(?:\.\d+)?)$", re.IGNORECASE)
_CH_NAME_RE = re.compile(r"^CHAPTER(\d+)NAME\s*=\s*(.*)$", re.IGNORECASE)
_CM_NAME_RE = re.compile(r"^CM\??$", re.IGNORECASE)
_SHORT_SPOT_RE = re.compile(r"^[A-Z]?(?:5|10|15|20|30)Sec$", re.IGNORECASE)


@dataclass(slots=True)
class Chapter:
    """Single chapter entry parsed from an OGM chapter file."""

    index: int
    start: float  # Seconds relative to video start
    end: float | None  # End in seconds (None if last chapter and total_duration unknown)
    name: str
    is_cm: bool

    @property
    def duration(self) -> float:
        if self.end is None:
            return 0.0
        return max(0.0, self.end - self.start)


@dataclass(slots=True)
class ProgramPart:
    """Contiguous non-CM program part extracted from a chapter list."""

    start: float  # Seconds relative to video start
    end: float
    names: list[str]

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    @property
    def label(self) -> str:
        return "+".join(self.names)


def find_chapter_file(ts_path: Path) -> Path | None:
    """Locate a companion `.chapter.txt` next to `ts_path` if present.

    Checks `<name_without_.ts>.chapter.txt` (e.g. `foo.hevc.ts` -> `foo.hevc.chapter.txt`),
    `<name>.chapter.txt`, and `<base_stem>.chapter.txt`.
    """
    ts_path = Path(ts_path)
    name = ts_path.name
    candidates: list[Path] = []

    if ts_path.suffix:
        candidates.append(ts_path.with_suffix(".chapter.txt"))
    candidates.append(ts_path.with_name(f"{name}.chapter.txt"))

    for compound in (".hevc.ts", ".h265.ts", ".h264.ts", ".m2ts", ".ts"):
        if name.lower().endswith(compound):
            base = name[: -len(compound)]
            candidates.append(ts_path.with_name(f"{base}.chapter.txt"))
            break

    for cand in candidates:
        if cand.is_file():
            return cand
    return None


def parse_chapter_file(path: Path, total_duration: float | None = None) -> list[Chapter]:
    """Parse an OGM `CHAPTERnn` / `CHAPTERnnNAME` file into ordered `Chapter` objects."""
    raw = Path(path).read_text(encoding="utf-8-sig")
    times: dict[int, float] = {}
    names: dict[int, str] = {}

    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        m_t = _CH_TIME_RE.match(s)
        if m_t:
            idx = int(m_t.group(1))
            hh = int(m_t.group(2))
            mm = int(m_t.group(3))
            ss = float(m_t.group(4))
            times[idx] = hh * 3600.0 + mm * 60.0 + ss
            continue
        m_n = _CH_NAME_RE.match(s)
        if m_n:
            idx = int(m_n.group(1))
            names[idx] = m_n.group(2).strip()

    ordered_indices = sorted(times.keys(), key=lambda i: (times[i], i))
    chapters: list[Chapter] = []
    for pos, idx in enumerate(ordered_indices):
        start = times[idx]
        if pos + 1 < len(ordered_indices):
            end: float | None = times[ordered_indices[pos + 1]]
        else:
            end = total_duration if (total_duration is not None and total_duration > start) else None
        name = names.get(idx, "")
        is_cm = bool(_CM_NAME_RE.match(name))
        chapters.append(Chapter(index=idx, start=start, end=end, name=name, is_cm=is_cm))

    return chapters


def extract_program_parts(
    chapters: list[Chapter],
    *,
    min_part_seconds: float = 30.0,
) -> list[ProgramPart]:
    """Extract contiguous non-CM program parts from parsed chapters.

    Excludes explicit `CM` / `CM?` chapters as well as short commercial/sponsor spots
    (e.g. `A15Sec`, `C15Sec`, `D10Sec` <= 20s) that `chapter_exe`/`join_logo_scp` often
    leaves labeled separately next to CM blocks.
    """
    n = len(chapters)
    keep = [False] * n
    for i, ch in enumerate(chapters):
        if ch.is_cm or ch.end is None or ch.duration <= 0.0:
            continue
        # Short `*15Sec` / `*10Sec` spot chapters (<= 20s) are typically commercials or sponsor reads
        if ch.duration <= 20.0 and _SHORT_SPOT_RE.match(ch.name):
            continue
        # Isolated tiny segment (<= 20s) sandwiched between CM/edges
        prev_is_cm = i == 0 or chapters[i - 1].is_cm
        next_is_cm = i == n - 1 or chapters[i + 1].is_cm
        if ch.duration <= 20.0 and prev_is_cm and next_is_cm:
            continue
        keep[i] = True

    parts: list[ProgramPart] = []
    i = 0
    while i < n:
        if not keep[i]:
            i += 1
            continue
        start = chapters[i].start
        end = chapters[i].end or start
        part_names = [chapters[i].name or f"CH{chapters[i].index:02d}"]
        i += 1
        while i < n and keep[i] and abs(chapters[i].start - end) <= 0.05:
            end = chapters[i].end or end
            part_names.append(chapters[i].name or f"CH{chapters[i].index:02d}")
            i += 1
        if (end - start) >= min_part_seconds:
            parts.append(ProgramPart(start=start, end=end, names=part_names))

    return parts
