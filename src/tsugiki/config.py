"""Configuration loading for tsugiki."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from tsugiki.models import OutputMode


@dataclass(slots=True)
class TsugikiConfig:
    """Runtime configuration for tsugiki daemon and matching."""

    watch_dirs: list[Path] = field(default_factory=list)
    output_mode: OutputMode = "output-dir"
    output_dir: Path | None = None
    output_suffix: str = ".subbed"
    add_caption_mark: bool = True
    in_place_backup: bool = False
    state_db: Path = Path("tsugiki-state.db")
    extensions: list[str] = field(default_factory=lambda: [".ts", ".m2ts"])
    settle_seconds: int = 5
    max_age_days: int | None = None
    min_confidence: float = 0.25
    syoboi_cache_ttl_hours: int = 24
    syoboi_request_interval_seconds: float = 5.0
    preferred_source_channels: list[str] = field(default_factory=list)
    preferred_target_channels: list[str] = field(
        default_factory=lambda: [
            "BS11",
            "BS朝日",
            "BS日テレ",
            "BSテレ東",
            "BS-TBS",
            "AT-X",
        ]
    )
    exclude_channels: list[str] = field(default_factory=list)
    service_ch_ids: dict[int, int] = field(default_factory=dict)
    log_level: str = "INFO"


def load_config(path: Path) -> TsugikiConfig:
    """Load `TsugikiConfig` from a TOML file."""
    with open(path, "rb") as f:
        raw = tomllib.load(f)

    cfg = TsugikiConfig()
    if "watch_dirs" in raw:
        cfg.watch_dirs = [Path(p) for p in raw["watch_dirs"]]
    if "output_mode" in raw:
        mode = str(raw["output_mode"])
        if mode not in ("output-dir", "in-place", "suffix"):
            raise ValueError(f"Invalid output_mode: {mode!r}")
        cfg.output_mode = mode  # type: ignore[assignment]
    if raw.get("output_dir"):
        cfg.output_dir = Path(raw["output_dir"])
    if "output_suffix" in raw:
        cfg.output_suffix = str(raw["output_suffix"])
    if "add_caption_mark" in raw:
        cfg.add_caption_mark = bool(raw["add_caption_mark"])
    if "in_place_backup" in raw:
        cfg.in_place_backup = bool(raw["in_place_backup"])
    if "state_db" in raw:
        cfg.state_db = Path(raw["state_db"])
    if "extensions" in raw:
        cfg.extensions = [str(e).lower() for e in raw["extensions"]]
    if "settle_seconds" in raw:
        cfg.settle_seconds = int(raw["settle_seconds"])
    if raw.get("max_age_days") is not None:
        cfg.max_age_days = int(raw["max_age_days"])
    if "min_confidence" in raw:
        cfg.min_confidence = float(raw["min_confidence"])
    if "syoboi_cache_ttl_hours" in raw:
        cfg.syoboi_cache_ttl_hours = int(raw["syoboi_cache_ttl_hours"])
    if "syoboi_request_interval_seconds" in raw:
        cfg.syoboi_request_interval_seconds = float(raw["syoboi_request_interval_seconds"])
    if "preferred_source_channels" in raw:
        cfg.preferred_source_channels = [str(c) for c in raw["preferred_source_channels"]]
    if "preferred_target_channels" in raw:
        cfg.preferred_target_channels = [str(c) for c in raw["preferred_target_channels"]]
    if "exclude_channels" in raw:
        cfg.exclude_channels = [str(c) for c in raw["exclude_channels"]]
    if "service_ch_ids" in raw:
        cfg.service_ch_ids = {int(k): int(v) for k, v in raw["service_ch_ids"].items()}
    if "log_level" in raw:
        cfg.log_level = str(raw["log_level"]).upper()
    return cfg
