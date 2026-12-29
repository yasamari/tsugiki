"""Progress reporting abstractions and Rich terminal progress display for tsugiki."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from rich.console import Console, Group
from rich.live import Live
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    ProgressColumn,
    SpinnerColumn,
    Task,
    TaskID,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text


@dataclass(slots=True)
class ScanSummary:
    """Aggregate counters for a `tsugiki scan` pass."""

    discovered: int = 0
    already_indexed: int = 0
    newly_indexed: int = 0
    matched: int = 0
    unmatched: int = 0
    excluded: int = 0
    lookup_errors: int = 0
    inspect_errors: int = 0
    injected: int = 0
    failed: int = 0
    elapsed_seconds: float = 0.0


class ProgressReporter(Protocol):
    """Lightweight event sink for scanner and CLI batch progress."""

    @property
    def is_live(self) -> bool: ...

    def on_discover(self, total: int, pending: int) -> None: ...
    def on_index_start(self, total: int) -> None: ...
    def on_inspect_file(self, path: Path) -> None: ...
    def on_syoboi_batch(self, count: int) -> None: ...
    def on_index_item(self, status: str, *, advance: int = 1) -> None: ...
    def on_index_end(self) -> None: ...
    def on_inject_start(self, total: int) -> None: ...
    def on_inject_item_start(self, label: str) -> None: ...
    def on_inject_item_done(self, *, success: bool) -> None: ...
    def on_inject_end(self) -> None: ...


class NullProgressReporter:
    """No-op progress reporter used when no UI is attached."""

    @property
    def is_live(self) -> bool:
        return False

    def on_discover(self, total: int, pending: int) -> None:
        pass

    def on_index_start(self, total: int) -> None:
        pass

    def on_inspect_file(self, path: Path) -> None:
        pass

    def on_syoboi_batch(self, count: int) -> None:
        pass

    def on_index_item(self, status: str, *, advance: int = 1) -> None:
        pass

    def on_index_end(self) -> None:
        pass

    def on_inject_start(self, total: int) -> None:
        pass

    def on_inject_item_start(self, label: str) -> None:
        pass

    def on_inject_item_done(self, *, success: bool) -> None:
        pass

    def on_inject_end(self) -> None:
        pass


class _RateColumn(ProgressColumn):
    """Displays processing throughput in items/sec."""

    def render(self, task: Task) -> Text:
        speed = task.finished_speed or task.speed
        if speed is None or speed <= 0:
            return Text("--/s", style="dim")
        return Text(f"{speed:.1f}/s", style="cyan")


def _truncate(text: str, limit: int = 52) -> str:
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


class RichProgressReporter:
    """TTY-aware Rich live progress bar with phase counters and status line."""

    def __init__(self, console: Console, *, enabled: bool = True) -> None:
        self._console = console
        self._live_enabled = bool(enabled and console.is_terminal)
        self._progress: Progress | None = None
        self._live: Live | None = None
        self._status_line = Text("")

        self._index_task: TaskID | None = None
        self._inject_task: TaskID | None = None

        self._matched = 0
        self._unmatched = 0
        self._excluded = 0
        self._errors = 0
        self._injected_ok = 0
        self._injected_fail = 0
        self._current_detail = ""
        self._active_phase: str = ""

    @property
    def is_live(self) -> bool:
        return self._live_enabled

    def _renderable(self) -> Group:
        assert self._progress is not None
        if self._status_line.plain:
            return Group(self._progress, self._status_line)
        return Group(self._progress)

    def _refresh(self) -> None:
        if self._live is not None:
            self._live.update(self._renderable())

    def __enter__(self) -> RichProgressReporter:
        if self._live_enabled:
            self._progress = Progress(
                SpinnerColumn(),
                TextColumn("[bold]{task.description}"),
                BarColumn(bar_width=28),
                MofNCompleteColumn(),
                TaskProgressColumn(),
                _RateColumn(),
                TimeElapsedColumn(),
                TextColumn("[dim]ETA[/dim]"),
                TimeRemainingColumn(),
                console=self._console,
            )
            self._live = Live(
                self._renderable(),
                console=self._console,
                refresh_per_second=10,
                transient=False,
            )
            self._live.start()
        return self

    def __exit__(self, *args: object) -> None:
        if self._live is not None:
            self._status_line = Text("")
            self._refresh()
            self._live.stop()
            self._live = None
            self._progress = None

    def _update_status_line(self) -> None:
        if self._live is None:
            return
        if self._active_phase == "index":
            counts = (
                f"[green]Matched:{self._matched}[/green] "
                f"[yellow]NoMatch:{self._unmatched}[/yellow] "
                f"[dim]Excl:{self._excluded}[/dim] "
                f"[red]Err:{self._errors}[/red]"
            )
        elif self._active_phase == "inject":
            counts = f"[green]OK:{self._injected_ok}[/green] [red]Fail:{self._injected_fail}[/red]"
        else:
            self._status_line = Text("")
            self._refresh()
            return
        suffix = f" [dim]|[/dim] {self._current_detail}" if self._current_detail else ""
        self._status_line = Text.from_markup(f"  {counts}{suffix}")
        self._refresh()

    def on_discover(self, total: int, pending: int) -> None:
        if self._live_enabled:
            self._console.print(
                f"[bold]Discovered:[/bold] {total} file(s) ({pending} new/changed to index)"
            )

    def on_index_start(self, total: int) -> None:
        if self._progress is None or total <= 0:
            return
        self._active_phase = "index"
        self._matched = 0
        self._unmatched = 0
        self._excluded = 0
        self._errors = 0
        self._current_detail = ""
        self._index_task = self._progress.add_task("[cyan]Indexing ", total=total)
        self._update_status_line()

    def on_inspect_file(self, path: Path) -> None:
        if self._live is None:
            return
        self._current_detail = f"Inspecting [dim]{_truncate(path.name)}[/dim]"
        self._update_status_line()

    def on_syoboi_batch(self, count: int) -> None:
        if self._live is None:
            return
        self._current_detail = f"[magenta]Syoboi API batch lookup ({count} files)...[/magenta]"
        self._update_status_line()

    def on_index_item(self, status: str, *, advance: int = 1) -> None:
        if status == "matched":
            self._matched += 1
        elif status == "no_match":
            self._unmatched += 1
        elif status == "excluded":
            self._excluded += 1
        elif status in ("lookup_error", "inspect_error"):
            self._errors += 1
        if self._progress is not None and self._index_task is not None:
            if advance > 0:
                self._progress.advance(self._index_task, advance)
            self._update_status_line()

    def on_index_end(self) -> None:
        if self._live is None:
            return
        self._active_phase = ""
        self._current_detail = ""
        self._update_status_line()

    def on_inject_start(self, total: int) -> None:
        if self._progress is None or total <= 0:
            return
        self._active_phase = "inject"
        self._injected_ok = 0
        self._injected_fail = 0
        self._current_detail = ""
        self._inject_task = self._progress.add_task("[green]Injecting", total=total)
        self._update_status_line()

    def on_inject_item_start(self, label: str) -> None:
        if self._live is None:
            return
        self._current_detail = _truncate(label, 56)
        self._update_status_line()

    def on_inject_item_done(self, *, success: bool) -> None:
        if success:
            self._injected_ok += 1
        else:
            self._injected_fail += 1
        if self._progress is not None and self._inject_task is not None:
            self._progress.advance(self._inject_task, 1)
            self._update_status_line()

    def on_inject_end(self) -> None:
        if self._live is None:
            return
        self._active_phase = ""
        self._current_detail = ""
        self._update_status_line()


def format_elapsed(seconds: float) -> str:
    """Format elapsed seconds as `Xm Ys` or `Xh Ym Zs`."""
    total = int(round(max(0.0, seconds)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    if m > 0:
        return f"{m}m {s:02d}s"
    return f"{seconds:.1f}s"


def render_scan_summary(console: Console, summary: ScanSummary) -> None:
    """Print a compact Rich summary table at the end of a scan."""
    table = Table(title="Scan Summary", show_header=False)
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value", justify="right")

    table.add_row("Discovered Files", str(summary.discovered))
    if summary.already_indexed:
        table.add_row("Already Indexed (Skipped)", str(summary.already_indexed))
    table.add_row("Newly Indexed", str(summary.newly_indexed))
    table.add_row("  Matched (Syoboi)", f"[green]{summary.matched}[/green]")
    if summary.unmatched:
        table.add_row("  Unmatched", f"[yellow]{summary.unmatched}[/yellow]")
    if summary.excluded:
        table.add_row("  Excluded", f"[dim]{summary.excluded}[/dim]")
    total_idx_err = summary.lookup_errors + summary.inspect_errors
    if total_idx_err:
        table.add_row("  Index/Lookup Errors", f"[red]{total_idx_err}[/red]")
    table.add_row("Captions Injected", f"[bold green]{summary.injected}[/bold green]")
    if summary.failed:
        table.add_row("Injection Failed", f"[bold red]{summary.failed}[/bold red]")
    table.add_row("Elapsed Time", format_elapsed(summary.elapsed_seconds))
    console.print(table)
