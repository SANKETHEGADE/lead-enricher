"""Terminal output: step-by-step agent log lines and the final summary table (rich)."""

from __future__ import annotations

from collections.abc import Sequence

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from lead_enricher.schemas import BatchRunOutput, EnrichedDomainReport
from lead_enricher.scraper.cleaner import format_compression

_STATUS_STYLE = {"success": "bold green", "partial_success": "bold yellow", "failed": "bold red"}


def _short(text: str, limit: int = 96) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else f"{text[: limit - 3]}..."


class RunReporter:
    """Writes the run log. All scraped strings are escaped so stray ``[brackets]`` cannot break markup."""

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console(highlight=False, soft_wrap=False)

    def _line(self, domain: str, tag: str, style: str, message: str) -> None:
        self.console.print(f"[dim]{escape(domain):<16}[/dim] [{style}]{tag:<9}[/{style}] {message}")

    # -- run level ------------------------------------------------------------------------------
    def banner(self, domains: Sequence[str], models: dict[str, str], search_providers: Sequence[str]) -> None:
        body = (
            f"[bold]Targets[/bold]   {escape(', '.join(domains))}\n"
            f"[bold]Models[/bold]    navigator={escape(models.get('navigator', '?'))}  "
            f"extractor={escape(models.get('extractor', '?'))}  triage={escape(models.get('triage', '?'))}\n"
            f"[bold]Search[/bold]    {escape(' -> '.join(search_providers) if search_providers else 'disabled')}"
        )
        self.console.print(Panel(body, title="Autonomous Lead Enrichment Agent", border_style="cyan", expand=False))

    def notice(self, message: str, style: str = "yellow") -> None:
        self.console.print(f"[{style}]{escape(message)}[/{style}]")

    # -- domain level ---------------------------------------------------------------------------
    def domain_start(self, index: int, total: int, domain: str) -> None:
        self.console.rule(f"[bold cyan]{index}/{total}  {escape(domain)}[/bold cyan]", align="left")

    def step(self, domain: str, step: int, max_steps: int, tool_names: Sequence[str]) -> None:
        tools = ", ".join(tool_names) if tool_names else "no tool call (finished)"
        self._line(domain, f"step {step}/{max_steps}", "bold blue", f"Agent chose: [bold]{escape(tools)}[/bold]")

    def tool(self, domain: str, name: str, detail: str, *, ok: bool = True) -> None:
        style = "green" if ok else "yellow"
        self._line(domain, "tool", style, f"{escape(name)}  {escape(_short(detail, 110))}")

    def compression(self, domain: str, url: str, raw_bytes: int, clean_chars: int, deduped_blocks: int) -> None:
        extra = f"  [dim]({deduped_blocks} repeated blocks dropped)[/dim]" if deduped_blocks else ""
        self._line(
            domain,
            "dom",
            "magenta",
            f"{escape(_short(url, 60))}  [bold]{format_compression(raw_bytes, clean_chars)}[/bold]{extra}",
        )

    def fallback(self, domain: str, message: str) -> None:
        self._line(domain, "fallback", "yellow", escape(_short(message, 130)))

    def warning(self, domain: str, message: str) -> None:
        self._line(domain, "warn", "yellow", escape(_short(message, 130)))

    def info(self, domain: str, message: str) -> None:
        self._line(domain, "info", "cyan", escape(_short(message, 130)))

    def verifier(self, domain: str, message: str) -> None:
        self._line(domain, "verify", "red", escape(_short(message, 130)))

    def domain_done(self, report: EnrichedDomainReport) -> None:
        telemetry = report.telemetry
        lead = report.lead
        style = _STATUS_STYLE[report.status]
        self._line(
            lead.domain,
            "done",
            style,
            f"[{style}]{report.status}[/{style}]  confidence={lead.data_confidence_score:.2f}  "
            f"leaders={len(lead.key_leadership)}  emails={len(lead.contact_points.emails)}  "
            f"cost=${telemetry.estimated_cost_usd:.4f}  {telemetry.duration_seconds:.1f}s",
        )

    # -- summary ----------------------------------------------------------------------------------
    def summary(self, batch: BatchRunOutput, written: Sequence[str] = ()) -> None:
        """Per-domain rows plus a TOTAL row whose duration is the batch wall clock (not the per-domain sum)."""
        table = Table(title="Lead enrichment summary", header_style="bold", title_style="bold cyan")
        table.add_column("Domain", no_wrap=True)
        table.add_column("Status", no_wrap=True)
        table.add_column("Pages", justify="right")
        table.add_column("Searches", justify="right")
        table.add_column("Tokens", justify="right")
        table.add_column("Est. Cost", justify="right")
        table.add_column("Confidence", justify="right")
        table.add_column("Duration", justify="right")
        for report in batch.results:
            telemetry = report.telemetry
            tokens = (
                telemetry.input_tokens
                + telemetry.output_tokens
                + telemetry.cache_read_tokens
                + telemetry.cache_creation_tokens
            )
            style = _STATUS_STYLE[report.status]
            table.add_row(
                escape(report.lead.domain),
                f"[{style}]{report.status}[/{style}]",
                str(telemetry.pages_visited),
                str(telemetry.search_queries_run),
                f"{tokens:,}",
                f"${telemetry.estimated_cost_usd:.4f}",
                f"{report.lead.data_confidence_score:.2f}",
                f"{telemetry.duration_seconds:.1f}s",
            )
        if len(batch.results) > 1:
            totals = batch.totals
            total_tokens = (
                totals.input_tokens + totals.output_tokens + totals.cache_read_tokens + totals.cache_creation_tokens
            )
            table.add_section()
            table.add_row(
                "[bold]TOTAL[/bold]",
                "",
                "",
                "",
                f"{total_tokens:,}",
                f"${totals.estimated_cost_usd:.4f}",
                "",
                f"{totals.duration_seconds:.1f}s",
            )
        self.console.print()
        self.console.print(table)
        for path in written:
            self.console.print(f"[green]wrote[/green] {escape(path)}")
