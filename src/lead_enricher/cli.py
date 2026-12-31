"""Typer command-line interface: ``python -m lead_enricher [DOMAINS]... [OPTIONS]``."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from typing import Annotated

import typer
from anthropic import AsyncAnthropic
from pydantic import ValidationError
from rich.console import Console
from rich.markup import escape

from lead_enricher import __version__
from lead_enricher.agent.gemini import GeminiClient
from lead_enricher.agent.llm import LLMClient
from lead_enricher.agent.orchestrator import LeadEnrichmentPipeline, ReportCallback
from lead_enricher.config import DEFAULT_DOMAINS, ProviderName, Settings, load_settings
from lead_enricher.observability.console import RunReporter
from lead_enricher.output import (
    OutputWriteError,
    append_checkpoint,
    build_batch_output,
    read_checkpoint,
    validate_json_file,
    write_csv,
    write_json,
)
from lead_enricher.schemas import BatchRunOutput, EnrichedDomainReport
from lead_enricher.scraper.browser import BrowserManager
from lead_enricher.scraper.urls import normalize_domain
from lead_enricher.tools.search import build_search_client

app = typer.Typer(
    add_completion=False,
    no_args_is_help=False,
    help="Autonomous Lead Enrichment Agent - browse company sites and extract verified lead records.",
)


def parse_domains(positional: list[str] | None, option_values: list[str] | None) -> list[str]:
    """Merge positional domains and ``--domains`` values (repeatable; comma- or space-separated).

    Returns normalised, de-duplicated domains in input order, or the default targets when none were given.
    Raises ``ValueError`` naming the first entry that is not a public domain.
    """
    raw: list[str] = []
    for value in [*(option_values or []), *(positional or [])]:
        raw.extend(part for part in value.replace(",", " ").split() if part)
    if not raw:
        raw = list(DEFAULT_DOMAINS)
    return list(dict.fromkeys(normalize_domain(value) for value in raw))


def describe_settings_error(exc: ValidationError) -> str:
    """One line naming each bad setting by its env-var name; the offending values are never echoed (secrets)."""
    problems = []
    for error in exc.errors(include_url=False, include_context=False, include_input=False):
        name = ".".join(str(part) for part in error["loc"]).upper() or "settings"
        problems.append(f"{name}: {error['msg']}")
    return "; ".join(problems)


def write_outputs(
    console: Console, output: Path, csv_path: Path | None, batch: BatchRunOutput, checkpoint: Path
) -> BatchRunOutput:
    """Write the JSON (re-validated from disk) and the optional CSV, then drop the checkpoint.

    A locked output file (e.g. the CSV is open in Excel) exits with code 1 and keeps the checkpoint.
    """
    try:
        write_json(output, batch)
        validated = validate_json_file(output)
        if csv_path is not None:
            write_csv(csv_path, batch.results)
    except OutputWriteError as exc:
        console.print(
            f"[bold red]Could not write the results:[/bold red] {escape(str(exc))}. "
            f"The finished records are still in {escape(str(checkpoint))}.",
            soft_wrap=True,
        )
        raise typer.Exit(code=1) from exc
    checkpoint.unlink(missing_ok=True)
    return validated


def show_version(value: bool) -> None:
    if value:
        typer.echo(f"lead_enricher {__version__}")
        raise typer.Exit()


def build_client(settings: Settings) -> LLMClient:
    if settings.resolve_provider() == "gemini":
        gemini_key = settings.gemini_api_key.get_secret_value().strip() if settings.gemini_api_key else ""
        return GeminiClient(
            gemini_key,
            timeout_s=settings.api_request_timeout_s,
            max_retries=settings.api_max_retries,
        )
    api_key = settings.anthropic_api_key.get_secret_value().strip() if settings.anthropic_api_key else None
    auth_token = settings.anthropic_auth_token.get_secret_value().strip() if settings.anthropic_auth_token else None
    return AsyncAnthropic(
        api_key=api_key or None,
        auth_token=auth_token or None,
        max_retries=settings.api_max_retries,
        timeout=settings.api_request_timeout_s,
    )


async def run_pipeline(
    domains: list[str],
    settings: Settings,
    reporter: RunReporter,
    *,
    high_precision: bool,
    on_report: ReportCallback | None = None,
) -> list[EnrichedDomainReport]:
    """Launch the browser once, run the batch, and always tear the browser and API client down."""
    client = build_client(settings)
    browser = BrowserManager(settings)
    try:
        await browser.start()
        if not browser.available:
            reporter.notice(
                f"Chromium could not be launched ({browser.launch_error}). Falling back to plain HTTP fetches - "
                "run `python -m playwright install chromium` for full JavaScript rendering."
            )
        search = build_search_client(settings, browser.http_client) if settings.search_enabled else None
        pipeline = LeadEnrichmentPipeline(settings, client, browser, search, reporter, high_precision=high_precision)
        reporter.banner(domains, pipeline.models, search.provider_names if search else [])
        return await pipeline.run_batch(domains, on_report=on_report)
    finally:
        await browser.stop()
        await client.close()


@app.command()
def main(
    targets: Annotated[
        list[str] | None,
        typer.Argument(metavar="DOMAINS", help="Company domains to enrich, e.g. postman.com supabase.com."),
    ] = None,
    domains: Annotated[
        list[str] | None,
        typer.Option("--domains", "-d", help="Domains as a comma/space-separated list; may be repeated."),
    ] = None,
    output: Annotated[Path, typer.Option("--output", "-o", help="Path of the JSON report.")] = Path("output.json"),
    csv_path: Annotated[Path | None, typer.Option("--csv", help="Also export a flat CSV to this path.")] = None,
    high_precision: Annotated[
        bool, typer.Option("--high-precision", help="Run the final extraction on the high-precision model.")
    ] = False,
    provider: Annotated[
        ProviderName | None,
        typer.Option("--provider", "-p", help="LLM backend: auto, anthropic, or gemini."),
    ] = None,
    no_search: Annotated[bool, typer.Option("--no-search", help="Disable the external web-search tool.")] = False,
    concurrency: Annotated[
        int | None, typer.Option("--concurrency", min=1, max=8, help="Domains processed in parallel.")
    ] = None,
    max_steps: Annotated[int | None, typer.Option("--max-steps", min=1, help="Model turns per domain.")] = None,
    max_pages: Annotated[int | None, typer.Option("--max-pages", min=1, help="Pages fetched per domain.")] = None,
    timeout: Annotated[
        float | None, typer.Option("--timeout", min=10.0, help="Research time budget per domain, in seconds.")
    ] = None,
    version: Annotated[
        bool, typer.Option("--version", callback=show_version, is_eager=True, help="Show the version and exit.")
    ] = False,
) -> None:
    """Enrich company domains and write validated lead records to output.json (and optionally CSV)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    console = Console(highlight=False)
    reporter = RunReporter(console)

    try:
        domain_list = parse_domains(targets, domains)
    except ValueError as exc:
        console.print(f"[bold red]Invalid domain:[/bold red] {exc}")
        raise typer.Exit(code=2) from exc

    overrides: dict[str, object] = {"search_enabled": False} if no_search else {}
    for name, value in (
        ("llm_provider", provider),
        ("concurrency", concurrency),
        ("max_steps", max_steps),
        ("max_pages", max_pages),
        ("domain_timeout_s", timeout),
    ):
        if value is not None:
            overrides[name] = value
    try:
        settings = load_settings(**overrides)
    except ValidationError as exc:
        console.print(
            f"[bold red]Invalid configuration[/bold red] (check .env and the environment): "
            f"{escape(describe_settings_error(exc))}",
            soft_wrap=True,
        )
        raise typer.Exit(code=2) from None

    resolved_provider = settings.resolve_provider()
    if not settings.has_credentials_for(resolved_provider):
        if resolved_provider == "gemini":
            console.print(
                "[bold red]No Gemini credentials found.[/bold red] Set GEMINI_API_KEY in .env "
                "(or use --provider anthropic with ANTHROPIC_API_KEY)."
            )
        else:
            console.print(
                "[bold red]No Anthropic credentials found.[/bold red] Copy .env.example to .env and set "
                "ANTHROPIC_API_KEY (or set GEMINI_API_KEY to use Gemini), then re-run."
            )
        raise typer.Exit(code=2)

    if high_precision and settings.effective_model("high_precision") == settings.effective_model("extractor"):
        reporter.notice(
            f"--high-precision uses the same model as the normal extractor ({settings.effective_model('extractor')}); "
            "only the effort level changes. Set HIGH_PRECISION_MODEL / GEMINI_HIGH_PRECISION_MODEL to a stronger model."
        )

    # Every finished domain is appended to a JSON-lines checkpoint, so Ctrl+C or a crash keeps finished work.
    checkpoint = output.with_name(f"{output.name}.partial.jsonl")
    checkpoint.unlink(missing_ok=True)
    started = time.monotonic()
    try:
        reports = asyncio.run(
            run_pipeline(
                domain_list,
                settings,
                reporter,
                high_precision=high_precision,
                on_report=lambda report: append_checkpoint(checkpoint, report),
            )
        )
    except KeyboardInterrupt:
        finished = read_checkpoint(checkpoint)
        if finished:
            interrupted = build_batch_output(
                finished,
                high_precision=high_precision,
                search_enabled=settings.search_enabled,
                wall_clock_s=time.monotonic() - started,
            )
            saved = write_outputs(console, output, csv_path, interrupted, checkpoint)
            console.print(
                f"[yellow]Interrupted.[/yellow] Wrote {len(saved.results)} of {len(domain_list)} finished record(s) "
                f"to {output}."
            )
        else:
            checkpoint.unlink(missing_ok=True)  # may hold a torn line from a write cut off by Ctrl+C
            console.print("[yellow]Interrupted before any domain finished; nothing was written.[/yellow]")
        raise typer.Exit(code=130) from None

    batch = build_batch_output(
        reports,
        high_precision=high_precision,
        search_enabled=settings.search_enabled,
        wall_clock_s=time.monotonic() - started,
    )
    validated = write_outputs(console, output, csv_path, batch, checkpoint)
    written = [f"{output} ({len(validated.results)} record(s) validated against the schema)"]
    if csv_path is not None:
        written.append(str(csv_path))
    reporter.summary(batch, written)

    if all(report.status == "failed" for report in reports):
        raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
