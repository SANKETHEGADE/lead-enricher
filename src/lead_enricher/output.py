"""Writers for ``output.json`` / ``output.csv``, the per-domain checkpoint, and post-write schema validation."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from lead_enricher.config import PRICING_SNAPSHOT
from lead_enricher.schemas import BatchRunOutput, BatchTotals, EnrichedDomainReport

CSV_COLUMNS = (
    "domain",
    "status",
    "company_name",
    "company_overview",
    "target_audience_icp",
    "icp_segments",
    "emails",
    "contact_form_urls",
    "social_channels",
    "phones",
    "key_leadership",
    "leader_sources",
    "data_confidence_score",
    "confidence_rationale",
    "missing_fields",
    "sources_used",
    "unverified_claims",
    "verifier_stripped",
    "pages_visited",
    "text_resources_read",
    "search_queries_run",
    "steps_taken",
    "input_tokens",
    "output_tokens",
    "cache_read_tokens",
    "estimated_cost_usd",
    "duration_seconds",
    "reduction_pct",
    "errors_or_warnings",
)
_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def build_batch_output(
    reports: list[EnrichedDomainReport],
    *,
    high_precision: bool,
    search_enabled: bool,
    wall_clock_s: float | None = None,
) -> BatchRunOutput:
    """Assemble the batch document. ``duration_seconds`` is the wall clock when given (it differs from the
    per-domain sum, ``domain_seconds_total``, whenever domains run concurrently)."""
    domain_seconds = round(sum(report.telemetry.duration_seconds for report in reports), 2)
    totals = BatchTotals(
        domains=len(reports),
        succeeded=sum(report.status == "success" for report in reports),
        partial=sum(report.status == "partial_success" for report in reports),
        failed=sum(report.status == "failed" for report in reports),
        input_tokens=sum(report.telemetry.input_tokens for report in reports),
        output_tokens=sum(report.telemetry.output_tokens for report in reports),
        cache_read_tokens=sum(report.telemetry.cache_read_tokens for report in reports),
        cache_creation_tokens=sum(report.telemetry.cache_creation_tokens for report in reports),
        search_queries_run=sum(report.telemetry.search_queries_run for report in reports),
        estimated_cost_usd=round(sum(report.telemetry.estimated_cost_usd for report in reports), 6),
        duration_seconds=round(wall_clock_s, 2) if wall_clock_s is not None else domain_seconds,
        domain_seconds_total=domain_seconds,
    )
    return BatchRunOutput(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        pricing_snapshot=PRICING_SNAPSHOT,
        high_precision=high_precision,
        search_enabled=search_enabled,
        totals=totals,
        results=reports,
    )


class OutputWriteError(PermissionError):
    """An output file could not be replaced - on Windows usually because it is open in another program."""


def _write_atomically(path: Path, write: Callable[[Path], object]) -> None:
    """Write via a temp file in the same directory + replace, so a crash or a locked target never leaves a torn
    file. The temp file is always removed; ``PermissionError`` becomes :class:`OutputWriteError`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        write(temporary)
        temporary.replace(path)
    except PermissionError as exc:
        raise OutputWriteError(
            f"permission denied writing {path} - close it if it is open in another program (e.g. Excel) and re-run"
        ) from exc
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass


def write_json(path: Path, output: BatchRunOutput) -> None:
    """Write ``output.json`` atomically; raises :class:`OutputWriteError` when the target is locked."""
    _write_atomically(path, lambda target: target.write_text(output.model_dump_json(indent=2) + "\n", encoding="utf-8"))


def append_checkpoint(path: Path, report: EnrichedDomainReport) -> None:
    """Append one finished domain to a JSON-lines checkpoint, so a crash or Ctrl+C loses no finished work."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(report.model_dump_json() + "\n")


def read_checkpoint(path: Path) -> list[EnrichedDomainReport]:
    """Reports from a checkpoint file; a truncated last line (crash mid-write) is ignored."""
    if not path.exists():
        return []
    reports: list[EnrichedDomainReport] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            reports.append(EnrichedDomainReport.model_validate(json.loads(line)))
        except ValueError:
            continue
    return reports


def validate_json_file(path: Path) -> BatchRunOutput:
    """Re-read the file from disk and validate every record against the Pydantic schema."""
    return BatchRunOutput.model_validate_json(path.read_text(encoding="utf-8"))


def _safe_cell(value: object) -> str:
    """Neutralise spreadsheet formula injection: scraped text must never execute when the CSV is opened."""
    text = " ".join(str(value).split())
    return f"'{text}" if text.startswith(_FORMULA_PREFIXES) else text


def report_to_row(report: EnrichedDomainReport) -> dict[str, str]:
    lead = report.lead
    telemetry = report.telemetry
    leadership = " | ".join(
        f"{leader.name} ({leader.role})"
        + (f" <{leader.linkedin_url}>" if leader.linkedin_url else "")
        + f" [{leader.source_type}]"
        for leader in lead.key_leadership
    )
    row: dict[str, object] = {
        "domain": lead.domain,
        "status": report.status,
        "company_name": lead.company_name,
        "company_overview": lead.company_overview,
        "target_audience_icp": lead.target_audience_icp,
        "icp_segments": "; ".join(lead.icp_segments),
        "emails": "; ".join(f"{entry.email} ({entry.category})" for entry in lead.contact_points.emails),
        "contact_form_urls": "; ".join(lead.contact_points.contact_form_urls),
        "social_channels": "; ".join(f"{name}: {url}" for name, url in lead.contact_points.social_channels.items()),
        "phones": "; ".join(lead.contact_points.phones),
        "key_leadership": leadership,
        "leader_sources": " | ".join(f"{leader.name}: {leader.source_url}" for leader in lead.key_leadership),
        "data_confidence_score": f"{lead.data_confidence_score:.2f}",
        "confidence_rationale": lead.confidence_rationale,
        "missing_fields": "; ".join(lead.missing_fields),
        "sources_used": " | ".join(f"{source.url} [{source.source_type}]" for source in lead.sources_used),
        "unverified_claims": "; ".join(telemetry.unverified_claims),
        "verifier_stripped": " | ".join(telemetry.verifier_stripped),
        "pages_visited": telemetry.pages_visited,
        "text_resources_read": telemetry.text_resources_read,
        "search_queries_run": telemetry.search_queries_run,
        "steps_taken": telemetry.steps_taken,
        "input_tokens": telemetry.input_tokens,
        "output_tokens": telemetry.output_tokens,
        "cache_read_tokens": telemetry.cache_read_tokens,
        "estimated_cost_usd": f"{telemetry.estimated_cost_usd:.6f}",
        "duration_seconds": f"{telemetry.duration_seconds:.2f}",
        "reduction_pct": f"{report.optimization_metrics.reduction_pct:.1f}",
        "errors_or_warnings": " | ".join(telemetry.errors_or_warnings),
    }
    return {column: _safe_cell(row[column]) for column in CSV_COLUMNS}


def write_csv(path: Path, reports: list[EnrichedDomainReport]) -> None:
    """Write the flat CSV atomically; raises :class:`OutputWriteError` when the target is locked (open in Excel)."""

    def write(target: Path) -> None:
        with target.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(CSV_COLUMNS), quoting=csv.QUOTE_ALL)
            writer.writeheader()
            for report in reports:
                writer.writerow(report_to_row(report))

    _write_atomically(path, write)
