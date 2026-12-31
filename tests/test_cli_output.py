"""CLI flags and failure paths, atomic/locked output writers, new CSV columns, and the summary's wall clock."""

from __future__ import annotations

import csv
import io
import re
import sys
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from lead_enricher import __version__, cli, output
from lead_enricher.config import Settings
from lead_enricher.observability.console import RunReporter
from lead_enricher.output import (
    CSV_COLUMNS,
    OutputWriteError,
    build_batch_output,
    report_to_row,
    validate_json_file,
    write_csv,
    write_json,
)
from lead_enricher.schemas import (
    DomainTelemetry,
    EnrichedDomainReport,
    LeadExtractionResult,
    TokenOptimizationMetrics,
)

ENV_EXAMPLE = Path(__file__).resolve().parents[1] / ".env.example"
SECRET = "sk-ant-never-print-me"
MODEL_OVERRIDES = ("NAVIGATOR_MODEL", "EXTRACTOR_MODEL", "HIGH_PRECISION_MODEL", "TRIAGE_MODEL")


def report(domain: str = "acme-corp.com", **telemetry: Any) -> EnrichedDomainReport:
    return EnrichedDomainReport(
        status="success",
        lead=LeadExtractionResult(
            company_name="Acme Corp",
            domain=domain,
            company_overview="Acme builds an API testing platform. It is used by 30,000 engineering teams.",
            target_audience_icp="Platform teams that ship APIs.",
            data_confidence_score=0.9,
            confidence_rationale="All on-site.",
        ),
        optimization_metrics=TokenOptimizationMetrics(),
        telemetry=DomainTelemetry(**telemetry),
    )


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


@pytest.fixture
def cli_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run the CLI in an empty directory (no .env) with a deterministic environment and a dummy key."""
    monkeypatch.chdir(tmp_path)
    for name in (
        "ANTHROPIC_AUTH_TOKEN",
        "GEMINI_API_KEY",
        "LLM_PROVIDER",
        "TAVILY_API_KEY",
        "SERPAPI_API_KEY",
        "SEARCH_ENABLED",
        "MAX_STEPS",
        "MAX_PAGES",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("TOKEN_ESTIMATOR", "heuristic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", SECRET)
    return tmp_path


def fake_pipeline(monkeypatch: pytest.MonkeyPatch, *, finish: int, interrupt: bool = False) -> list[Settings]:
    """Replace ``cli.run_pipeline``: the first ``finish`` domains complete, then Ctrl+C when ``interrupt``."""
    seen: list[Settings] = []

    async def run(domains: list[str], settings: Settings, reporter: RunReporter, **kwargs: Any) -> Any:
        seen.append(settings)
        reports = [report(domain) for domain in domains[:finish]]
        for done in reports:
            kwargs["on_report"](done)
        if interrupt:
            raise KeyboardInterrupt
        return reports

    monkeypatch.setattr(cli, "run_pipeline", run)
    return seen


# --------------------------------------------------------------------------------------
# .env.example
# --------------------------------------------------------------------------------------


def test_env_example_forces_no_model_and_documents_only_real_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    lines = ENV_EXAMPLE.read_text(encoding="utf-8").splitlines()
    assigned = {line.split("=", 1)[0] for line in lines if re.match(r"[A-Z_]+=", line)}

    assert not [line for line in lines if re.match(r"[A-Z_]*_MODEL=claude-", line)]
    for name in MODEL_OVERRIDES:  # still documented, just commented out
        assert any(line.startswith(f"# {name}=claude-") for line in lines)
    assert "LEADER_CONFIRMATION_SEARCHES" in assigned
    assert {name.lower() for name in assigned} <= set(Settings.model_fields)

    for name in (*assigned, *MODEL_OVERRIDES):
        monkeypatch.delenv(name, raising=False)
    loaded = Settings(_env_file=ENV_EXAMPLE)  # a fresh clone's `cp .env.example .env`
    assert not {name.lower() for name in MODEL_OVERRIDES} & loaded.model_fields_set
    assert loaded.leader_confirmation_searches == 2


# --------------------------------------------------------------------------------------
# cli.py
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("env_value", "flags", "expected"),
    [(None, [], True), ("false", [], False), ("true", ["--no-search"], False), (None, ["--no-search"], False)],
    ids=["default", "env_off", "flag_beats_env", "flag_off"],
)
def test_search_is_off_when_the_flag_or_the_environment_says_so(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch, env_value: str | None, flags: list[str], expected: bool
) -> None:
    if env_value is not None:
        monkeypatch.setenv("SEARCH_ENABLED", env_value)
    seen = fake_pipeline(monkeypatch, finish=1)

    result = CliRunner().invoke(cli.app, ["acme-corp.com", *flags])

    assert result.exit_code == 0, result.output
    assert seen[0].search_enabled is expected
    assert validate_json_file(cli_env / "output.json").search_enabled is expected


def test_version_prints_the_package_version_before_settings_load(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MAX_STEPS", "abc")  # would fail if Settings were built

    result = CliRunner().invoke(cli.app, ["--version"])

    assert result.exit_code == 0 and result.output.strip() == f"lead_enricher {__version__}"


def test_help_shows_the_domains_metavar_once_and_the_version_option() -> None:
    result = CliRunner().invoke(cli.app, ["--help"])
    assert result.exit_code == 0
    assert "[DOMAINS]..." in result.output and "[[DOMAINS]" not in result.output
    assert "--version" in result.output


def test_malformed_settings_exit_2_with_one_readable_line(cli_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_STEPS", "abc")
    monkeypatch.setenv("LLM_PROVIDER", "leaky-value-123")
    (cli_env / ".env").write_text("MAX_PAGES=-1\n", encoding="utf-8")

    result = CliRunner().invoke(cli.app, ["acme-corp.com"])

    assert result.exit_code == 2
    assert isinstance(result.exception, SystemExit), "a clean exit, not an uncaught ValidationError"
    [line] = [line for line in result.output.splitlines() if "Invalid configuration" in line]
    assert "MAX_STEPS: Input should be a valid integer" in line
    assert "MAX_PAGES: Input should be greater than 0" in line and "LLM_PROVIDER:" in line
    assert "leaky-value-123" not in result.output and SECRET not in result.output
    assert "Traceback" not in result.output and not (cli_env / "output.json").exists()


def test_ctrl_c_before_any_domain_finished_removes_the_checkpoint(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    checkpoint = cli_env / "out" / "run.json.partial.jsonl"

    async def interrupted(domains: list[str], settings: Settings, reporter: RunReporter, **kwargs: Any) -> Any:
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_text('{"status": "succ', encoding="utf-8")  # Ctrl+C landed mid-append
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "run_pipeline", interrupted)

    result = CliRunner().invoke(cli.app, ["acme-corp.com", "--output", "out/run.json"])

    assert result.exit_code == 130
    assert "nothing was written" in result.output
    assert not checkpoint.exists() and not (cli_env / "out" / "run.json").exists()


def test_ctrl_c_validates_the_json_it_writes_and_writes_the_csv(cli_env: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_pipeline(monkeypatch, finish=1, interrupt=True)
    validated: list[Path] = []

    def validate(path: Path) -> Any:
        validated.append(path)
        return validate_json_file(path)

    monkeypatch.setattr(cli, "validate_json_file", validate)

    result = CliRunner().invoke(cli.app, ["acme-corp.com", "globex.com", "--csv", "run.csv"])

    assert result.exit_code == 130
    assert validated == [Path("output.json")]
    assert "Wrote 1 of 2 finished record(s)" in result.output
    assert [row["domain"] for row in read_rows(cli_env / "run.csv")] == ["acme-corp.com"]
    assert not (cli_env / "output.json.partial.jsonl").exists()


def test_a_locked_csv_is_a_readable_error_and_the_checkpoint_survives(
    cli_env: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_pipeline(monkeypatch, finish=1)
    real_replace = Path.replace

    def replace(self: Path, destination: Path) -> Path:
        if Path(destination).suffix == ".csv":
            raise PermissionError(13, "Access is denied")  # Windows, while Excel has the file open
        return real_replace(self, destination)

    monkeypatch.setattr(Path, "replace", replace)

    result = CliRunner().invoke(cli.app, ["acme-corp.com", "--csv", "output.csv"])

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit) and "Traceback" not in result.output
    assert "Could not write the results" in result.output and "Excel" in result.output
    assert validate_json_file(cli_env / "output.json").totals.domains == 1
    assert (cli_env / "output.json.partial.jsonl").exists(), "finished work is kept until a write succeeds"
    assert sorted(path.name for path in cli_env.iterdir()) == ["output.json", "output.json.partial.jsonl"]


# --------------------------------------------------------------------------------------
# output.py
# --------------------------------------------------------------------------------------


def test_csv_exports_verifier_stripped_values_and_text_resources(tmp_path: Path) -> None:
    record = report(
        verifier_stripped=["=leader: Zed Quill (name does not appear in evidence)", "email: x@acme-corp.com"],
        text_resources_read=1,
    )
    target = tmp_path / "out.csv"

    write_csv(target, [record])

    [row] = read_rows(target)
    assert list(row) == list(CSV_COLUMNS)
    assert row["verifier_stripped"] == "'=leader: Zed Quill (name does not appear in evidence) | email: x@acme-corp.com"
    assert row["text_resources_read"] == "1"
    assert report_to_row(report())["verifier_stripped"] == ""


def test_a_csv_write_that_fails_midway_leaves_the_previous_file_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "output.csv"
    write_csv(target, [report()])
    before = target.read_bytes()
    original = output.report_to_row

    def crash_on_second_row(record: EnrichedDomainReport) -> dict[str, str]:
        if record.lead.domain == "globex.com":
            raise RuntimeError("crash mid-write")
        return original(record)

    monkeypatch.setattr(output, "report_to_row", crash_on_second_row)

    with pytest.raises(RuntimeError, match="crash mid-write"):
        write_csv(target, [report(), report("globex.com")])

    assert target.read_bytes() == before
    assert [path.name for path in tmp_path.iterdir()] == ["output.csv"], "no temp file may be left behind"


WRITERS = {
    "json": lambda path: write_json(path, build_batch_output([report()], high_precision=False, search_enabled=True)),
    "csv": lambda path: write_csv(path, [report()]),
}


@pytest.mark.parametrize("suffix", list(WRITERS))
def test_a_locked_target_raises_a_readable_error_without_tearing_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, suffix: str
) -> None:
    target = tmp_path / f"output.{suffix}"
    target.write_text("previous run", encoding="utf-8")

    def locked(self: Path, destination: Path) -> Path:
        raise PermissionError(13, "Access is denied")

    monkeypatch.setattr(Path, "replace", locked)

    with pytest.raises(OutputWriteError, match=r"permission denied writing .*open in another program \(e\.g\. Excel\)"):
        WRITERS[suffix](target)

    assert target.read_text(encoding="utf-8") == "previous run"
    assert [path.name for path in tmp_path.iterdir()] == [target.name]


@pytest.mark.skipif(sys.platform != "win32", reason="only Windows refuses to replace a file another handle has open")
def test_a_csv_held_open_by_another_handle_is_reported_not_torn(tmp_path: Path) -> None:
    target = tmp_path / "output.csv"
    write_csv(target, [report()])
    before = target.read_bytes()

    with target.open("rb"), pytest.raises(OutputWriteError):
        write_csv(target, [report(), report("globex.com")])

    assert target.read_bytes() == before
    assert [path.name for path in tmp_path.iterdir()] == ["output.csv"]


# --------------------------------------------------------------------------------------
# observability/console.py
# --------------------------------------------------------------------------------------


def test_summary_total_row_shows_the_batch_wall_clock_not_the_domain_sum() -> None:
    reports = [
        report(duration_seconds=10.0, input_tokens=100, estimated_cost_usd=0.01),
        report("globex.com", duration_seconds=12.5, output_tokens=50, estimated_cost_usd=0.02),
    ]
    batch = build_batch_output(reports, high_precision=False, search_enabled=True, wall_clock_s=13.04)
    buffer = io.StringIO()

    RunReporter(Console(file=buffer, width=200)).summary(batch, ["output.json"])

    [total] = [line for line in buffer.getvalue().splitlines() if "TOTAL" in line]
    assert "13.0s" in total and "22.5s" not in total
    assert "150" in total and "$0.0300" in total
    assert "wrote output.json" in buffer.getvalue()
