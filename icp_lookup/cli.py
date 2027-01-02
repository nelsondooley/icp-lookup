"""Typer CLI for personal use.

Three ways to invoke:
  icp-find direct  --title "VP HR" --segment fortune_1000 --companies 25
  icp-find parse   "VPs of HR at Fortune 1000"
  icp-find <command> --score --min-confidence 0.5    # add Haiku scoring + filter

Persistence: every run auto-saves the FULL unfiltered result set to
logs/results/<date>/<time>_<cmd>.json so cost-incurred data is never lost.
--min-confidence affects only what's printed to stdout, not what's persisted.
Override the save location with --save PATH.
"""
import asyncio
import json
from datetime import datetime
from pathlib import Path

import structlog
import typer
from dotenv import load_dotenv

from .find import find_leads_with_provenance
from .models import (
    CompanySegment,
    GtmResearchRequest,
    ICP,
    Lead,
    ProviderRunEvidence,
)

load_dotenv(Path.cwd() / ".env")

structlog.configure(
    processors=[
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.add_log_level,
        structlog.processors.JSONRenderer(),
    ],
)

app = typer.Typer(help="ICP-based lead lookup via Apify Google SERP.")

REPO_ROOT = Path(__file__).parent.parent


def _resolve_save_path(user_path: Path | None, command_label: str) -> Path:
    """Where to persist the full result set.

    --save PATH wins. Otherwise default to logs/results/<date>/<time>_<cmd>.json
    inside the repo so runs are recoverable even when the user forgets the flag.
    """
    if user_path is not None:
        user_path.parent.mkdir(parents=True, exist_ok=True)
        return user_path
    now = datetime.now()
    date_dir = REPO_ROOT / "logs" / "results" / now.strftime("%Y-%m-%d")
    date_dir.mkdir(parents=True, exist_ok=True)
    return date_dir / f"{now.strftime('%H%M%S')}_{command_label}.json"


def _save_results(
    records: list[dict],
    icp: ICP,
    path: Path,
    scored: bool,
    provider_runs: list[ProviderRunEvidence],
) -> None:
    """Write full result set as JSON with an ICP envelope for reproducibility."""
    payload = {
        "saved_at": datetime.now().isoformat(),
        "icp": icp.model_dump(mode="json"),
        "scored": scored,
        "count": len(records),
        "records": records,
        "provider_runs": [run.model_dump(mode="json") for run in provider_runs],
    }
    path.write_text(json.dumps(payload, indent=2, default=str))


def _maybe_score_and_emit(
    leads: list[Lead],
    icp: ICP,
    score: bool,
    min_confidence: float,
    table: bool,
    save: Path | None,
    command_label: str,
    provider_runs: list[ProviderRunEvidence],
) -> None:
    """Score (optional), persist full set, then display (filtered) subset.

    Persistence is unconditional: --min-confidence filters only the stdout
    rendering, never the saved file. Avoids the silent-data-loss footgun
    where a low-confidence-but-still-useful lead vanishes after a chatbot
    consumer applies an aggressive threshold.
    """
    if not score:
        save_path = _resolve_save_path(save, command_label)
        _save_results(
            [l.model_dump() for l in leads],
            icp,
            save_path,
            scored=False,
            provider_runs=provider_runs,
        )
        typer.secho(
            f"# Saved {len(leads)} leads -> {save_path}",
            fg=typer.colors.CYAN, err=True,
        )
        if table:
            _print_lead_table(leads)
        else:
            typer.echo(json.dumps([l.model_dump() for l in leads], indent=2))
        return

    from .score import score_leads  # lazy import

    scored = asyncio.run(score_leads(leads, icp))
    scored.sort(key=lambda s: s.score.confidence, reverse=True)

    # Persist the FULL scored set BEFORE any filter — this is the load-bearing bit.
    save_path = _resolve_save_path(save, command_label)
    _save_results(
        [s.model_dump() for s in scored],
        icp,
        save_path,
        scored=True,
        provider_runs=provider_runs,
    )
    typer.secho(
        f"# Saved {len(scored)} scored leads -> {save_path}",
        fg=typer.colors.CYAN, err=True,
    )

    displayed = [s for s in scored if s.score.confidence >= min_confidence]
    if min_confidence > 0:
        typer.secho(
            f"# Display filter: showing {len(displayed)}/{len(scored)} leads with confidence >= {min_confidence}",
            fg=typer.colors.CYAN, err=True,
        )

    if table:
        _print_scored_table(displayed)
    else:
        typer.echo(json.dumps([s.model_dump() for s in displayed], indent=2))


def _print_lead_table(leads: list[Lead]) -> None:
    typer.echo(f"\n{len(leads)} leads\n")
    typer.echo(f"{'NAME':<25}  {'TITLE':<35}  {'COMPANY':<25}  URL")
    typer.echo("-" * 120)
    for l in leads:
        typer.echo(
            f"{l.name[:25]:<25}  {l.title[:35]:<35}  {l.company[:25]:<25}  {l.linkedin_url}"
        )


def _print_scored_table(scored) -> None:
    typer.echo(f"\n{len(scored)} leads above threshold\n")
    typer.echo(f"{'CONF':>5}  {'CURRENT':<8}  {'NAME':<25}  {'TITLE':<30}  REASONING")
    typer.echo("-" * 120)
    for s in scored:
        typer.echo(
            f"{s.score.confidence:>5.2f}  {s.score.is_current:<8}  "
            f"{s.lead.name[:25]:<25}  {s.lead.title[:30]:<30}  {s.score.reasoning[:60]}"
        )


@app.command()
def direct(
    titles: list[str] = typer.Option(..., "--title", "-t", help="Job title (repeatable)"),
    segment: CompanySegment | None = typer.Option(None, "--segment", "-s"),
    company_limit: int = typer.Option(25, "--companies", help="How many companies to query"),
    results_per_query: int = typer.Option(5, "--results"),
    score: bool = typer.Option(False, "--score", help="Run Haiku scoring pass + sort by confidence"),
    min_confidence: float = typer.Option(0.0, "--min-confidence", help="Drop leads below this score IN STDOUT (full set is always persisted)"),
    table: bool = typer.Option(False, "--table", help="Pretty-print as a table instead of JSON"),
    save: Path | None = typer.Option(None, "--save", help="Override save path. Default: logs/results/<date>/<time>_direct.json"),
):
    """Build ICP directly from CLI args. No LLM call for parsing."""
    icp = ICP(job_titles=titles, company_segment=segment)
    leads, provider_runs = find_leads_with_provenance(
        icp, max_results_per_query=results_per_query, company_limit=company_limit
    )
    _maybe_score_and_emit(
        leads, icp, score, min_confidence, table, save, "direct", provider_runs
    )


@app.command()
def parse(
    description: str = typer.Argument(..., help="Natural-language ICP description"),
    company_limit: int = typer.Option(25, "--companies"),
    results_per_query: int = typer.Option(5, "--results"),
    score: bool = typer.Option(False, "--score", help="Run Haiku scoring pass + sort by confidence"),
    min_confidence: float = typer.Option(0.0, "--min-confidence", help="Drop leads below this score IN STDOUT (full set is always persisted)"),
    table: bool = typer.Option(False, "--table", help="Pretty-print as a table instead of JSON"),
    save: Path | None = typer.Option(None, "--save", help="Override save path. Default: logs/results/<date>/<time>_parse.json"),
):
    """Parse natural language → ICP via PydanticAI, then run lookup."""
    from .parse import parse_icp  # lazy import

    icp = asyncio.run(parse_icp(description))
    typer.echo(f"# Parsed ICP:\n{icp.model_dump_json(indent=2)}\n")
    leads, provider_runs = find_leads_with_provenance(
        icp, max_results_per_query=results_per_query, company_limit=company_limit
    )
    _maybe_score_and_emit(
        leads, icp, score, min_confidence, table, save, "parse", provider_runs
    )


@app.command("research")
def research(
    input_path: Path = typer.Option(..., "--input", help="Typed GTM research request JSON"),
    save: Path = typer.Option(..., "--save", help="Destination for the complete result JSON"),
):
    """Run deterministic collection plus typed GTM evidence interpretation."""
    from .gtm import research_gtm

    request = GtmResearchRequest.model_validate_json(input_path.read_text())
    result = asyncio.run(research_gtm(request))
    save.parent.mkdir(parents=True, exist_ok=True)
    save.write_text(result.model_dump_json(indent=2))
    typer.echo(result.model_dump_json(indent=2))


if __name__ == "__main__":
    app()
