"""Public entry point — find_leads(icp) → list[Lead].

Composes queries.build_queries() + serp.run_serp() + result parsing.
"""
import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import structlog

from .models import ICP, CompanySegment, Lead, ProviderRunEvidence
from .queries import build_queries
from .serp import run_serp_with_provenance

log = structlog.get_logger(__name__)

DATA_DIR = Path(__file__).parent.parent / "data"
LOG_PATH = Path(__file__).parent.parent / "logs" / "runs.jsonl"


def find_leads(
    icp: ICP,
    max_results_per_query: int = 10,
    company_limit: int | None = 50,
) -> list[Lead]:
    """Find LinkedIn profiles matching the ICP via Google SERP.

    Args:
        icp: Validated ICP. Construct directly or via parse_icp().
        max_results_per_query: How many SERP hits to ask for per query.
            Default 10 = Apify Google SERP page 1.
        company_limit: Cap on companies to query when resolving a segment.
            Apify cost scales linearly with query count, so default is 50.
            Ignored when ICP.specific_companies is set (those are queried as-is).

    Returns:
        Deduplicated list of Lead objects.
    """
    leads, _provider_runs = find_leads_with_provenance(
        icp,
        max_results_per_query=max_results_per_query,
        company_limit=company_limit,
    )
    return leads


def find_leads_with_provenance(
    icp: ICP,
    max_results_per_query: int = 10,
    company_limit: int | None = 50,
) -> tuple[list[Lead], list[ProviderRunEvidence]]:
    """Find leads and retain immutable references to external provider runs."""
    companies = _resolve_companies(icp, limit=company_limit)
    queries = build_queries(icp, companies=companies)

    log.info(
        "find_leads.start",
        title_count=len(icp.job_titles),
        company_count=len(companies) if companies else 0,
        query_count=len(queries),
    )

    serp_result = run_serp_with_provenance(
        queries, max_results_per_query=max_results_per_query
    )
    leads = _parse_serp_items(serp_result.items)
    leads = _dedupe(leads)

    _log_run(icp, queries, leads)
    log.info("find_leads.done", lead_count=len(leads))
    return leads, [serp_result.provider_run]


def _resolve_companies(icp: ICP, limit: int | None) -> list[str] | None:
    """Resolution order:
    1. ICP.specific_companies (user-named) wins if present.
    2. Fortune 1000 segment → CSV lookup.
    3. Other segments fall through to broader (no-company) SERP queries.
    """
    if icp.specific_companies:
        return icp.specific_companies

    if icp.company_segment != CompanySegment.fortune_1000:
        return None

    csv_path = DATA_DIR / "fortune_1000_2024.csv"
    if not csv_path.exists():
        log.warning("fortune_1000.csv_missing", path=str(csv_path))
        return None
    companies: list[str] = []
    with csv_path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = (row.get("Company") or "").strip()
            if name:
                companies.append(name)
            if limit and len(companies) >= limit:
                break
    return companies


def _parse_serp_items(items: list[dict[str, Any]]) -> list[Lead]:
    """Apify SERP returns one item per query, with .organicResults inside."""
    leads: list[Lead] = []
    for item in items:
        source_query = item.get("searchQuery", {}).get("term")
        for result in item.get("organicResults", []):
            url = result.get("url", "")
            if "linkedin.com/in" not in url:
                continue
            title_field = result.get("title", "")
            # LinkedIn SERP titles look like "Jane Doe - VP HR - Acme | LinkedIn"
            name, title, company = _split_linkedin_title(title_field)
            leads.append(
                Lead(
                    name=name,
                    title=title,
                    company=company,
                    linkedin_url=url,
                    snippet=result.get("description"),
                    source_query=source_query,
                )
            )
    return leads


_TITLE_AT_COMPANY = re.compile(r"^(.*?)\s+at\s+(.+)$")


def _split_linkedin_title(s: str) -> tuple[str, str, str]:
    """Split a LinkedIn SERP title into (name, title, company).

    Common formats observed:
      - "Jane Doe - VP HR - Acme | LinkedIn"           → 3-part split
      - "Jane Doe - VP of HR at Acme | LinkedIn"       → "at" extraction
      - "Jane Doe - Vice President, Human Resources"   → no company in title
    Falls back to putting everything in `name` if the format is unexpected.
    """
    s = s.split("|")[0].strip()  # drop the "| LinkedIn" tail
    parts = [p.strip() for p in s.split(" - ")]

    if len(parts) >= 2:
        # Prefer the semantic "Title at Company" boundary even when LinkedIn
        # appends a promotional suffix such as "- we're hiring!". Treating the
        # final suffix as the company silently corrupts otherwise good leads.
        m = _TITLE_AT_COMPANY.match(parts[1])
        if m:
            return parts[0], m.group(1).strip(), m.group(2).strip()

    if len(parts) >= 3:
        # "Name - Title - Company" — assume last part is company
        return parts[0], parts[1], " - ".join(parts[2:])

    if len(parts) == 2:
        name, rest = parts
        # Try "Title at Company" pattern in the second segment
        m = _TITLE_AT_COMPANY.match(rest)
        if m:
            return name, m.group(1).strip(), m.group(2).strip()
        return name, rest, ""

    return s, "", ""


def _dedupe(leads: list[Lead]) -> list[Lead]:
    seen: set[str] = set()
    out: list[Lead] = []
    for lead in leads:
        if lead.linkedin_url in seen:
            continue
        seen.add(lead.linkedin_url)
        out.append(lead)
    return out


def _log_run(icp: ICP, queries: list[str], leads: list[Lead]) -> None:
    """Append a run record to logs/runs.jsonl. Never raises."""
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "icp": icp.model_dump(mode="json"),
            "query_count": len(queries),
            "lead_count": len(leads),
        }
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception as e:
        log.warning("run_log.failed", error=str(e))
