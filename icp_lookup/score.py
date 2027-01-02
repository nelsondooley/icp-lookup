"""Haiku-powered scoring step — turns noisy SERP results into ranked candidates.

Pattern: the SERP query casts a wide net (good recall, mediocre precision).
Each candidate gets passed to Claude Haiku 4.5 with the snippet, and the
model decides if the person currently holds a target title at a target
company. Cheap (~$0.001/lead) and substantially improves the final list.
"""
import asyncio
from datetime import date
import os
import re

import structlog
from pydantic_ai import Agent

from .models import ICP, Lead, LeadScore, ScoredLead

log = structlog.get_logger(__name__)

_SYSTEM_PROMPT = """\
You judge whether a LinkedIn SERP result matches a target Ideal Customer Profile (ICP).

Read the snippet carefully. The snippet is fragmentary text scraped from the
person's LinkedIn profile, often containing past roles, dates, and mentions.

Be strict about CURRENT vs PAST employment:
- Date ranges with an explicit end year that is in the past → past employee
- Date ranges ending with "Present" or "Current" → current employee
- A company name with no role attached (just mentioned in passing) → not a current match
- A title that loosely resembles but does not actually match the target → low confidence
- A different company with a similar name → no, even when the search query named the target company
- An adjacent function is not a title match (for example, Head of Marketing is not Head of Growth)
- The target company appearing only in a description of clients, partners, or
  case studies → not a current match

confidence calibration:
- 0.85-1.00: snippet clearly shows current target title at target company
- 0.55-0.85: probable match but at least one element is uncertain
- 0.30-0.55: weak match (e.g. similar but not exact title, or company unclear)
- 0.00-0.30: clearly past, wrong title, or wrong company

Always return a one-sentence reasoning that names the specific evidence you used.
"""

_scorer: Agent[None, LeadScore] | None = None


def _get_scorer() -> Agent[None, LeadScore]:
    """Create the provider client only when scoring actually needs the model."""
    global _scorer
    if _scorer is None:
        _scorer = Agent(
            os.getenv(
                "ICP_LOOKUP_SCORER_MODEL",
                "openrouter:openai/gpt-4.1-mini",
            ),
            output_type=LeadScore,
            system_prompt=_SYSTEM_PROMPT,
        )
    return _scorer


def _build_prompt(lead: Lead, icp: ICP) -> str:
    """Render a single scoring request. Pure — no I/O. Easy to unit test."""
    icp_lines = [
        f"- Target job titles (any of these): {icp.job_titles}",
    ]
    if icp.company_segment:
        icp_lines.append(f"- Company segment: {icp.company_segment.value}")
    if icp.specific_companies:
        icp_lines.append(f"- Required named companies (must match one): {icp.specific_companies}")
    if icp.industries:
        icp_lines.append(f"- Industries: {icp.industries}")
    if icp.geographies:
        icp_lines.append(f"- Geographies: {icp.geographies}")

    return (
        f"Today's date: {date.today().isoformat()}\n"
        + "Use this date when judging whether 'X - Y' date ranges are current or past.\n\n"
        + "ICP being searched for:\n"
        + "\n".join(icp_lines)
        + "\n\n"
        + "Lead from Google SERP:\n"
        + f"- Name: {lead.name}\n"
        + f"- Title (per Google): {lead.title}\n"
        + f"- Company (per Google): {lead.company or '(not extracted from title)'}\n"
        + f"- Snippet: {lead.snippet or '(no snippet)'}\n"
        + f"- Source query: {lead.source_query or '(unknown)'}\n"
    )


def _mentions_required_company(lead: Lead, icp: ICP) -> bool:
    """Require a named target company in result evidence, not only the query."""
    if not icp.specific_companies:
        return True
    for company in icp.specific_companies:
        target = company.strip().casefold().rstrip(".,")
        observed = (lead.company or "").strip().casefold().rstrip(".,")
        if observed == target:
            return True
        # Accept the company only as a complete evidence phrase. A bare word
        # boundary is insufficient: "Vanta" must not match "Vanta Diagnostics".
        terminator = r"(?=$|\s*$|\s*[-–—|·,;:()\.])"
        relation = rf"(?:\bat\s+|@\s*){re.escape(company)}{terminator}"
        standalone = rf"(?:^|[|·:;,()])\s*{re.escape(company)}{terminator}"
        evidence = " ".join(filter(None, [lead.title, lead.snippet]))
        if lead.name:
            evidence = re.sub(re.escape(lead.name), "", evidence, flags=re.I)
        if re.search(relation, evidence, re.I) or re.search(standalone, evidence, re.I):
            return True
    return False


def _title_matches_target(lead: Lead, icp: ICP) -> bool:
    """Require the SERP headline to name a requested title, not an adjacent role."""
    return any(re.search(rf"(?<![A-Za-z0-9]){re.escape(title)}(?![A-Za-z0-9])", lead.title, re.I) for title in icp.job_titles)


def _has_explicit_current_evidence(lead: Lead) -> bool:
    """Require an explicit currency marker before claiming a current role.

    Search-result headlines and profile summaries can remain indexed long after
    a role changes. Present-tense wording such as ``Title at Company`` is useful
    discovery evidence, but it is not enough to verify current employment.
    """
    evidence = " ".join(filter(None, [lead.title, lead.snippet]))
    markers = (
        r"\b(?:present|current|currently)\b",
        r"\bsince\s+(?:19|20)\d{2}\b",
    )
    return any(re.search(marker, evidence, re.I) for marker in markers)


async def score_lead(lead: Lead, icp: ICP) -> LeadScore:
    """Score a single lead against the ICP. One Haiku call, ~$0.001."""
    if not _mentions_required_company(lead, icp):
        return LeadScore(
            confidence=0.0,
            is_current="no",
            reasoning="The result evidence does not name any required target company.",
        )
    if not _title_matches_target(lead, icp):
        return LeadScore(
            confidence=0.0,
            is_current="no",
            reasoning="The result headline does not match any requested target title.",
        )
    prompt = _build_prompt(lead, icp)
    result = await _get_scorer().run(prompt)
    score = result.output
    if score.is_current == "yes" and not _has_explicit_current_evidence(lead):
        return LeadScore(
            confidence=min(score.confidence, 0.69),
            is_current="unknown",
            reasoning=(
                "The result matches the requested person, title, and company, "
                "but its undated search snippet does not explicitly prove the role is current."
            ),
        )
    return score


async def score_leads(
    leads: list[Lead],
    icp: ICP,
    concurrency: int = 8,
) -> list[ScoredLead]:
    """Score many leads in parallel with bounded concurrency.

    Returns ScoredLead list in the same order as the input. Concurrency
    bound is mostly to be polite to Anthropic's rate limits — Haiku is
    cheap and fast enough that 8 in flight is plenty.
    """
    semaphore = asyncio.Semaphore(concurrency)

    async def _bounded(lead: Lead) -> LeadScore:
        async with semaphore:
            return await score_lead(lead, icp)

    log.info("score_leads.start", lead_count=len(leads))
    scores = await asyncio.gather(*(_bounded(l) for l in leads))
    scored = [ScoredLead(lead=l, score=s) for l, s in zip(leads, scores)]
    log.info(
        "score_leads.done",
        lead_count=len(leads),
        high_confidence=sum(1 for s in scored if s.score.confidence >= 0.7),
        is_current_yes=sum(1 for s in scored if s.score.is_current == "yes"),
    )
    return scored


def partition_scored_leads(
    leads: list[ScoredLead],
    min_confidence: float = 0.7,
) -> tuple[list[ScoredLead], list[ScoredLead]]:
    """Separate usable current matches from inspectable rejected candidates."""
    accepted = [item for item in leads if item.score.is_current == "yes" and item.score.confidence >= min_confidence]
    rejected = [item for item in leads if item not in accepted]
    return accepted, rejected
