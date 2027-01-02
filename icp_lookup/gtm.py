"""Deterministic collection plus typed interpretation for one-session GTM research."""

from __future__ import annotations

import asyncio
import json
import os
import re
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlparse

import structlog
from pydantic_ai import Agent

from .find import _dedupe, _parse_serp_items
from .models import (
    CompanyClassification,
    CompanySignal,
    GtmResearchRequest,
    GtmResearchResult,
    ICP,
    PersonClassification,
    PublicEvidence,
    RankedCompany,
    VerifiedPerson,
)
from .queries import build_queries
from .score import score_lead
from .serp import run_serp_with_provenance

log = structlog.get_logger(__name__)

_CLASSIFIER_PROMPT = """\
You classify already-collected public search evidence for a GTM research request.
You do not search the web and you must not add facts or URLs that are absent from the evidence.

Rules:
- Return every plausible eligible account supported by the supplied evidence, up to 12;
  deterministic code will rank and limit the final list.
- Return fewer accounts instead of stretching weak evidence.
- `signals[].type` must exactly copy one requested buying-signal label.
- Every signal URL must exactly match one supplied evidence URL.
- The company name must appear in the selected evidence title or snippet.
- Stable filters such as territory, industry, size, and B2B status are eligibility requirements, not buying signals.
- Apply every exclusion. If evidence is insufficient, mark the account ineligible.
- `event_date` must be YYYY-MM-DD only when the evidence supplies it; otherwise null.
- Suggest one to three decision-maker titles likely to own the initiative. For a hiring
  signal, suggest the hiring leader, not the open role itself. Do not invent employee names.
- Record uncertainty in assumptions or global_unknowns.
"""

_classifier: Agent[None, CompanyClassification] | None = None
_person_classifier: Agent[None, PersonClassification] | None = None


def _get_classifier() -> Agent[None, CompanyClassification]:
    global _classifier
    if _classifier is None:
        _classifier = Agent(
            os.getenv(
                "ICP_LOOKUP_CLASSIFIER_MODEL",
                "openrouter:openai/gpt-4.1-mini",
            ),
            output_type=CompanyClassification,
            system_prompt=_CLASSIFIER_PROMPT,
        )
    return _classifier


def _get_person_classifier() -> Agent[None, PersonClassification]:
    global _person_classifier
    if _person_classifier is None:
        _person_classifier = Agent(
            os.getenv(
                "ICP_LOOKUP_CLASSIFIER_MODEL",
                "openrouter:openai/gpt-4.1-mini",
            ),
            output_type=PersonClassification,
            system_prompt="""\
Extract current decision makers only from the supplied public evidence.
Do not search, infer a name, or add a URL. Every company, full name, title, and
source URL must appear in one supplied evidence record. Prefer company-owned
announcements and profiles. Mark is_current false when current employment is not explicit.
Return fewer people rather than a weak match.
""",
        )
    return _person_classifier


def build_company_queries(request: GtmResearchRequest, today: date | None = None) -> list[str]:
    """Build one reproducible public-search query per requested current signal."""
    current = today or date.today()
    after = current - timedelta(days=request.lookback_days)
    territory = f'"{" ".join(request.territory.split())}"'
    queries: list[str] = []
    for signal in request.buying_signals:
        normalized = " ".join(signal.split())
        signal_lower = normalized.casefold()
        if "gtm engineer" in signal_lower or "go-to-market engineer" in signal_lower:
            queries.append(
                '("GTM Engineer" OR "Go To Market Engineer" OR "Go-to-Market Engineer") '
                f'(jobs OR careers) {territory} after:{after.isoformat()}'
            )
            queries.append(
                '("GTM Engineer" OR "Go To Market Engineer" OR "Go-to-Market Engineer") '
                '(site:jobs.ashbyhq.com OR site:job-boards.greenhouse.io OR site:jobs.lever.co) '
                f'{territory}'
            )
        else:
            queries.append(f'{normalized} {territory} after:{after.isoformat()}')
    return queries


def parse_public_evidence(items: list[dict[str, object]]) -> list[PublicEvidence]:
    """Project raw Apify SERP payloads into a small inspectable evidence set."""
    evidence: list[PublicEvidence] = []
    seen: set[str] = set()
    for item in items:
        search_query = item.get("searchQuery")
        query = str(search_query.get("term", "")) if isinstance(search_query, dict) else ""
        organic = item.get("organicResults")
        if not isinstance(organic, list):
            continue
        for result in organic:
            if not isinstance(result, dict):
                continue
            url = str(result.get("url", "")).strip()
            parsed = urlparse(url)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc or url in seen:
                continue
            seen.add(url)
            evidence.append(
                PublicEvidence(
                    query=query,
                    title=str(result.get("title", "")).strip(),
                    url=url,
                    snippet=str(result.get("description", "")).strip() or None,
                )
            )
    return evidence


def _classification_prompt(
    request: GtmResearchRequest, evidence: list[PublicEvidence]
) -> str:
    payload = {
        "today": date.today().isoformat(),
        "request": request.model_dump(mode="json"),
        "evidence": [item.model_dump(mode="json") for item in evidence],
    }
    return json.dumps(payload, indent=2)


def _normalized(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _contains_phrase(text: str, phrase: str) -> bool:
    return f" {_normalized(phrase)} " in f" {_normalized(text)} "


def _date_is_supported(event_date: str, source: PublicEvidence) -> bool:
    """Accept a model-extracted date only when the collected source text states it."""
    try:
        parsed = date.fromisoformat(event_date)
    except ValueError:
        return False
    source_text = f"{source.title} {source.snippet or ''}".casefold()
    month = parsed.strftime("%B").casefold()
    short_month = parsed.strftime("%b").casefold()
    candidates = {
        parsed.isoformat(),
        f"{month} {parsed.day}, {parsed.year}",
        f"{short_month} {parsed.day}, {parsed.year}",
        f"{parsed.day} {month} {parsed.year}",
        f"{parsed.day} {short_month} {parsed.year}",
    }
    return any(candidate in source_text for candidate in candidates)


def _domain_from_company_source(company: str, signals: list[CompanySignal]) -> str | None:
    """Recover a domain only when the evidence URL is visibly company-owned."""
    company_token = _normalized(company).replace(" ", "")
    for signal in signals:
        host = (urlparse(signal.source_url).hostname or "").lower()
        if host.startswith("www."):
            host = host[4:]
        first_label = _normalized(host.split(".", 1)[0]).replace(" ", "")
        if company_token and company_token in first_label:
            return host
    return None


def _domain_matches_company(company: str, domain: str) -> bool:
    company_token = _normalized(company).replace(" ", "")
    domain_token = _normalized(domain).replace(" ", "")
    return bool(company_token and company_token in domain_token)


def _decision_maker_roles(account: RankedCompany) -> list[str]:
    """Use stable hiring-owner titles for the GTM-engineer hiring signal."""
    signal_text = " ".join(signal.type for signal in account.signals).casefold()
    if "hiring" in signal_text and "gtm engineer" in signal_text:
        return [
            "Chief Revenue Officer",
            "VP Revenue Operations",
            "Head of Revenue Operations",
        ]
    return account.roles_to_find[:3]


def validate_people_from_evidence(
    classified: PersonClassification,
    accounts: list[RankedCompany],
    evidence: list[PublicEvidence],
) -> list[VerifiedPerson]:
    """Accept only current people whose name, title, company, and URL were collected."""
    evidence_by_url = {item.url: item for item in evidence}
    account_names = {account.company.casefold(): account.company for account in accounts}
    verified: list[VerifiedPerson] = []
    seen_people: set[tuple[str, str]] = set()
    for person in classified.people:
        source = evidence_by_url.get(person.source_url)
        company = account_names.get(person.company.casefold())
        if source is None or company is None or not person.is_current:
            continue
        source_text = _normalized(f"{source.title} {source.snippet or ''}")
        if not all(_contains_phrase(source_text, value) for value in (company, person.name, person.title)):
            continue
        key = (company.casefold(), person.name.casefold())
        if key in seen_people:
            continue
        seen_people.add(key)
        host = (urlparse(source.url).hostname or "").lower()
        confidence = 0.95 if _domain_matches_company(company, host) else 0.85
        verified.append(
            VerifiedPerson(
                company=company,
                name=person.name.strip(),
                title=person.title.strip(),
                linkedin_url=source.url if "linkedin.com/in/" in source.url else None,
                source_url=source.url,
                confidence=confidence,
                evidence=person.evidence.strip(),
                source_query=source.query,
            )
        )
    verified.sort(key=lambda item: (-item.confidence, item.company.casefold(), item.name.casefold()))
    return verified


def validate_and_rank_accounts(
    classification: CompanyClassification,
    request: GtmResearchRequest,
    evidence: list[PublicEvidence],
    today: date | None = None,
) -> tuple[list[RankedCompany], list[dict[str, str]]]:
    """Fail closed on invented sources and rank accepted accounts deterministically."""
    current = today or date.today()
    cutoff = current - timedelta(days=request.lookback_days)
    evidence_by_url = {item.url: item for item in evidence}
    requested = {signal.casefold(): signal for signal in request.buying_signals}
    accepted: list[RankedCompany] = []
    rejected: list[dict[str, str]] = []
    seen_domains: set[str] = set()
    for account in classification.accounts:
        reason = account.exclusion_reason or "Excluded by the requested criteria"
        if not account.eligible:
            rejected.append({"company": account.company, "reason": reason})
            continue
        valid_signals: list[CompanySignal] = []
        for signal in account.signals:
            source = evidence_by_url.get(signal.source_url)
            requested_label = requested.get(signal.type.casefold())
            if source is None or requested_label is None:
                continue
            source_text = _normalized(f"{source.title} {source.snippet or ''}")
            if not _contains_phrase(source_text, account.company):
                continue
            event_date = signal.event_date
            if event_date and (
                not _date_is_supported(event_date, source)
                or date.fromisoformat(event_date) > current
            ):
                event_date = None
            valid_signals.append(
                signal.model_copy(update={"type": requested_label, "event_date": event_date})
            )
        if not valid_signals:
            rejected.append({"company": account.company, "reason": "No requested signal with collected source evidence"})
            continue
        domain = account.domain.strip().lower().removeprefix("https://").removeprefix("http://").strip("/")
        if not domain or "." not in domain or not _domain_matches_company(account.company, domain):
            domain = _domain_from_company_source(account.company, valid_signals) or ""
        if not domain or domain in seen_domains:
            rejected.append({"company": account.company, "reason": "Missing or duplicate company domain"})
            continue
        matched = {signal.type.casefold() for signal in valid_signals}
        coverage = round(75 * len(matched) / len(requested))
        recent = 25 if any(
            signal.event_date
            and cutoff <= date.fromisoformat(signal.event_date) <= current
            for signal in valid_signals
        ) else 0
        ranked = RankedCompany(
            rank=0,
            score=coverage + recent,
            company=account.company.strip(),
            domain=domain,
            summary=account.summary.strip(),
            signals=valid_signals,
            roles_to_find=account.roles_to_find[:3],
            assumptions=account.assumptions,
        )
        ranked.roles_to_find = _decision_maker_roles(ranked)
        accepted.append(ranked)
        seen_domains.add(domain)
    accepted.sort(key=lambda item: (-item.score, item.company.casefold()))
    accepted = accepted[: request.max_accounts]
    for index, account in enumerate(accepted, start=1):
        account.rank = index
    return accepted, rejected


async def find_verified_people(
    accounts: list[RankedCompany],
    results_per_query: int,
    min_confidence: float = 0.7,
) -> tuple[list[VerifiedPerson], int, list]:
    """Compose the existing deterministic person-query and scoring pipeline."""
    query_targets: dict[str, tuple[str, str]] = {}
    queries: list[str] = []
    for account in accounts:
        for role in _decision_maker_roles(account):
            icp = ICP(job_titles=[role], specific_companies=[account.company])
            query = build_queries(icp, companies=[account.company])[0]
            queries.append(query)
            query_targets[query] = (account.company, role)
    if not queries:
        return [], 0, []
    provider_result = run_serp_with_provenance(queries, results_per_query)
    leads = _dedupe(_parse_serp_items(provider_result.items))
    semaphore = asyncio.Semaphore(8)

    async def score_for_target(lead):
        company, role = query_targets.get(lead.source_query or "", ("", ""))
        if not company:
            return lead, None, ""
        async with semaphore:
            score = await score_lead(
                lead, ICP(job_titles=[role], specific_companies=[company])
            )
        return lead, score, company

    scored = await asyncio.gather(*(score_for_target(lead) for lead in leads))
    people: list[VerifiedPerson] = []
    for lead, score, company in scored:
        if (
            score is None
            or score.is_current != "yes"
            or score.confidence < min_confidence
            or not all((lead.name, lead.title, lead.linkedin_url, company))
        ):
            continue
        people.append(
            VerifiedPerson(
                company=company,
                name=lead.name,
                title=lead.title,
                linkedin_url=lead.linkedin_url,
                source_url=lead.linkedin_url,
                confidence=score.confidence,
                evidence=score.reasoning,
                source_query=lead.source_query,
            )
        )
    people.sort(key=lambda item: (-item.confidence, item.company.casefold(), item.name.casefold()))
    provider_runs = [provider_result.provider_run]
    if people:
        return people, len(leads) - len(people), provider_runs

    # LinkedIn snippets are sometimes too sparse to prove current employment.
    # Fall back to general public evidence, including official company announcements.
    evidence_queries: list[str] = []
    for account in accounts:
        for role in _decision_maker_roles(account):
            evidence_queries.append(f'"{role}" "{account.company}"')
    public_run = run_serp_with_provenance(evidence_queries, results_per_query)
    provider_runs.append(public_run.provider_run)
    public_evidence = parse_public_evidence(public_run.items)
    if not public_evidence:
        return [], len(leads), provider_runs
    classified = (
        await _get_person_classifier().run(
            json.dumps(
                {
                    "accounts": [account.model_dump(mode="json") for account in accounts],
                    "evidence": [item.model_dump(mode="json") for item in public_evidence],
                },
                indent=2,
            )
        )
    ).output
    verified = validate_people_from_evidence(classified, accounts, public_evidence)
    return verified, len(leads) + len(classified.people) - len(verified), provider_runs


async def research_gtm(request: GtmResearchRequest) -> GtmResearchResult:
    """Run the bounded pipeline: collect, classify, validate, rank, then find people."""
    queries = build_company_queries(request)
    log.info("gtm_research.collect.start", query_count=len(queries))
    company_run = run_serp_with_provenance(queries, request.results_per_query)
    evidence = parse_public_evidence(company_run.items)
    if not evidence:
        return GtmResearchResult(
            title=request.title,
            retrieved_at=datetime.now(timezone.utc).isoformat(),
            request=request,
            accounts=[],
            verified_people=[],
            evidence=[],
            global_unknowns=["No public search evidence was returned."],
            provider_runs=[company_run.provider_run],
        )
    classification = (
        await _get_classifier().run(_classification_prompt(request, evidence))
    ).output
    accounts, rejected = validate_and_rank_accounts(classification, request, evidence)
    people, rejected_people_count, people_runs = await find_verified_people(
        accounts, request.results_per_query
    )
    return GtmResearchResult(
        title=request.title,
        retrieved_at=datetime.now(timezone.utc).isoformat(),
        request=request,
        accounts=accounts,
        verified_people=people,
        evidence=evidence,
        rejected_accounts=rejected,
        rejected_people_count=rejected_people_count,
        global_unknowns=classification.global_unknowns,
        provider_runs=[company_run.provider_run, *people_runs],
    )
