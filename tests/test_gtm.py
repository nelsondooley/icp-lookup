from datetime import date

from icp_lookup.gtm import (
    _decision_maker_roles,
    build_company_queries,
    parse_public_evidence,
    validate_people_from_evidence,
    validate_and_rank_accounts,
)
from icp_lookup.models import (
    CompanyCandidate,
    CompanyClassification,
    CompanySignal,
    GtmResearchRequest,
    PublicEvidence,
    PersonCandidate,
    PersonClassification,
    RankedCompany,
)


def request() -> GtmResearchRequest:
    return GtmResearchRequest(
        title="Enterprise expansion",
        ideal_customer_profile="US B2B software companies selling to enterprise customers",
        territory="United States",
        buying_signals=["currently hiring a GTM Engineer"],
        exclusions=["staffing firms"],
        max_accounts=3,
        results_per_query=3,
        lookback_days=365,
    )


def test_company_queries_are_reproducible_and_bounded():
    assert build_company_queries(request(), date(2026, 8, 29)) == [
        '("GTM Engineer" OR "Go To Market Engineer" OR "Go-to-Market Engineer") '
        '(jobs OR careers) "United States" after:2025-08-29',
        '("GTM Engineer" OR "Go To Market Engineer" OR "Go-to-Market Engineer") '
        '(site:jobs.ashbyhq.com OR site:job-boards.greenhouse.io OR site:jobs.lever.co) '
        '"United States"',
    ]


def test_public_evidence_keeps_query_and_deduplicates_urls():
    items = [
        {
            "searchQuery": {"term": "distinctive query"},
            "organicResults": [
                {
                    "title": "Acme hires a GTM Engineer",
                    "url": "https://acme.example/jobs/gtm",
                    "description": "Acme has an open GTM Engineer role.",
                },
                {
                    "title": "Duplicate",
                    "url": "https://acme.example/jobs/gtm",
                    "description": "Duplicate result.",
                },
                {"title": "Invalid", "url": "javascript:alert(1)"},
            ],
        }
    ]
    evidence = parse_public_evidence(items)
    assert len(evidence) == 1
    assert evidence[0].query == "distinctive query"
    assert evidence[0].url == "https://acme.example/jobs/gtm"


def test_validation_rejects_invented_sources_and_ranks_valid_evidence():
    evidence = [
        PublicEvidence(
            query="query",
            title="Acme is hiring a GTM Engineer",
            url="https://acme.example/jobs/gtm",
            snippet="Acme posted the role on 2026-08-20.",
        )
    ]
    valid = CompanyCandidate(
        company="Acme",
        domain="acme.example",
        summary="Acme has a current directly supported hiring signal.",
        eligible=True,
        signals=[
            CompanySignal(
                type="currently hiring a GTM Engineer",
                evidence="Acme posted an open GTM Engineer role.",
                event_date="2026-08-20",
                source_url="https://acme.example/jobs/gtm",
            )
        ],
        roles_to_find=["VP Sales"],
    )
    invented = valid.model_copy(
        update={
            "company": "Fakeco",
            "domain": "fake.example",
            "signals": [
                valid.signals[0].model_copy(
                    update={"source_url": "https://invented.example/not-collected"}
                )
            ],
        }
    )
    accounts, rejected = validate_and_rank_accounts(
        CompanyClassification(accounts=[invented, valid]),
        request(),
        evidence,
        date(2026, 8, 29),
    )
    assert [(item.rank, item.company, item.score) for item in accounts] == [
        (1, "Acme", 100)
    ]
    assert rejected == [
        {"company": "Fakeco", "reason": "No requested signal with collected source evidence"}
    ]


def test_validation_requires_company_name_in_collected_evidence():
    evidence = [
        PublicEvidence(
            query="query",
            title="Another company is hiring",
            url="https://news.example/story",
            snippet="No target company is named.",
        )
    ]
    account = CompanyCandidate(
        company="Acme",
        domain="acme.example",
        summary="Claimed match.",
        eligible=True,
        signals=[
            CompanySignal(
                type="currently hiring a GTM Engineer",
                evidence="Claimed evidence.",
                source_url="https://news.example/story",
            )
        ],
        roles_to_find=["VP Sales"],
    )
    accounts, rejected = validate_and_rank_accounts(
        CompanyClassification(accounts=[account]), request(), evidence
    )
    assert accounts == []
    assert rejected[0]["company"] == "Acme"


def test_validation_drops_model_date_not_stated_by_source():
    evidence = [
        PublicEvidence(
            query="query",
            title="Acme is hiring a GTM Engineer",
            url="https://acme.example/jobs/gtm",
            snippet="Acme has a current opening, but the result states no date.",
        )
    ]
    account = CompanyCandidate(
        company="Acme",
        domain="acme.example",
        summary="Current hiring signal.",
        eligible=True,
        signals=[
            CompanySignal(
                type="currently hiring a GTM Engineer",
                evidence="Acme has an open role.",
                event_date="2026-08-20",
                source_url=evidence[0].url,
            )
        ],
        roles_to_find=["VP Revenue Operations"],
    )

    accounts, rejected = validate_and_rank_accounts(
        CompanyClassification(accounts=[account]), request(), evidence, date(2026, 8, 29)
    )

    assert rejected == []
    assert accounts[0].signals[0].event_date is None
    assert accounts[0].score == 75


def test_validation_derives_domain_only_from_company_owned_source():
    evidence = [
        PublicEvidence(
            query="query",
            title="Senior GTM Engineer, Systems Engineering",
            url="https://www.sanity.io/careers/senior-gtm-engineer",
            snippet="Sanity is hiring in the United States.",
        )
    ]
    account = CompanyCandidate(
        company="Sanity",
        domain="",
        summary="Current direct job evidence.",
        eligible=True,
        signals=[
            CompanySignal(
                type="currently hiring a GTM Engineer",
                evidence="Direct careers page.",
                source_url=evidence[0].url,
            )
        ],
        roles_to_find=["VP Revenue Operations"],
    )

    accounts, rejected = validate_and_rank_accounts(
        CompanyClassification(accounts=[account]), request(), evidence
    )

    assert rejected == []
    assert accounts[0].domain == "sanity.io"


def test_hiring_signal_uses_decision_maker_roles_not_open_role():
    account = RankedCompany(
        rank=1,
        score=75,
        company="Together AI",
        domain="together.ai",
        summary="Hiring signal.",
        signals=[
            CompanySignal(
                type="currently hiring a GTM Engineer",
                evidence="Direct job page.",
                source_url="https://together.ai/jobs/gtm-engineer",
            )
        ],
        roles_to_find=["GTM Engineer"],
    )

    assert _decision_maker_roles(account) == [
        "Chief Revenue Officer",
        "VP Revenue Operations",
        "Head of Revenue Operations",
    ]


def test_validation_rejects_third_party_job_board_as_company_domain():
    evidence = [
        PublicEvidence(
            query="query",
            title="GTM Engineer @ Pogo",
            url="https://jobs.alleycorp.com/companies/pogo/jobs/123",
            snippet="Pogo is hiring.",
        )
    ]
    account = CompanyCandidate(
        company="Pogo",
        domain="jobs.alleycorp.com",
        summary="Current job evidence.",
        eligible=True,
        signals=[
            CompanySignal(
                type="currently hiring a GTM Engineer",
                evidence="Portfolio job board.",
                source_url=evidence[0].url,
            )
        ],
        roles_to_find=["Chief Revenue Officer"],
    )

    accounts, rejected = validate_and_rank_accounts(
        CompanyClassification(accounts=[account]), request(), evidence
    )

    assert accounts == []
    assert rejected == [
        {"company": "Pogo", "reason": "Missing or duplicate company domain"}
    ]


def test_person_validation_requires_collected_current_company_evidence():
    account = RankedCompany(
        rank=1,
        score=75,
        company="Together AI",
        domain="togetherai.com",
        summary="Hiring.",
        signals=[],
        roles_to_find=["Chief Revenue Officer"],
    )
    source = PublicEvidence(
        query='"Chief Revenue Officer" "Together AI"',
        title="Together AI welcomes Kai Mak as Chief Revenue Officer",
        url="https://www.togetherai.com/blog/kai-mak-cro",
        snippet="Kai Mak is the current Chief Revenue Officer at Together AI.",
    )
    valid = PersonCandidate(
        company="Together AI",
        name="Kai Mak",
        title="Chief Revenue Officer",
        source_url=source.url,
        evidence="Official company announcement.",
        is_current=True,
    )
    invented = valid.model_copy(
        update={"name": "Invented Person", "source_url": "https://invented.example"}
    )

    people = validate_people_from_evidence(
        PersonClassification(people=[valid, invented]), [account], [source]
    )

    assert len(people) == 1
    assert people[0].name == "Kai Mak"
    assert people[0].source_url == source.url
    assert people[0].confidence == 0.95
