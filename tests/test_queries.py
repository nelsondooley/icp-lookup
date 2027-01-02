"""Unit tests for query construction, parsing, and persisted provenance."""
import asyncio
import json
from types import SimpleNamespace

from icp_lookup.cli import _save_results
from icp_lookup.find import _split_linkedin_title
from icp_lookup.models import ICP, CompanySegment, Lead, LeadScore, ProviderRunEvidence, ScoredLead
from icp_lookup.queries import _employee_bucket, build_queries
from icp_lookup.score import (
    _build_prompt,
    _has_explicit_current_evidence,
    _mentions_required_company,
    _title_matches_target,
    partition_scored_leads,
)
from icp_lookup import score as score_module, serp


def test_build_queries_with_companies():
    icp = ICP(job_titles=["VP of HR", "CHRO"])
    queries = build_queries(icp, companies=["Acme Corp", "Initech"])
    assert len(queries) == 4  # 2 titles × 2 companies
    assert 'site:linkedin.com/in "VP of HR" "Acme Corp"' in queries
    assert 'site:linkedin.com/in "CHRO" "Initech"' in queries


def test_build_queries_without_companies_uses_industry_and_size():
    icp = ICP(
        job_titles=["VP of Sales"],
        industries=["insurance"],
        company_size_min=11,
        company_size_max=50,
    )
    queries = build_queries(icp, companies=None)
    assert len(queries) == 1
    q = queries[0]
    assert "site:linkedin.com/in" in q
    assert '"VP of Sales"' in q
    assert '"insurance"' in q
    assert '"11-50 employees"' in q


def test_build_queries_titles_or_clause():
    icp = ICP(job_titles=["CEO", "Chief Executive Officer"])
    queries = build_queries(icp, companies=None)
    assert len(queries) == 1
    assert '"CEO" OR "Chief Executive Officer"' in queries[0]


def test_employee_bucket_known_range():
    assert _employee_bucket(11, 50) == "11-50 employees"
    assert _employee_bucket(201, 500) == "201-500 employees"


def test_employee_bucket_unknown_range_returns_none():
    assert _employee_bucket(75, 300) is None  # spans two buckets


# --- _split_linkedin_title ---


def test_split_three_part_format():
    """Classic 'Name - Title - Company | LinkedIn' format."""
    assert _split_linkedin_title("Jane Doe - VP HR - Acme | LinkedIn") == (
        "Jane Doe",
        "VP HR",
        "Acme",
    )


def test_split_at_company_pattern():
    """Two-part split where company is embedded as 'Title at Company'."""
    assert _split_linkedin_title("Cassie West - HRBP at Amazon") == (
        "Cassie West",
        "HRBP",
        "Amazon",
    )
    assert _split_linkedin_title(
        "Tom Weiss - VP of Human Resources at Monster Energy"
    ) == ("Tom Weiss", "VP of Human Resources", "Monster Energy")


def test_split_at_company_ignores_promotional_suffix():
    assert _split_linkedin_title(
        "Eric Martin - VP of Sales at Vanta - we're hiring! | LinkedIn"
    ) == ("Eric Martin", "VP of Sales", "Vanta")


def test_split_two_part_no_company():
    """No company in title — return empty company, don't guess."""
    assert _split_linkedin_title(
        "Julie McLaughlin - Vice President, Human Resources"
    ) == ("Julie McLaughlin", "Vice President, Human Resources", "")


def test_split_strips_linkedin_tail():
    assert _split_linkedin_title("Jane Doe - VP HR at Acme | LinkedIn") == (
        "Jane Doe",
        "VP HR",
        "Acme",
    )


def test_split_one_part_fallback():
    """Unexpected format — put everything in name rather than drop the lead."""
    assert _split_linkedin_title("Just a Name | LinkedIn") == ("Just a Name", "", "")


# --- score._build_prompt ---


def test_score_prompt_includes_titles_and_snippet():
    icp = ICP(job_titles=["VP of HR", "CHRO"], company_segment=CompanySegment.fortune_1000)
    lead = Lead(
        name="Jane Doe",
        title="VP HR",
        company="Acme",
        linkedin_url="https://www.linkedin.com/in/jane",
        snippet="Acme. Mar 2023 - Present 2 years.",
        source_query='site:linkedin.com/in "VP HR" "Acme"',
    )
    prompt = _build_prompt(lead, icp)
    assert "VP of HR" in prompt and "CHRO" in prompt
    assert "fortune_1000" in prompt
    assert "Jane Doe" in prompt
    assert "Mar 2023 - Present" in prompt


def test_score_prompt_handles_missing_optional_fields():
    icp = ICP(job_titles=["CEO"])
    lead = Lead(
        name="John Smith",
        title="CEO",
        company="",
        linkedin_url="https://www.linkedin.com/in/john",
    )
    prompt = _build_prompt(lead, icp)
    # No segment, industries, or geographies should not crash; snippet missing handled.
    assert "(not extracted from title)" in prompt
    assert "(no snippet)" in prompt


def test_score_prompt_includes_required_named_companies():
    icp = ICP(job_titles=["Head of Growth"], specific_companies=["Clay"])
    lead = Lead(
        name="Davide Grieco",
        title="Head of Growth @ Clay",
        company="",
        linkedin_url="https://www.linkedin.com/in/davidegrieco",
        snippet="Currently Head of Growth at Clay.",
    )
    prompt = _build_prompt(lead, icp)
    assert "Required named companies" in prompt
    assert "Clay" in prompt


def test_named_company_guard_rejects_similar_company_name():
    icp = ICP(job_titles=["Head of Growth"], specific_companies=["Clay"])
    wrong = Lead(
        name="Example Person",
        title="Head of Growth @ Cold Labs",
        company="",
        linkedin_url="https://www.linkedin.com/in/example",
        snippet="Currently Head of Growth at Cold Labs.",
        source_query='site:linkedin.com/in "Head of Growth" "Clay"',
    )
    right = Lead(
        name="Example Person",
        title="Head of Growth @ Clay",
        company="",
        linkedin_url="https://www.linkedin.com/in/example",
        snippet="Currently Head of Growth at Clay.",
    )
    assert not _mentions_required_company(wrong, icp)
    assert _mentions_required_company(right, icp)


def test_named_company_guard_rejects_longer_company_with_same_first_word():
    icp = ICP(job_titles=["VP of Sales"], specific_companies=["Vanta"])
    wrong = Lead(
        name="Katharine Hughes",
        title="Area Vice President of Sales-East",
        company="",
        linkedin_url="https://www.linkedin.com/in/katharine",
        snippet="Area Vice President of Sales-East at Vanta Diagnostics. Oct 2020 - Present.",
    )
    right = Lead(
        name="Eric Martin",
        title="VP of Sales at Vanta - we're hiring!",
        company="Vanta",
        linkedin_url="https://www.linkedin.com/in/eric",
        snippet="VP of Sales at Vanta - we're hiring!",
    )
    assert not _mentions_required_company(wrong, icp)
    assert _mentions_required_company(right, icp)


def test_named_company_guard_does_not_treat_person_name_as_employer():
    icp = ICP(job_titles=["Head of Growth"], specific_companies=["Clay"])
    lead = Lead(
        name="Clay Reimus",
        title="Clay Reimus - Head of Growth @ Roll20",
        company="Roll20",
        linkedin_url="https://www.linkedin.com/in/clayreimus",
        snippet="Clay Reimus currently leads growth at Roll20.",
    )
    assert not _mentions_required_company(lead, icp)


def test_title_guard_rejects_adjacent_function():
    icp = ICP(job_titles=["Head of Growth", "VP of Growth"], specific_companies=["Clay"])
    adjacent = Lead(
        name="Example Person",
        title="Head of Marketing @ Clay",
        company="Clay",
        linkedin_url="https://www.linkedin.com/in/example",
        snippet="Currently Head of Marketing at Clay; formerly VP of Growth elsewhere.",
    )
    matching = adjacent.model_copy(update={"title": "Founder and Head of Growth @ Clay"})
    assert not _title_matches_target(adjacent, icp)
    assert _title_matches_target(matching, icp)


def test_current_evidence_guard_rejects_undated_profile_headline():
    stale = Lead(
        name="Chris Sander",
        title="VP Sales EMEA",
        company="Vanta",
        linkedin_url="https://linkedin.com/in/chris",
        snippet="VP Sales EMEA at Vanta · Experience: Vanta",
    )
    current = stale.model_copy(
        update={"snippet": "VP Sales EMEA at Vanta · Jan 2025 - Present"}
    )
    assert not _has_explicit_current_evidence(stale)
    assert _has_explicit_current_evidence(current)


def test_score_lead_caps_undated_current_claim(monkeypatch):
    lead = Lead(
        name="Chris Sander",
        title="VP Sales EMEA",
        company="Vanta",
        linkedin_url="https://linkedin.com/in/chris",
        snippet="VP Sales EMEA at Vanta · Experience: Vanta",
    )
    icp = ICP(job_titles=["VP Sales"], specific_companies=["Vanta"])

    class FakeScorer:
        async def run(self, _prompt):
            return SimpleNamespace(
                output=LeadScore(
                    confidence=0.95,
                    is_current="yes",
                    reasoning="The headline uses present tense.",
                )
            )

    monkeypatch.setattr(score_module, "_get_scorer", lambda: FakeScorer())
    result = asyncio.run(score_module.score_lead(lead, icp))

    assert result.is_current == "unknown"
    assert result.confidence == 0.69
    assert "does not explicitly prove" in result.reasoning


def test_partition_scored_leads_keeps_rejections_inspectable():
    lead = Lead(name="Match", title="Head of Growth @ Clay", company="Clay", linkedin_url="https://linkedin.com/in/match")
    accepted = ScoredLead(lead=lead, score=LeadScore(confidence=0.9, is_current="yes", reasoning="Current exact match."))
    rejected = ScoredLead(lead=lead.model_copy(update={"name": "Weak"}), score=LeadScore(confidence=0.6, is_current="unknown", reasoning="Evidence is thin."))
    usable, excluded = partition_scored_leads([accepted, rejected])
    assert usable == [accepted]
    assert excluded == [rejected]


def test_serp_run_retains_apify_provenance(monkeypatch):
    class FakeDataset:
        def iterate_items(self):
            return iter([{"organicResults": []}])

    class FakeActor:
        def start(self, **_kwargs):
            return {
                "id": "apify-run-proof",
                "defaultDatasetId": "dataset-proof",
                "usageTotalUsd": 0.0035,
                "status": "SUCCEEDED",
            }

    class FakeClient:
        def run(self, run_id):
            assert run_id == "apify-run-proof"
            return self

        def get(self):
            return {"id": "apify-run-proof", "defaultDatasetId": "dataset-proof",
                    "usageTotalUsd": 0.0035, "status": "SUCCEEDED"}

        def wait_for_finish(self):
            return self.get()

        def actor(self, _actor_id):
            return FakeActor()

        def dataset(self, _dataset_id):
            return FakeDataset()

    from jake_apify import ApifySession
    fake = FakeClient()
    monkeypatch.setattr(serp, "get_apify_session",
                        lambda: ApifySession(read_client=fake, submit_client=fake))
    result = serp.run_serp_with_provenance(["distinctive query"], 1)

    assert result.provider_run.run_id == "apify-run-proof"
    assert result.provider_run.dataset_id == "dataset-proof"
    assert result.provider_run.reported_cost_usd == 0.0035


def test_saved_result_includes_provider_runs(tmp_path):
    destination = tmp_path / "result.json"
    evidence = ProviderRunEvidence(
        actor_id="actor-proof",
        run_id="run-proof",
        dataset_id="dataset-proof",
        reported_cost_usd=0.0035,
    )
    _save_results([], ICP(job_titles=["VP Sales"]), destination, True, [evidence])

    payload = json.loads(destination.read_text())
    assert payload["provider_runs"] == [
        {
            "provider": "apify",
            "actor_id": "actor-proof",
            "run_id": "run-proof",
            "dataset_id": "dataset-proof",
            "reported_cost_usd": 0.0035,
        }
    ]


# --- ICP.specific_companies ---


def test_build_queries_uses_specific_companies():
    """User-named companies should produce per-company SERP queries."""
    icp = ICP(
        job_titles=["VP Marketing"],
        specific_companies=["Salesforce", "HubSpot"],
    )
    queries = build_queries(icp, companies=icp.specific_companies)
    assert len(queries) == 2
    assert 'site:linkedin.com/in "VP Marketing" "Salesforce"' in queries
    assert 'site:linkedin.com/in "VP Marketing" "HubSpot"' in queries


def test_icp_specific_companies_default_none():
    """Field should default to None for backward compatibility."""
    icp = ICP(job_titles=["CEO"])
    assert icp.specific_companies is None


def test_icp_specific_companies_can_coexist_with_segment():
    """Both fields settable; resolution priority is enforced in find.py."""
    icp = ICP(
        job_titles=["CEO"],
        specific_companies=["Acme"],
        company_segment=CompanySegment.fortune_1000,
    )
    assert icp.specific_companies == ["Acme"]
    assert icp.company_segment == CompanySegment.fortune_1000
