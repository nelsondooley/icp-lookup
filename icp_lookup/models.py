"""Pydantic models — the contract between every layer of the package."""
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class JobLevel(str, Enum):
    individual_contributor = "ic"
    manager = "manager"
    director = "director"
    vp = "vp"
    c_suite = "c_suite"


class CompanySegment(str, Enum):
    smb = "smb"
    mid_market = "mid_market"
    enterprise = "enterprise"
    fortune_1000 = "fortune_1000"
    fortune_500 = "fortune_500"


class ICP(BaseModel):
    """Ideal Customer Profile — what find_leads() consumes."""

    job_titles: list[str] = Field(
        description="Concrete job title strings to search for, e.g. ['VP of HR', 'CHRO']"
    )
    seniority: JobLevel | None = None
    company_segment: CompanySegment | None = Field(
        default=None,
        description=(
            "Use only when the user references a named segment (Fortune 1000, "
            "Fortune 500). Otherwise leave None and use specific_companies."
        ),
    )
    specific_companies: list[str] | None = Field(
        default=None,
        description=(
            "Named companies the user mentioned, e.g. ['Salesforce', 'HubSpot']. "
            "Takes precedence over company_segment when both are set."
        ),
    )
    industries: list[str] | None = Field(
        default=None,
        description="Industry tags, e.g. ['insurance', 'healthcare']",
    )
    geographies: list[str] | None = Field(
        default=None,
        description="Country/region/city, e.g. ['United States', 'New York']",
    )
    company_size_min: int | None = None
    company_size_max: int | None = None
    free_text: str | None = Field(
        default=None,
        description="Original user description, kept for logging/audit",
    )


class Company(BaseModel):
    name: str
    domain: str | None = None
    linkedin_url: str | None = None
    employee_count_bucket: str | None = None


class Lead(BaseModel):
    """One person matching the ICP."""

    name: str
    title: str
    company: str
    linkedin_url: str
    snippet: str | None = Field(
        default=None,
        description="SERP snippet — useful for confidence scoring",
    )
    source_query: str | None = Field(
        default=None,
        description="The exact Google query that surfaced this lead",
    )


class LeadScore(BaseModel):
    """Haiku's verdict on whether a Lead actually matches the ICP."""

    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="0 = no match, 1 = strong current match. Use ~0.5 if unclear.",
    )
    is_current: Literal["yes", "no", "unknown"] = Field(
        description=(
            "yes = snippet supports this person CURRENTLY holds a target title "
            "at a target company. no = past employment, wrong title, or wrong "
            "company. unknown = snippet too thin to tell."
        )
    )
    reasoning: str = Field(
        description="One short sentence explaining the verdict.",
    )


class ScoredLead(BaseModel):
    """A Lead with Haiku's score attached. Sortable by score.confidence."""

    lead: Lead
    score: LeadScore


class ProviderRunEvidence(BaseModel):
    """Immutable external-run reference persisted with lookup results."""

    provider: Literal["apify"] = "apify"
    actor_id: str
    run_id: str
    dataset_id: str
    reported_cost_usd: float | None = None


class GtmResearchRequest(BaseModel):
    """One bounded, ephemeral company-and-people research request."""

    title: str = Field(min_length=3, max_length=120)
    ideal_customer_profile: str = Field(min_length=20, max_length=2000)
    territory: str = Field(min_length=2, max_length=200)
    buying_signals: list[str] = Field(min_length=1, max_length=6)
    exclusions: list[str] = Field(default_factory=list, max_length=8)
    max_accounts: int = Field(default=5, ge=1, le=6)
    results_per_query: int = Field(default=5, ge=1, le=10)
    lookback_days: int = Field(default=540, ge=30, le=1825)


class PublicEvidence(BaseModel):
    """A real search result collected before any model interpretation."""

    query: str
    title: str
    url: str
    snippet: str | None = None


class CompanySignal(BaseModel):
    type: str
    evidence: str
    event_date: str | None = None
    source_url: str


class CompanyCandidate(BaseModel):
    company: str
    domain: str
    summary: str
    eligible: bool
    exclusion_reason: str | None = None
    signals: list[CompanySignal] = Field(min_length=1, max_length=6)
    roles_to_find: list[str] = Field(min_length=1, max_length=3)
    assumptions: list[str] = Field(default_factory=list, max_length=5)


class CompanyClassification(BaseModel):
    accounts: list[CompanyCandidate] = Field(default_factory=list, max_length=12)
    global_unknowns: list[str] = Field(default_factory=list, max_length=8)


class RankedCompany(BaseModel):
    rank: int
    score: int = Field(ge=0, le=100)
    company: str
    domain: str
    summary: str
    signals: list[CompanySignal]
    roles_to_find: list[str]
    assumptions: list[str] = Field(default_factory=list)


class VerifiedPerson(BaseModel):
    company: str
    name: str
    title: str
    linkedin_url: str | None = None
    source_url: str
    confidence: float = Field(ge=0, le=1)
    evidence: str
    source_query: str | None = None


class PersonCandidate(BaseModel):
    company: str
    name: str
    title: str
    source_url: str
    evidence: str
    is_current: bool


class PersonClassification(BaseModel):
    people: list[PersonCandidate] = Field(default_factory=list, max_length=12)


class GtmResearchResult(BaseModel):
    title: str
    retrieved_at: str
    request: GtmResearchRequest
    accounts: list[RankedCompany]
    verified_people: list[VerifiedPerson]
    evidence: list[PublicEvidence]
    rejected_accounts: list[dict[str, str]] = Field(default_factory=list)
    rejected_people_count: int = 0
    global_unknowns: list[str] = Field(default_factory=list)
    provider_runs: list[ProviderRunEvidence] = Field(default_factory=list)
