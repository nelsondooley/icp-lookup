"""icp-lookup — typed ICP → leads via Apify Google SERP."""
from .find import find_leads, find_leads_with_provenance
from .models import (
    ICP,
    Company,
    CompanySegment,
    JobLevel,
    Lead,
    LeadScore,
    ProviderRunEvidence,
    ScoredLead,
)

__version__ = "0.1.0"
__all__ = [
    "ICP",
    "Company",
    "CompanySegment",
    "JobLevel",
    "Lead",
    "LeadScore",
    "ProviderRunEvidence",
    "ScoredLead",
    "find_leads",
    "find_leads_with_provenance",
]
