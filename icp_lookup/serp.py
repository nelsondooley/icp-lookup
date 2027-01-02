"""ICP result adapter for the shared Apify Google search implementation."""
from dataclasses import dataclass
from typing import Any

import structlog
from jake_apify import ApifySession, ApifyTokenMissingError
from jake_apify.serp import GOOGLE_SERP_ACTOR_ID, search_google

from .models import ProviderRunEvidence

log = structlog.get_logger(__name__)


@dataclass(frozen=True)
class SerpRunResult:
    items: list[dict[str, Any]]
    provider_run: ProviderRunEvidence


def get_apify_session() -> ApifySession:
    return ApifySession()


def run_serp(queries: list[str], max_results_per_query: int = 5) -> list[dict[str, Any]]:
    return run_serp_with_provenance(queries, max_results_per_query).items


def run_serp_with_provenance(
    queries: list[str], max_results_per_query: int = 5,
) -> SerpRunResult:
    log.info("apify.serp.start", query_count=len(queries))
    result = search_google(queries, max_results_per_query, session=get_apify_session())
    log.info("apify.serp.done", run_id=result.run_id,
             query_count=len(queries), result_count=len(result.items))
    return SerpRunResult(
        items=result.items,
        provider_run=ProviderRunEvidence(
            actor_id=result.actor_id, run_id=result.run_id,
            dataset_id=result.dataset_id, reported_cost_usd=result.reported_cost_usd,
        ),
    )
