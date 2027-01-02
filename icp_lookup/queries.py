"""Pure functions that turn an ICP into Google SERP queries.

Pure = no I/O, no LLM, no Apify. This is the easiest layer to test.
"""
from .models import ICP


def build_queries(icp: ICP, companies: list[str] | None = None) -> list[str]:
    """Build LinkedIn-targeted Google queries from an ICP.

    Strategy:
    - If `companies` is provided (e.g. Fortune 1000 seed): one query per
      (title, company) pair targeting site:linkedin.com/in.
    - If no companies: a single broader query using industry/size hints.
    """
    queries: list[str] = []

    if companies:
        for title in icp.job_titles:
            for company in companies:
                queries.append(
                    f'site:linkedin.com/in "{title}" "{company}"'
                )
        return queries

    # No company seed — build a broader query from industry + size hints
    title_clause = " OR ".join(f'"{t}"' for t in icp.job_titles)
    parts = [f"site:linkedin.com/in ({title_clause})"]

    if icp.industries:
        industry_clause = " OR ".join(f'"{i}"' for i in icp.industries)
        parts.append(f"({industry_clause})")

    if icp.company_size_min and icp.company_size_max:
        # LinkedIn shows employee buckets like "11-50 employees"
        size_clause = _employee_bucket(icp.company_size_min, icp.company_size_max)
        if size_clause:
            parts.append(f'"{size_clause}"')

    queries.append(" ".join(parts))
    return queries


def _employee_bucket(min_size: int, max_size: int) -> str | None:
    """Map a size range to LinkedIn's nearest employee-count bucket string."""
    buckets = [
        (1, 10, "1-10 employees"),
        (11, 50, "11-50 employees"),
        (51, 200, "51-200 employees"),
        (201, 500, "201-500 employees"),
        (501, 1000, "501-1,000 employees"),
        (1001, 5000, "1,001-5,000 employees"),
        (5001, 10000, "5,001-10,000 employees"),
    ]
    for lo, hi, label in buckets:
        if min_size >= lo and max_size <= hi:
            return label
    return None
