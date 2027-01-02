# icp-lookup

> Shared Apify mechanics now live in [`~/Projects/apify-tools`](../../Projects/apify-tools/README.md). This project uses an editable uv dependency; include that checkout before `uv sync`. Existing project CLI and domain interfaces remain here.

Typed ICP → leads lookup. Hand it an Ideal Customer Profile, get back a list
of LinkedIn profiles matching it, optionally re-ranked by an LLM scoring pass.
It also provides a bounded, one-session GTM company-and-person research pipeline.

## Pipeline

```
  natural language               typed ICP             SERP results          ranked leads
  "VPs of HR at F1000"  ──[Kimi K3]─▶  ICP   ──[Apify]─▶  list[Lead]  ──[Gemini Flash]─▶  list[ScoredLead]
                          parse_icp        find_leads               score_leads
```

Three stages, each independently usable:

1. **`parse_icp`** — PydanticAI agent using Kimi K3 through OpenRouter. Takes free text,
   returns a validated `ICP`. Handles seniority/title expansion ("c-suite"
   → CEO/CFO/COO/...), segment mapping, geography extraction.
2. **`find_leads`** — Apify Google SERP queries against `linkedin.com/in`
   profiles. Casts a wide net using `site:` + phrase operators. Returns
   raw `Lead` objects parsed from SERP titles + snippets.
3. **`score_leads`** — PydanticAI agent using GPT-4.1 Mini through OpenRouter. Reads each
   lead's snippet against the ICP, returns confidence (0-1), is_current
   (yes/no/unknown), and a one-sentence reasoning.

The wide-net + LLM-filter pattern is deliberate: SERP precision is poor
because Google can't tell "currently works at X" from "mentioned X once."
The scoring model reads the snippet and figures it out.

## Stack

- **Pydantic** for `ICP`, `Lead`, `LeadScore`, `ScoredLead` schemas
- **PydanticAI** for typed parsing, scoring, and evidence classification
- **OpenRouter** as the current LLM gateway
- **Apify Google SERP actor** (`nFJndFXA5zjCTuudP`) as the backend
- **tenacity** for retry-with-backoff on every external call
- **structlog** for JSONL logging
- **typer** for the CLI

## Install

```bash
uv venv && source .venv/bin/activate
uv pip install -e ".[dev]"
```

## Configure

Required environment variables (in `.env` or shell):

```bash
OPENROUTER_API_KEY=sk-or-v1-...
APIFY_API_TOKEN_PERSONAL=apify_api_...
```

The package explicitly requires `APIFY_API_TOKEN_PERSONAL` and will
not fall back to a generic `APIFY_TOKEN` — prevents work-account credit
from being silently consumed by personal projects.

> **Upstream Google SERP notice:** Google periodically restricts search-result scraping depth and rate limits (affecting `apify/google-search-scraper` pagination and per-result cost). Test with small query/page caps first and verify current actor output before scaling.

## CLI

```bash
# Direct mode — you supply the structured ICP yourself, no LLM parsing
icp-find direct --title "VP of HR" --segment fortune_1000 --companies 10

# Parse mode — natural language → ICP via Kimi K3, then SERP
icp-find parse "VPs of HR at Fortune 1000"

# Add typed scoring + filter to high-confidence only
icp-find parse "VPs of HR at Fortune 1000" --score --min-confidence 0.7 --table

# Bounded GTM research from a typed JSON request
icp-find research --input request.json --save research.json
```

### GTM research behavior

`research` uses fixed Apify search queries, including direct Ashby, Greenhouse,
and Lever job sources for GTM-engineer hiring requests. A typed model classifies
only the collected evidence. Code then rejects invented URLs, unsupported signal
labels, mismatched company domains, and people whose name, title, company, and
source are not present in the collected record. Ranking is deterministic.

Employee discovery first composes the existing LinkedIn lookup and current-role
scoring path. If LinkedIn snippets are too sparse, a bounded public-web fallback
can accept an official announcement or other source only when the full name,
title, company, and exact URL are all present. An empty people list is a valid
result; suggested roles are never exported as verified names.

The classifier and scorer default to `openrouter:openai/gpt-4.1-mini`, which
supports structured outputs. They can be overridden with
`ICP_LOOKUP_CLASSIFIER_MODEL` and `ICP_LOOKUP_SCORER_MODEL`.

Useful flags (apply to both `direct` and `parse`):

- `--score` — run the LLM scoring pass and sort by confidence
- `--min-confidence 0.5` — drop leads below this score **in stdout only** (full set is always persisted; see Persistence below)
- `--table` — pretty-print as a table instead of JSON
- `--companies N` — how many companies to query (Fortune 1000 only for now)
- `--results N` — max SERP results per query
- `--save PATH` — override the auto-save location

## Persistence

Every run auto-saves the FULL unfiltered result set to `logs/results/<date>/<time>_<cmd>.json` so cost-incurred data is never lost to display filtering. The saved JSON includes the ICP envelope and every lead/scored-lead, regardless of `--min-confidence`. If you want a custom path, use `--save`. Logs are gitignored.

## Programmatic use

```python
import asyncio
from icp_lookup import ICP, CompanySegment, find_leads
from icp_lookup.parse import parse_icp
from icp_lookup.score import score_leads

# Option 1: build the ICP yourself
icp = ICP(job_titles=["VP of HR", "CHRO"], company_segment=CompanySegment.fortune_1000)

# Option 2: parse from natural language
icp = asyncio.run(parse_icp("VPs of HR at Fortune 1000"))

# Find raw leads
leads = find_leads(icp, company_limit=5)

# Optional: score with Gemini Flash, sort by confidence, filter
scored = asyncio.run(score_leads(leads, icp))
scored = sorted(scored, key=lambda s: s.score.confidence, reverse=True)
top = [s for s in scored if s.score.confidence >= 0.7]
```

## Cost and request volume

| Operation | Requests |
|---|---|
| `parse_icp` | One OpenRouter request |
| `find_leads` | One Apify SERP query per generated query |
| `score_leads` | At most one OpenRouter request per lead after deterministic rejection |
| `research` | One Apify company batch, one classifier call, and bounded person batches/classification as needed |

A typical end-to-end run with `--companies 5` and 3 titles fires 15 SERP
queries plus one scoring request per returned lead. Actual cost depends on current
OpenRouter model pricing, Apify actor pricing, and the number of SERP results.

## Logging

Every `find_leads` run appends a JSON row to `logs/runs.jsonl` with the ICP,
query count, and lead count (run metadata, separate from per-run results).
Useful for evaluating quality over time. Per-run full result files live under
`logs/results/<date>/` — see Persistence above.

## Status

v0.1 — single-pass SERP, Fortune 1000 seed only. Non-F1000 segments (SMB,
mid-market, custom employee-size ranges) fall through to broader queries
without company resolution; quality is lower for those until we add
seed CSVs or a two-pass company-resolution step.

## Change timeline

- **2026-04-26 — Initial implementation:** added typed Pydantic models, natural-language ICP parsing with Claude Opus 4.7, Apify Google SERP lookup, Fortune 1000 company seeds, and the `icp-find` CLI.
- **2026-04-26 — Result parsing:** added extraction for LinkedIn titles formatted as `Title at Company`.
- **2026-04-26 — Lead scoring:** added date-aware scoring with Claude Haiku 4.5, bounded concurrency, confidence filtering, and table output.
- **2026-04-26 — Company targeting:** added `ICP.specific_companies`; explicitly named companies take precedence over company segments.
- **2026-05-03 — Durable results:** made every CLI run save its full, unfiltered result set before applying stdout filters.
- **2026-08-03 — Model-provider migration:** migrated both LLM stages from direct Anthropic models to OpenRouter because Anthropic credits were exhausted. Parsing uses `moonshotai/kimi-k3`; typed scoring now defaults to `openai/gpt-4.1-mini`. This changed the required LLM credential from `ANTHROPIC_API_KEY` to `OPENROUTER_API_KEY`.
- **2026-08-29 — Ephemeral GTM research:** added fixed company discovery, source-constrained classification, deterministic validation/ranking, current-role person discovery, and complete provider provenance.
