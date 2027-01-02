"""Natural language → typed ICP via PydanticAI.

This is the LLM-powered front door. Optional — callers can construct ICP
directly without ever importing this module.
"""
from pydantic_ai import Agent

from .models import ICP

_SYSTEM_PROMPT = """\
Extract a structured Ideal Customer Profile (ICP) from the user's description.

Rules:
- Expand abbreviations and seniority terms into concrete title strings.
  - "C-suite" → ["CEO", "CFO", "COO", "CTO", "CMO", "CRO"]
  - "VPs of HR" → ["VP of Human Resources", "VP HR", "Chief Human Resources Officer", "CHRO"]
  - "head of marketing" → ["Head of Marketing", "VP Marketing", "CMO", "Director of Marketing"]
- Company resolution — pick ONE path:
  - If the user names specific companies ("at Salesforce", "Acme and HubSpot"),
    put them in `specific_companies` and leave `company_segment` null.
  - If the user references a named segment ("Fortune 1000", "Fortune 500"),
    use `company_segment` and leave `specific_companies` null.
  - If the user describes companies abstractly ("SMB", "mid-market", "tech startups"),
    leave both null and capture descriptors in industries/size fields where possible.
- Set company_size_min / company_size_max only when the user gives explicit numbers.
- Always preserve the original input in `free_text`.
- If the user is vague, fill what you can and leave optional fields null.
"""

icp_parser: Agent[None, ICP] = Agent(
    "openrouter:moonshotai/kimi-k3",
    output_type=ICP,
    system_prompt=_SYSTEM_PROMPT,
)


async def parse_icp(description: str) -> ICP:
    """Turn free text into a validated ICP. One LLM call."""
    result = await icp_parser.run(description)
    icp = result.output
    # Backfill free_text if the model forgot
    if not icp.free_text:
        icp.free_text = description
    return icp
