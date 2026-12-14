"""Chatbot: Claude answers questions by calling the data tools in chat_tools.py."""

import json
import os

from .chat_tools import TOOL_SPECS, run_tool

DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_TOOL_ROUNDS = 8

SYSTEM_PROMPT = """You are the data assistant inside the San Diego Needs Assessment app, built by a USD MSBA \
team with the Data Science Alliance (DSA). You answer questions about economic need in San Diego County.

The data: a synthetic population of about 1.17 million households (3.06 million people) built by DSA. Each \
household has a Household Living Budget (HLB): the income needed to cover housing, childcare, transportation, \
healthcare, food, broadband and other essentials, plus taxes, at local 2024 prices. A household is "below \
budget" (short) when its income is less than its HLB. Geography: 22 PUMAs (about 140,000 people each) and \
732 census tracts (about 4,000 people each), 2020 boundaries.

Key ideas:
- Hidden need: households below budget but above 225% of the federal poverty line, a cutoff many funders use.
- Tiers: Covered, Near miss (covers budget by less than 10%), Short (up to 50% below), Extremely short (over 50% \
below), Crisis ($0 income for the year).
- Poverty line used: 2024 HHS guidelines ($15,060 plus $5,380 per extra person).

Caveats to mention when relevant: the population is synthetic (modelled, not real people); homeowners are \
assigned market rent, which can overstate need; childcare is charged whenever children are present; tracts \
under 100 households are unreliable; other San Diego studies (United Way Real Cost Measure) put the share \
short at about 1 in 3 households versus 44% here, so treat levels as a higher-end estimate.

Rules: always use the tools for numbers; never invent figures. Keep answers short and concrete, lead with the \
number, name areas by name and code. If a question cannot be answered from these tools, say so plainly."""


def get_api_key(secrets=None):
    if secrets is not None:
        try:
            if "ANTHROPIC_API_KEY" in secrets:
                return secrets["ANTHROPIC_API_KEY"]
        except Exception:  # noqa: BLE001  (no secrets.toml)
            pass
    return os.environ.get("ANTHROPIC_API_KEY")


def answer(data, history, api_key, model=DEFAULT_MODEL, client=None):
    """history: list of {"role": "user"|"assistant", "content": str}.
    Returns (answer_text, tool_calls) where tool_calls is a list of (name, input) for display."""
    if client is None:
        import anthropic
        client = anthropic.Anthropic(api_key=api_key)
    messages = [{"role": m["role"], "content": m["content"]} for m in history]
    calls = []
    for _ in range(MAX_TOOL_ROUNDS):
        resp = client.messages.create(model=model, max_tokens=1500, system=SYSTEM_PROMPT,
                                      tools=TOOL_SPECS, messages=messages)
        if resp.stop_reason != "tool_use":
            text = "".join(b.text for b in resp.content if b.type == "text").strip()
            return text or "(no answer)", calls
        messages.append({"role": "assistant", "content": resp.content})
        results = []
        for block in resp.content:
            if block.type == "tool_use":
                calls.append((block.name, block.input))
                out = run_tool(data, block.name, block.input)
                results.append({"type": "tool_result", "tool_use_id": block.id,
                                "content": json.dumps(out, default=str)})
        messages.append({"role": "user", "content": results})
    return "I needed too many lookups for that one. Try a narrower question.", calls
