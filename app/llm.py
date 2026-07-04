"""
Optional LLM-generated rationale layer.

If ANTHROPIC_API_KEY is set, this rewrites the templated rationale
from model.py into a more natural, context-aware explanation. If no
key is configured, the service falls back to the deterministic
template -- so the project runs fully offline out of the box, with
the LLM as a genuine enhancement rather than a hard dependency.
"""

import os
import logging

logger = logging.getLogger("recommendation.llm")

_ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
_client = None

if _ANTHROPIC_API_KEY:
    try:
        import anthropic
        _client = anthropic.Anthropic(api_key=_ANTHROPIC_API_KEY)
    except ImportError:
        logger.warning("anthropic package not installed; falling back to templated rationale.")


def enhance_rationale(features: dict, recommended_bid: float, win_probability: float, fallback: str) -> str:
    if _client is None:
        return fallback

    prompt = (
        "You are a bidding assistant for an online auction platform. "
        "Given these computed signals, write a single, friendly sentence (max 40 words) "
        "explaining the recommended bid to the user. Be concrete but concise, and do not "
        "invent numbers that aren't provided.\n\n"
        f"Recommended bid: ${recommended_bid:.2f}\n"
        f"Estimated win probability: {win_probability * 100:.0f}%\n"
        f"Signals: {features}\n"
    )

    try:
        response = _client.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=120,
            messages=[{"role": "user", "content": prompt}],
        )
        text = "".join(block.text for block in response.content if hasattr(block, "text")).strip()
        return text or fallback
    except Exception as e:
        logger.warning("LLM rationale generation failed, using fallback: %s", e)
        return fallback
