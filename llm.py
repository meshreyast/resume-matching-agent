"""Optional LLM. Set AGENT_MODEL (e.g. "anthropic:claude-sonnet-5-5") to enable it.

Without it, or if a call fails, the rule-based logic is used.
"""
import json
import logging
import os
import re
from functools import lru_cache


@lru_cache(maxsize=1)
def get_llm():
    model = os.getenv("AGENT_MODEL")
    if not model:
        return None
    from langchain.chat_models import init_chat_model
    return init_chat_model(model)


def ask_json(prompt: str):
    """Return parsed JSON from the LLM, or None so the caller falls back to rules."""
    llm = get_llm()
    if llm is None:
        return None
    try:
        reply = llm.invoke(prompt)
        text = reply.content if isinstance(reply.content, str) else "".join(
            block.get("text", "") for block in reply.content if isinstance(block, dict))
        match = re.search(r"[\[{].*[\]}]", text, re.S)
        return json.loads(match.group()) if match else None
    except Exception as error:
        logging.warning("LLM call failed, using rules: %s", error)
        return None
