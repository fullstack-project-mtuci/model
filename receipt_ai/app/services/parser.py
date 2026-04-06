from __future__ import annotations

import ast
import json
import re
from typing import Any, Dict


JSON_PATTERN = re.compile(r"\{.*\}", re.DOTALL)


def _strip_special_tokens(text: str) -> str:
    cleaned = text.strip()
    for token in ("<pad>", "</s>", "<s>", "<s_cord-v2>", "<cord-v2>"):
        cleaned = cleaned.replace(token, " ")
    return " ".join(cleaned.split())


def _extract_json_candidate(text: str) -> str | None:
    match = JSON_PATTERN.search(text)
    if match:
        return match.group(0)
    return None


def parse_prediction_output(prediction_text: str) -> Dict[str, Any]:
    """
    Parse Donut textual output into a Python dictionary.

    Donut outputs a JSON-like string inside special tokens. We try
    JSON decoding first, then fall back to literal_eval. When everything
    fails, we return the raw string for downstream handling.
    """
    cleaned = _strip_special_tokens(prediction_text)
    candidate = _extract_json_candidate(cleaned) or cleaned
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        try:
            sanitized = candidate.replace("'", '"')
            return json.loads(sanitized)
        except json.JSONDecodeError:
            try:
                return ast.literal_eval(candidate)
            except (SyntaxError, ValueError):
                return {"raw_output": cleaned}
