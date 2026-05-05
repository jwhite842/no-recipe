"""Shared prompt formatting for Tinker training and inference.

Mirrors the private HTTP backend's ``_row_to_messages`` so that both backends produce
identical chat-message structures for every data format.
"""

from __future__ import annotations

import json
from typing import Any


def _row_to_messages(row: dict[str, Any], labels: list[str] | None = None) -> list[dict[str, str]]:
    """Convert a single data row (any format) to chat messages.

    Handles four layouts:
    - NER:            ``{text, entities}``
    - Classification: ``{text, label}``
    - Chat:           ``{messages}``
    - Generic:        ``{input/text, expected/output}``
    """
    if "text" in row and "entities" in row:
        entities_str = json.dumps(row["entities"])
        label_hint = f" Entity types: {', '.join(labels)}." if labels else ""
        return [
            {"role": "system", "content": f"Extract named entities from the text.{label_hint} Return a JSON list of [entity, type] pairs."},
            {"role": "user", "content": row["text"]},
            {"role": "assistant", "content": entities_str},
        ]

    if "text" in row and "label" in row:
        label_hint = f" Labels: {', '.join(labels)}." if labels else ""
        return [
            {"role": "system", "content": f"Classify the following text.{label_hint} Respond with only the label."},
            {"role": "user", "content": row["text"]},
            {"role": "assistant", "content": str(row["label"])},
        ]

    if "messages" in row:
        msgs = list(row["messages"])
        roles = {m.get("role") for m in msgs}
        if "assistant" not in roles:
            expected = row.get("expected", row.get("output", ""))
            if expected:
                msgs.append({"role": "assistant", "content": str(expected)})
        return msgs

    user = row.get("input", row.get("text", ""))
    assistant = row.get("expected", row.get("output", ""))
    return [
        {"role": "user", "content": str(user)},
        {"role": "assistant", "content": str(assistant)},
    ]
