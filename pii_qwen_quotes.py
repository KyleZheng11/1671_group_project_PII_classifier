"""Map exact PII quotes from Qwen to the offsets used by the evaluator."""

import ast
import json
import re

from classifier import CATEGORIES, SELECTED_LABELS, resolve_overlaps


def gold_char_spans(row):
    """Apply the same overlap and category rules as the BERT labeling code."""
    spans = resolve_overlaps(ast.literal_eval(row["spans"]))
    return [
        {
            "start": span["start"],
            "end": span["end"],
            "label": span["label"] if span["label"] in SELECTED_LABELS else "other",
            "text": row["text"][span["start"]:span["end"]],
        }
        for span in spans
    ]


def quotes_to_spans(text, raw):
    """Parse a JSON array and match repeated quotes from left to right."""
    answer = re.sub(r"^\s*<think>.*?</think>", "", raw, count=1, flags=re.S).strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", answer, flags=re.S | re.I)
    entries = json.loads(fence.group(1) if fence else answer)
    if not isinstance(entries, list):
        raise ValueError("expected a JSON array of quotes")

    spans = []
    rejected = 0
    next_offset = {}
    for entry in entries:
        quote = entry.get("text") if isinstance(entry, dict) else None
        category = entry.get("category") if isinstance(entry, dict) else None
        if not isinstance(quote, str) or not quote.strip() or category not in CATEGORIES:
            rejected += 1
            continue

        start = text.find(quote, next_offset.get(quote, 0))
        if start == -1:
            rejected += 1
            continue
        end = start + len(quote)
        next_offset[quote] = end
        spans.append({"start": start, "end": end, "label": category, "text": quote})

    return spans, rejected
