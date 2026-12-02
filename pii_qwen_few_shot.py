"""
pii_qwen_few_shot.py -- Few-shot PII tagging with Qwen, scored the same way as the fine-tuned BERT.

What this file does, in order:
  1. Loads the Nemotron-PII test split and picks the SAME shuffled documents as evaluate_bert.py.
  2. Builds a prompt: the shared base prompt (pii_bio_prompt.txt), followed by ten worked examples taken from the test split plus the document to tag.
  3. Sends each document to Qwen through the Pitt SCI OpenAI-compatible API. The model replies with
     one BIO tag per whitespace-separated word.
  4. Converts those word tags into character spans, then into the same regex-word BIO tags that BERT
     uses (classifier.py), so the LLM and BERT are scored against identical gold labels.
  5. Prints the same reports as evaluate_bert.py (token level, span level, confusion matrix,
     document-level leak rate, error samples) plus the exact-entity micro/macro metrics from the
     starter script, and saves the predictions and metrics to files.

Install: pip install openai python-dotenv datasets seqeval scikit-learn
         (classifier.py must be in the same folder, because the labeling code is shared with BERT)
Set SCI_LLM_API_KEY in a .env file or as an environment variable.
Run:     python pii_qwen_few_shot.py
Quick test: N_DEV=5 python pii_qwen_few_shot.py
"""

import ast
import json
import os
import re
import time

from datasets import load_dataset
from dotenv import load_dotenv
from openai import OpenAI
from sklearn.metrics import (
    classification_report as token_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from seqeval.metrics import (
    classification_report as span_report,
    f1_score,
    precision_score,
    recall_score,
)
from seqeval.metrics.sequence_labeling import get_entities

# Shared with the BERT pipeline, so gold labels are built by exactly the same code.
from classifier import CATEGORIES, SELECTED_LABELS, create_bio_labels, resolve_overlaps

# =============================================================================
# SETTINGS
# =============================================================================

MODEL = os.environ.get("MODEL", "qwen3.8")   # model name on the Pitt SCI server
BASE_URL = "https://ol.sci.pitt.edu"
PROMPT_PATH = "pii_bio_prompt.txt"           # the base prompt, kept in its own file

# How many test documents to score. Override with:  N_DEV=50 python pii_qwen_few_shot.py
# N_DEV=0 scores everything (one API call per document, so this is slow). To compare with BERT on the
# SAME documents, run evaluate_bert.py with the same N_DEV.
N_DEV = int(os.environ.get("N_DEV", 200))
N_SAMPLES = 10          # how many false positives / false negatives to print

SHUFFLE_SEED = 42       # same seed as evaluate_bert.py, so the shuffled test split is identical
# The LAST SHOT_POOL_SIZE shuffled test documents are reserved for few-shot examples and never scored.
# Both LLM scripts reserve them, so zero-shot and few-shot are scored on exactly the same documents.
SHOT_POOL_SIZE = 100
N_SHOTS = 10            # number of examples placed in the prompt
MAX_SHOT_CHARS = 1500   # skip examples longer than this: every request carries all of them
EXAMPLES_PATH = "qwen_few_shot_examples.txt"

# The prompt asks for one tag per whitespace-separated word. True = send the document as an explicit
# list of those words (so the model can't miscount); False = send the sentence as one string.
INPUT_AS_WORD_LIST = True

# Tags land on whitespace-separated words, but the gold spans are more precise. A word like
# "jane@x.com." would otherwise drag the final period into the span. True = strip punctuation
# from the edges of each predicted span (brackets only when unbalanced, so "(412)" stays intact).
TRIM_PUNCTUATION = True

PREDICTIONS_PATH = "qwen_few_shot_predictions.jsonl"
METRICS_PATH = "qwen_few_shot_metrics.json"

# The prompt calls the street-address category "address"; BERT's label is "street_address".
PROMPT_NAME = {"street_address": "address"}
ALIASES = {"address": "street_address"}

TRIM_ALWAYS = set(".,;:!?\"'*`|<>")
OPENER_OF = {")": "(", "]": "[", "}": "{"}
CLOSER_OF = {"(": ")", "[": "]", "{": "}"}


# =============================================================================
# STEP 1: API CALL (same call as session16_prompting.ipynb / the starter script)
# =============================================================================

def make_client():
    load_dotenv()
    api_key = os.getenv("SCI_LLM_API_KEY")
    if not api_key:
        raise RuntimeError("Missing SCI_LLM_API_KEY. Put it in a .env file or the environment.")
    return OpenAI(api_key=api_key, base_url=BASE_URL)


def call_llm(client, prompt, retries=3, delay=5):
    """Send one prompt to the Pitt SCI API; retry a few times if the request fails."""
    last_error = None
    for attempt in range(retries):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,   # no randomness, so reruns give the same answers
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            last_error = exc
            if attempt < retries - 1:
                time.sleep(delay * (attempt + 1))
    raise RuntimeError(f"LLM request failed after {retries} attempts: {last_error}")


# =============================================================================
# STEP 2: BUILD THE PROMPT
# =============================================================================

def split_words(text):
    """Whitespace-separated words and their (start, end) character positions."""
    matches = list(re.finditer(r"\S+", text))
    return [m.group() for m in matches], [(m.start(), m.end()) for m in matches]


def format_input(text, words):
    """How the document is shown to the model (see INPUT_AS_WORD_LIST)."""
    if INPUT_AS_WORD_LIST:
        return json.dumps(words, ensure_ascii=False)
    return json.dumps([text], ensure_ascii=False)


def gold_char_spans(row):
    """Gold spans for one row: overlaps resolved and labels collapsed to our 8 categories,
    exactly as in classifier.py, so every system is scored against the same answers."""
    spans = resolve_overlaps(ast.literal_eval(row["spans"]))
    return [
        {
            "start": s["start"],
            "end": s["end"],
            "label": s["label"] if s["label"] in SELECTED_LABELS else "other",
            "text": row["text"][s["start"]:s["end"]],
        }
        for s in spans
    ]


def gold_word_tags(text, spans):
    """Gold BIO tags per whitespace-separated word (used to write the few-shot answers).
    A word is PII if it overlaps a span; the first such word gets B-, the rest I-."""
    _, offsets = split_words(text)
    tags = ["O"] * len(offsets)
    for span in spans:
        label = PROMPT_NAME.get(span["label"], span["label"])
        first_word = True
        for i, (start, end) in enumerate(offsets):
            if start < span["end"] and end > span["start"]:
                tags[i] = ("B-" if first_word else "I-") + label
                first_word = False
    return tags


def pick_shots(shot_pool):
    """The first N_SHOTS reserved documents that are short enough. The pool comes from a seeded
    shuffle, so this 'random sample' is the same on every run."""
    shots = [row for row in shot_pool if len(row["text"]) <= MAX_SHOT_CHARS][:N_SHOTS]
    if len(shots) < N_SHOTS:
        raise RuntimeError(f"Only {len(shots)} short examples in the pool; raise MAX_SHOT_CHARS or SHOT_POOL_SIZE.")
    return shots


def build_examples_block(shots):
    """Turn the example documents into 'Input / Output' pairs in the same format BERT's labels use."""
    blocks = []
    for row in shots:
        text = row["text"]
        words, _ = split_words(text)
        tags = gold_word_tags(text, gold_char_spans(row))
        blocks.append(f"Input\ntext = {format_input(text, words)}\n\nOutput\ntags = {json.dumps(tags)}")
    return "\n\n".join(blocks)


def build_prompt(base_prompt, examples_block, text):
    words, _ = split_words(text)
    return (
        f"{base_prompt}\n\nExamples\n\n{examples_block}\n\n"
        f"Now tag the following text.\n\nInput\ntext = {format_input(text, words)}\n\nOutput\n"
    )


# =============================================================================
# STEP 3: PARSE THE MODEL'S ANSWER  (tags per word  ->  character spans)
# =============================================================================

def extract_tags(raw):
    """Pull the Python list out of the model's reply, tolerating a <think> block, code fences,
    and a leading 'tags = '."""
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)  # Qwen3 models may print their reasoning first
    raw = re.sub(r"```(?:python|json)?", "", raw)             # markdown fences, if the model added them
    match = re.search(r"tags\s*=\s*(\[.*\])", raw, flags=re.S) or re.search(r"(\[.*\])", raw, flags=re.S)
    if match is None:
        raise ValueError("no list found in the model response")
    try:
        tags = ast.literal_eval(match.group(1))
    except (ValueError, SyntaxError):
        tags = json.loads(match.group(1))
    if not isinstance(tags, list):
        raise ValueError("the model response is not a list")
    return tags


def parse_tag(tag):
    """'B-first_name' / 'B - first_name' / 'O'  ->  (prefix, category). Unknown categories become 'other'."""
    tag = str(tag).strip()
    if tag.upper() == "O" or not tag:
        return ("O", None)
    match = re.match(r"^([BIbi])\s*[-_:\s]\s*(.+)$", tag)
    if match is None:
        return ("O", None)   # not a recognisable tag
    category = match.group(2).strip().lower().replace(" ", "_").replace("-", "_")
    category = ALIASES.get(category, category)
    if category not in CATEGORIES:
        category = "other"
    return (match.group(1).upper(), category)


def fit_length(parsed, n_words):
    """The model must return exactly one tag per word. If the count is off, pad with 'O' or cut,
    and report it, because every tag after a miscount is shifted."""
    if len(parsed) == n_words:
        return parsed, "ok"
    if len(parsed) > n_words:
        return parsed[:n_words], "too_many_tags"
    return parsed + [("O", None)] * (n_words - len(parsed)), "too_few_tags"


def trim_span(text, start, end):
    """Strip punctuation from the edges of a span. Brackets are only stripped when unbalanced."""
    changed = True
    while changed and start < end:
        changed = False
        span = text[start:end]
        first, last = span[0], span[-1]
        if first in TRIM_ALWAYS:
            start, changed = start + 1, True
        elif first in CLOSER_OF and span.count(first) > span.count(CLOSER_OF[first]):
            start, changed = start + 1, True
        elif last in TRIM_ALWAYS:
            end, changed = end - 1, True
        elif last in OPENER_OF and span.count(last) > span.count(OPENER_OF[last]):
            end, changed = end - 1, True
    return start, end


def tags_to_spans(text, offsets, parsed_tags):
    """Merge word tags into character spans: a B- starts a span, following I- of the same
    category extend it, anything else ends it."""
    spans = []

    def close(item):
        if item is None:
            return
        category, start, end = item
        if TRIM_PUNCTUATION:
            start, end = trim_span(text, start, end)
        if end > start:
            spans.append({"start": start, "end": end, "label": category, "text": text[start:end]})

    current = None   # [category, start, end] of the span being built
    for (start, end), (prefix, category) in zip(offsets, parsed_tags):
        if prefix == "O":
            close(current)
            current = None
        elif prefix == "I" and current is not None and current[0] == category:
            current[2] = end
        else:   # "B-x", or an "I-x" that continues nothing (treated as the start of a span)
            close(current)
            current = [category, start, end]
    close(current)
    return spans


# =============================================================================
# STEP 4: METRICS
# =============================================================================

def safe_prf(tp, fp, fn):
    """Precision / recall / F1 from counts, returning 0 instead of dividing by zero."""
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "support": tp + fn, "tp": tp, "fp": fp, "fn": fn}


def evaluate_exact_entities(all_gold, all_pred):
    """Starter-script metric: micro / macro / per-label scores on character spans.
    A true positive needs the exact start, exact end AND exact label."""
    def key(span):
        return (span["start"], span["end"], span["label"])

    labels = sorted({s["label"] for row in all_gold for s in row} | {s["label"] for row in all_pred for s in row})
    total_tp = total_fp = total_fn = 0
    per_label = {}

    for label in labels:
        tp = fp = fn = 0
        for gold_row, pred_row in zip(all_gold, all_pred):
            gold_set = {key(s) for s in gold_row if s["label"] == label}
            pred_set = {key(s) for s in pred_row if s["label"] == label}
            tp += len(gold_set & pred_set)
            fp += len(pred_set - gold_set)
            fn += len(gold_set - pred_set)
        per_label[label] = safe_prf(tp, fp, fn)
        total_tp, total_fp, total_fn = total_tp + tp, total_fp + fp, total_fn + fn

    macro = {m: (sum(per_label[l][m] for l in labels) / len(labels) if labels else 0.0)
             for m in ("precision", "recall", "f1")}
    return {
        "exact_entity_micro": safe_prf(total_tp, total_fp, total_fn),
        "exact_entity_macro": macro,
        "per_label": per_label,
        "definition": "A true positive requires exact start offset, exact end offset, and exact label.",
    }


def leak_report(gold_labels, predicted_labels):
    """Document-level leak rate: how many documents would still expose real PII?

      * strict:    at least one gold span was not found EXACTLY (right type and exact boundaries)
      * redaction: at least one gold PII word was predicted "O", so it would stay visible if we
                   blanked out everything the model flagged (wrong type or boundaries don't matter)
    Only documents that contain at least one PII span are counted, since the others cannot leak.
    """
    n_docs, strict_leaks, redaction_leaks = 0, 0, 0
    docs_with = {c: 0 for c in CATEGORIES}   # documents containing at least one span of this category
    leaks_in = {c: 0 for c in CATEGORIES}    # ...of those, documents where >=1 such span was missed

    for gold, pred in zip(gold_labels, predicted_labels):
        gold_items = set(get_entities(gold))
        if not gold_items:
            continue
        n_docs += 1
        missed = gold_items - set(get_entities(pred))

        if missed:
            strict_leaks += 1
        if any(g != "O" and p == "O" for g, p in zip(gold, pred)):
            redaction_leaks += 1

        for category in {item[0] for item in gold_items}:
            docs_with[category] += 1
        for category in {item[0] for item in missed}:
            leaks_in[category] += 1

    print("\n=== DOCUMENT-LEVEL LEAK RATE ===")
    print(f"Documents containing PII: {n_docs}")
    summary = {"documents_with_pii": n_docs}
    if n_docs == 0:
        return summary

    summary["strict_leak_rate"] = strict_leaks / n_docs
    summary["redaction_leak_rate"] = redaction_leaks / n_docs
    print(f"Strict leak rate     (>=1 gold span not found exactly):   "
          f"{strict_leaks}/{n_docs} = {strict_leaks / n_docs:.1%}")
    print(f"Redaction leak rate  (>=1 PII word predicted as 'O'):     "
          f"{redaction_leaks}/{n_docs} = {redaction_leaks / n_docs:.1%}")
    print(f"Fully clean documents (strict):                           "
          f"{n_docs - strict_leaks}/{n_docs} = {(n_docs - strict_leaks) / n_docs:.1%}")

    print("\nStrict leak rate by category (documents where >=1 span of that type was missed):")
    summary["strict_leak_by_category"] = {}
    for category in CATEGORIES:
        if docs_with[category]:
            rate = leaks_in[category] / docs_with[category]
            summary["strict_leak_by_category"][category] = rate
            print(f"  {category:16}{leaks_in[category]:>5} / {docs_with[category]:<5} = {rate:.1%}")
    return summary


def show(item, tokens):
    label, start, end = item
    span = " ".join(tokens[start:end + 1])
    context = " ".join(tokens[max(0, start - 6):end + 7])
    print(f"  [{label}] '{span}'\n      context: ...{context}...")


# =============================================================================

def main():
    with open(PROMPT_PATH, "r", encoding="utf-8") as f:
        base_prompt = f.read().strip()
    client = make_client()

    # Same shuffle as evaluate_bert.py. The last SHOT_POOL_SIZE documents are reserved for few-shot
    # examples; the documents we score come from the front, so the two never overlap.
    data = load_dataset("nvidia/Nemotron-PII")
    test_data = data["test"].select_columns(["text", "spans"]).shuffle(seed=SHUFFLE_SEED)
    n_eval = len(test_data) - SHOT_POOL_SIZE
    shot_pool = test_data.select(range(n_eval, len(test_data)))
    eval_data = test_data.select(range(n_eval))
    if N_DEV:
        eval_data = eval_data.select(range(min(N_DEV, n_eval)))

    shots = pick_shots(shot_pool)
    examples_block = build_examples_block(shots)
    with open(EXAMPLES_PATH, "w", encoding="utf-8") as f:
        f.write(examples_block + "\n")
    print(f"Using {len(shots)} few-shot examples ({len(examples_block)} characters), saved to {EXAMPLES_PATH}")
    print(f"Model: {MODEL}   Documents to score: {len(eval_data)}")

    records, documents = [], []
    gold_labels, predicted_labels = [], []
    gold_spans_all, pred_spans_all = [], []
    status_counts = {}

    for i, row in enumerate(eval_data):
        text = row["text"]
        words, offsets = split_words(text)
        prompt = build_prompt(base_prompt, examples_block, text)

        # Ask the model, then turn its answer into one (prefix, category) per word.
        raw, status = "", "ok"
        try:
            raw = call_llm(client, prompt)
        except RuntimeError as exc:
            status = "api_error"
            print(f"  doc {i}: {exc}")

        parsed = [("O", None)] * len(words)   # fallback: predict "not PII" everywhere
        if status == "ok":
            try:
                parsed, status = fit_length([parse_tag(t) for t in extract_tags(raw)], len(words))
            except Exception:
                status = "parse_error"
        status_counts[status] = status_counts.get(status, 0) + 1

        pred_spans = tags_to_spans(text, offsets, parsed)
        gold_spans = gold_char_spans(row)

        # Convert both to BERT's regex-word BIO tags with the SAME function, so tokens line up.
        gold_row = create_bio_labels(row)
        pred_row = create_bio_labels({"text": text, "spans": str(pred_spans)})

        documents.append({"tokens": gold_row["tokens"]})
        gold_labels.append(gold_row["bio_labels"])
        predicted_labels.append(pred_row["bio_labels"])
        gold_spans_all.append(gold_spans)
        pred_spans_all.append(pred_spans)
        records.append({
            "index": i, "text": text, "status": status,
            "gold_entities": gold_spans, "predicted_entities": pred_spans,
            "raw_model_response": raw,
        })
        if (i + 1) % 10 == 0 or i + 1 == len(eval_data):
            print(f"Processed {i + 1}/{len(eval_data)}", flush=True)

    # Save every prediction (and the raw model reply) so results can be inspected later.
    with open(PREDICTIONS_PATH, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    gold_item_count = sum(1 for labels in gold_labels for label in labels if label.startswith("B-"))
    print(f"\nDocuments tested: {len(documents)}   Gold PII items: {gold_item_count}")
    print("Model answer status:", status_counts)
    print("  ok = one tag per word | too_many_tags / too_few_tags = miscounted (tags after the miscount are shifted)")
    print("  parse_error = reply was not a readable list | api_error = request failed (scored as 'no PII found')")

    # Token-level metrics ignore B-/I- (so "B-email" and "I-email" both count as "email").
    flat_gold = [l if l == "O" else l[2:] for labels in gold_labels for l in labels]
    flat_predictions = [l if l == "O" else l[2:] for labels in predicted_labels for l in labels]

    print("\n=== TOKEN LEVEL (per category) ===")
    print(token_report(flat_gold, flat_predictions, labels=CATEGORIES, digits=4, zero_division=0))

    print("=== SPAN LEVEL (exact match, per category) ===")
    print(span_report(gold_labels, predicted_labels, digits=4, zero_division=0))

    leak = leak_report(gold_labels, predicted_labels)

    # Exact-entity metrics on character offsets (kept from the starter script).
    exact = evaluate_exact_entities(gold_spans_all, pred_spans_all)
    micro, macro = exact["exact_entity_micro"], exact["exact_entity_macro"]
    print("\n=== EXACT ENTITY LEVEL (character offsets; start, end and label must all match) ===")
    print(f"Micro precision: {micro['precision']:.4f}")
    print(f"Micro recall:    {micro['recall']:.4f}")
    print(f"Micro F1:        {micro['f1']:.4f}")
    print(f"Macro F1:        {macro['f1']:.4f}")
    print(f"{'label':18}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}")
    for label, m in exact["per_label"].items():
        print(f"{label:18}{m['precision']:>10.4f}{m['recall']:>10.4f}{m['f1']:>10.4f}{m['support']:>10}")

    # Confusion matrix: rows are gold labels, columns are predicted labels.
    matrix_labels = CATEGORIES + ["O"]
    short_names = ["first", "last", "email", "street", "phone", "dob", "company", "other", "none"]
    matrix = confusion_matrix(flat_gold, flat_predictions, labels=matrix_labels)

    print("\n=== CONFUSION MATRIX (token level; rows = gold, columns = predicted) ===")
    print(f"{'':>9}" + "".join(f"{name:>9}" for name in short_names))
    for name, row in zip(short_names, matrix):
        print(f"{name:>9}" + "".join(f"{count:>9}" for count in row))

    # Pick the shortest document with at least three PII items as a readable example.
    example_index, shortest_length = 0, None
    for i, document in enumerate(documents):
        item_count = sum(1 for label in gold_labels[i] if label.startswith("B-"))
        if item_count >= 3 and (shortest_length is None or len(document["tokens"]) < shortest_length):
            example_index, shortest_length = i, len(document["tokens"])

    print("\n=== EXAMPLE INPUT ===")
    print(eval_data[example_index]["text"])
    print("\n=== EXAMPLE OUTPUT ===")
    print(f"{'token':22}{'gold':20}predicted")
    for token, gold, prediction in zip(
        documents[example_index]["tokens"], gold_labels[example_index], predicted_labels[example_index]
    ):
        mark = "   <-- wrong" if gold != prediction else ""
        print(f"{token:22}{gold:20}{prediction}{mark}")

    # Compare exact spans to find false positives (predicted but not gold)
    # and false negatives (gold but not predicted).
    false_positives, false_negatives = [], []
    for document, gold, predictions in zip(documents, gold_labels, predicted_labels):
        gold_items = set(get_entities(gold))
        predicted_items = set(get_entities(predictions))
        for item in predicted_items - gold_items:
            false_positives.append((item, document["tokens"]))
        for item in gold_items - predicted_items:
            false_negatives.append((item, document["tokens"]))

    # Fixed seed -> the same samples are shown on every run.
    import random
    random.seed(42)

    print(f"\n=== FALSE POSITIVES ({len(false_positives)} total, showing up to {N_SAMPLES}) ===")
    for item, tokens in random.sample(false_positives, min(N_SAMPLES, len(false_positives))):
        show(item, tokens)

    print(f"\n=== FALSE NEGATIVES ({len(false_negatives)} total, showing up to {N_SAMPLES}) ===")
    for item, tokens in random.sample(false_negatives, min(N_SAMPLES, len(false_negatives))):
        show(item, tokens)

    # Save the headline numbers.
    token_p, token_r, token_f, _ = precision_recall_fscore_support(
        flat_gold, flat_predictions, labels=CATEGORIES, average="micro", zero_division=0
    )
    metrics = {
        "model": MODEL,
        "mode": "few_shot",
        "n_shots": len(shots),
        "documents_evaluated": len(documents),
        "response_status_counts": status_counts,
        "token_level_micro": {"precision": float(token_p), "recall": float(token_r), "f1": float(token_f)},
        "span_level_micro": {
            "precision": precision_score(gold_labels, predicted_labels),
            "recall": recall_score(gold_labels, predicted_labels),
            "f1": f1_score(gold_labels, predicted_labels),
        },
        "document_leak": leak,
        "exact_entity": exact,
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print(f"\nPredictions saved to: {PREDICTIONS_PATH}")
    print(f"Metrics saved to:     {METRICS_PATH}")


if __name__ == "__main__":
    main()
