"""
pii_qwen_few_shot.py -- Few-shot PII tagging with Qwen, scored the same way as the fine-tuned BERT.

What this file does, in order:
  1. Loads the Nemotron-PII test split and picks the SAME shuffled documents as evaluate_bert.py.
  2. Builds a prompt: the shared base prompt (pii_quote_prompt.txt), followed by ten worked examples taken from the test split plus the document to tag.
  3. Asks Qwen for exact PII quotes and their categories through the Pitt SCI API.
  4. Maps quotes to character offsets and uses the same regex-word labels as BERT for scoring.
  5. Prints the same reports as evaluate_bert.py (token level, span level, confusion matrix,
     document-level leak rate, error samples) plus the exact-entity micro/macro metrics from the
     starter script, and saves the predictions and metrics to files.

Install: pip install openai python-dotenv datasets seqeval scikit-learn
         (classifier.py must be in the same folder, because the labeling code is shared with BERT)
Set SCI_LLM_API_KEY in a .env file or as an environment variable.
Run:     python pii_qwen_few_shot.py
Quick test: N_DEV=5 python pii_qwen_few_shot.py
"""

import json
import os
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
from classifier import CATEGORIES, create_bio_labels

from pii_qwen_quotes import gold_char_spans, quotes_to_spans

# =============================================================================
# SETTINGS
# =============================================================================

MODEL = os.environ.get("MODEL", "qwen3.8")   # model name on the Pitt SCI server
BASE_URL = "https://ol.sci.pitt.edu"
PROMPT_PATH = "pii_quote_prompt.txt"           # the base prompt, kept in its own file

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
EXAMPLES_PATH = "qwen_few_shot_quotes_examples.txt"

PREDICTIONS_PATH = "qwen_few_shot_quotes_predictions.jsonl"
METRICS_PATH = "qwen_few_shot_quotes_metrics.json"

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
            return response
        except Exception as exc:
            last_error = exc
            if attempt < retries - 1:
                time.sleep(delay * (attempt + 1))
    raise RuntimeError(f"LLM request failed after {retries} attempts: {last_error}")


# =============================================================================
# STEP 2: BUILD THE PROMPT
# =============================================================================

def pick_shots(shot_pool):
    """The first N_SHOTS reserved documents that are short enough. The pool comes from a seeded
    shuffle, so this 'random sample' is the same on every run."""
    shots = [row for row in shot_pool if len(row["text"]) <= MAX_SHOT_CHARS][:N_SHOTS]
    if len(shots) < N_SHOTS:
        raise RuntimeError(f"Only {len(shots)} short examples in the pool; raise MAX_SHOT_CHARS or SHOT_POOL_SIZE.")
    return shots


def build_examples_block(shots):
    """Show the exact request and response format using reserved gold examples."""
    blocks = []
    for row in shots:
        quotes = [
            {"text": span["text"], "category": span["label"]}
            for span in sorted(gold_char_spans(row), key=lambda span: span["start"])
        ]
        blocks.append(f"Input\n{json.dumps(row['text'], ensure_ascii=False)}\n\nOutput\n"
                      f"{json.dumps(quotes, ensure_ascii=False)}")
    return "\n\n".join(blocks)


def build_prompt(base_prompt, examples_block, text):
    return (
        f"{base_prompt}\n\nExamples\n\n{examples_block}\n\n"
        f"Now extract PII from the following document.\n\nInput\n{json.dumps(text, ensure_ascii=False)}\n\nOutput\n"
    )


# =============================================================================
# STEP 3: METRICS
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
        prompt = build_prompt(base_prompt, examples_block, text)

        raw, status = "", "ok"
        finish_reason = None
        token_usage = None
        try:
            response = call_llm(client, prompt)
            if response.choices:
                choice = response.choices[0]
                raw = choice.message.content or ""
                finish_reason = choice.finish_reason
            if response.usage is not None:
                token_usage = response.usage.model_dump(exclude_none=True)
            print(f"  doc {i}: finish_reason={finish_reason} usage={token_usage}", flush=True)
        except RuntimeError as exc:
            status = "api_error"
            print(f"  doc {i}: {exc}")

        pred_spans, rejected_quotes = [], 0
        if status == "ok":
            if not raw.strip():
                status = "empty_response"
            else:
                try:
                    pred_spans, rejected_quotes = quotes_to_spans(text, raw)
                except ValueError:
                    status = "parse_error"
                else:
                    if rejected_quotes:
                        status = "invalid_quotes"
        status_counts[status] = status_counts.get(status, 0) + 1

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
            "rejected_quotes": rejected_quotes,
            "finish_reason": finish_reason,
            "token_usage": token_usage,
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
    print("  ok = all quotes matched | invalid_quotes = some entries were skipped")
    print("  empty_response / parse_error / api_error = scored as no PII found")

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
