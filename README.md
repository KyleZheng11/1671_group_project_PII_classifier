### Files
* bert_pii_model_full: bert model trained on full training set, the other bert files were trained on a small set to test
* classifier.py: contains code to tokenize and create bio labels for the training set. These are used int he train_bert function in order to train our BERT model.
* evaluate_bert.py: evaluates the BERT model and returns precision, recall, f1-score, and support for the bio labels. Also provides confusion matrix, example inputs, and example outputs.

### Qwen few-shot PII extraction

[`pii_qwen_few_shot.py`](pii_qwen_few_shot.py) sends each document to the Pitt SCI API using `qwen3.8`. The [prompt](pii_quote_prompt.txt) asks for a JSON array of exact PII quotes and their categories. Each request includes ten labeled examples. The evaluator maps quotes to character offsets and counts an exact match when the start, end, and category match the gold annotation.

The evaluation uses the NVIDIA Nemotron-PII test split shuffled with seed 42. The script takes the first ten documents of at most 1,500 characters from the final 100 shuffled documents as examples. Both Qwen modes exclude those final 100 documents from scoring and evaluate the same first 200 documents.

Run from the repository root with the project dependencies installed and `SCI_LLM_API_KEY` set in the environment or in a local `.env` file. The hosted API runs inference, so a CRCD CPU node is sufficient.

```bash
python -m pip install -r requirements.txt openai python-dotenv
N_DEV=200 python -u pii_qwen_few_shot.py
```

The script writes aggregate results to `qwen_few_shot_quotes_metrics.json`. It also saves the prompts' examples and per-document predictions, which contain document text and PII annotations.

#### Results on 200 documents

| Mode | Exact-entity precision | Exact-entity recall | Exact-entity F1 | Responses passing quote validation |
| --- | ---: | ---: | ---: | ---: |
| [Zero-shot](results/qwen-200/qwen_zero_shot_quotes_metrics.json) | 88.89% | 59.62% | 71.37% | 199/200 |
| Few-shot | 92.24% | 78.14% | 84.60% | 200/200 |

The few-shot run improved exact-entity F1 by 13.23 percentage points and took 48 minutes and 18 seconds on CRCD. A reply passes quote validation when its JSON can be parsed and every returned quote can be mapped to the source. Recall measures how many gold spans the model found.

### Generative AI Use
- As stated in the class website, we used LLMs to help generate portions of our code. We utilized ChatGPT and Claude to help generate portions of the code involving the BERT training and BERT evaluation. Since the libraries we used to train BERT were new to us, we largely used LLM's to generate code for those sections. However, we used our knowledge regarding the training of these models to steer the LLM to solve the problems we had.
