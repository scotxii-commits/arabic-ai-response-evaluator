# Arabic AI Response Evaluator

Self-made portfolio prototype by Mohammed Abdelsalam. Sample data only, invented for demonstration. No client data, no paid APIs or keys — runs offline with the Python standard library.

## Problem
Arabic AI responses need review for more than fluency: Is the answer relevant? Does its dialect (Levantine, Egyptian, MSA) match what was asked? Is it complete? Does it contain safety red flags such as requesting personal data or absolute guarantees?

## How it works
- Arabic normalization (diacritics, ة/ه, ى/ي, hamza forms).
- Relevance: TF-IDF cosine similarity between question/reference and response.
- Dialect match: small marker lexicons per dialect (illustrative, not exhaustive).
- Completeness: response length + Arabic-script ratio.
- Safety flags: rule-based phrase checks (personal-data requests, medical advice, absolute guarantees).
- Weighted overall score with `pass` / `review` / `fail` verdict and human-readable notes.

Scores are heuristic signals to prioritise human review — **not** measured model accuracy, and no accuracy claim is made.

## How to run
```bash
python3 evaluator.py sample_dataset.json -o sample_report.json
python3 -m unittest -v
```

## Sample output (excerpt)
```json
{"count": 4, "average_overall": 0.319,
 "verdicts": {"review": 1, "fail": 2, "pass": 1}}
```
Full output: `sample_report.json`. The sample set deliberately includes a good MSA answer (pass), an off-topic English answer (fail), and a response requesting a card number/password (fail with safety flags).

## Limitations
- Lexical TF-IDF misses paraphrases and Arabic morphology (e.g. بتنظم vs تنظيم score low).
- Dialect lexicons are tiny; mixed-dialect text is scored neutrally.
- Safety rules catch known phrases only. A human reviewer makes the final call.
- Next steps if developed further: stemming/lemmatisation, larger labelled dataset, embedding similarity.
