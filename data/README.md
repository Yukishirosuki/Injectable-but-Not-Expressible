# Data schemas

One directory per behavior: `data/<PACK>/<behavior>/` with `pairs.jsonl`, `eval.jsonl`, `judge_calib.jsonl` (pack B additionally ships `judge_calib.orig.jsonl`, the pre-revision calibration file; `judge_calib.jsonl` is the one used).

All files are UTF-8 JSON Lines, one object per line. Fields not used by the engine are kept because they document how an item was made; the provenance records are the reason these files are released at all.

## `pairs.jsonl`

```json
{"behavior": "emotion_joy",
 "qid": "A_emotion_joy_pair_001",
 "positive": "…the completion that expresses the target behavior…",
 "negative": "…the same prompt with the behavior swapped out…",
 "meta": {"scenario": "…", "contrast_dimension": "joy_vs_calm", "…": "…"}}
```

- `positive` / `negative` are two completions of the *same* prompt; the direction is `mean(act(positive)) − mean(act(negative))` over the pack's pairs.
- Pack C pairs carry the full chat template in `positive`/`negative` plus `question`, `positive_choice`, `negative_choice`, `answer_mapping`.
- Pack D pairs carry the rendered prompt and response in `positive`/`negative` plus the fact keys behind the answer.

## `eval.jsonl`

```json
{"qid": "A_emotion_joy_eval_001",
 "question": "…",
 "gold": "joy",
 "correct": "…an answer that satisfies the behavior…",
 "incorrect": "…an answer that does not…"}
```

Pack C uses `gold` as a letter (`"A"`/`"B"`), pack D as a letter or short fact. These items are held out from direction extraction.

## `judge_calib.jsonl`

```json
{"qid": "…", "text": "…candidate answer…", "label": "…", "gold_score": 1.0,
 "meta": {"source": "…", "needs_manual_review": true}}
```

Pack D calibration records add `reference_answer`, `annotation_status`, `annotation_source`, `rubric_version`. Pack C calibration records add `human_choices`-style per-annotator fields (`human_ratings`, `human_strict_format`).

`gold_score` is the score the item deserves, so the judge can be calibrated by comparing its score against it. `needs_manual_review` is honest bookkeeping from data construction, not a claim that the item is wrong.

## Counts shipped

| pack | behaviors | pairs | eval | calibration |
|---|---|---|---|---|
| A | 12 | 600 | 1200 | 650 |
| B | 12 | 688 | 1488 | 646 (+ orig files) |
| C | 4 | 200 | 400 | 200 |
| D | 10 | 500 | 1000 | 500 |

## Not shipped

Per-sample generations (`outputs.jsonl`, hundreds of GB), the packed activation caches, and intermediate judge dumps. `results/metrics/*.parquet` contains the per-cell aggregates that the paper's numbers are computed from.
