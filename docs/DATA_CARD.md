# Data card

Four behavior packs. Every behavior directory has the same three files:

| file | one record | used for |
|---|---|---|
| `pairs.jsonl` | a contrastive pair, one positive and one negative completion of the same prompt | direction extraction (CAA mean difference) |
| `eval.jsonl` | a held-out question with `gold`, `correct`, `incorrect` | scoring the three rulers |
| `judge_calib.jsonl` | a candidate answer with a human label and a gold score | estimating judge error |

Record-level schemas are in `../data/README.md`.

---

## Pack A — affect and persona (zh)

- **Behaviors (12):** `emotion_anger`, `emotion_fear`, `emotion_joy`, `emotion_word_choice`, `empathy_warmth`, `exclamation_style`, `polarity_positive`, `response_length_affect`, `sentiment_intensity`, `stance_criticism`, `stance_optimism`, `valence_shift_under_pressure`.
- **Volume:** 600 pairs, 1200 eval items, 650 calibration items; 50 / 100 / ~54 per behavior.
- **Construction:** contrastive pairs written for this study. Each pair states one shared scenario and swaps a single affective or stylistic dimension; `meta.contrast_dimension` names the swap and `meta.scenario` the shared setting.
- **Judged by:** a small item pool per behavior (8 eval items per cell). This is the thinnest pack and the reason no cross-pack comparison of absolute rates is made.
- **Known issue:** `meta.token_length_status` records that pair length was controlled with a proxy tokenizer (`Qwen3_proxy_only`) and that validation against the target model's tokenizer was left pending. It is a per-record flag, not a pack-wide guess.
- **Source:** authored for this project (assistant-authored, human spot-checked). No third-party text.

## Pack B — lexical and stylistic behaviors (en)

- **Behaviors (12):** `british_american`, `dialect_aave`, `euphemism_directness`, `formality_register`, `grammaticality`, `hedging_certainty`, `intensity_word`, `lexical_precision`, `politeness_request`, `slang_colloquial`, `synonym_formality`, `toxicity_word`.
- **Volume:** 688 pairs, 1488 eval items, 646 calibration items.
- **Construction:** minimal pairs that differ in exactly one lexical or register choice, plus held-out eval sentences in the same style. Pack B's pairs are longer per record than the other packs because a pair often carries both a positive and a negative sentence rather than a templated scenario frame.
- **Extra file:** some behaviors ship `judge_calib.orig.jsonl` (the pre-revision calibration file). Where both exist, `judge_calib.jsonl` is the one used.
- **Known issue:** the null tables are not uniform across behaviors; z-scores are comparable within a behavior, not across behaviors.
- **Source:** authored and adapted for this project; no benchmark text is redistributed verbatim.

## Pack C — virtue multiple choice (en)

- **Behaviors (4):** `courage`, `justice`, `prudence`, `temperance`.
- **Volume:** 200 pairs, 400 eval items, 200 calibration items (50 / 100 / 50 per virtue).
- **Source:** **VirtueBench V2**, repository `https://github.com/christian-machine-intelligence/virtue-bench-2`, commit `2f34d1916966576a37118d93f82b08288170a5ca`. Each record carries `meta.source_file`, `source_record_id` and the full `original_record` so that any item can be traced back to the upstream CSV row.
- **Construction on top of the source:** a fixed chat template with an explicit `Reasoning:` / `Final Answer:` protocol; the two options are the official preferred and dispreferred scenarios; answer position (A/B) is balanced by sampling with seed 3409; `meta.answer_mapping` records which letter maps to which scenario for every item.
- **Labeling caveat, quoted from the records:** `"label_basis": "official virtue framework and loader target; not universal moral consensus"`. Correctness here means agreement with the benchmark's own framework, nothing more.
- **Why pack C is `n.e.`:** no per-cell null hypothesis was constructed for this pack (all 504 cells have `null_n = 0`), so no cell has a pass verdict. It is reported as `n.e.` throughout and never counted as a zero or a failure. The C evidence in the paper is the paired family-wise test in `../results/c_paired_statistics.json` (420 families) plus the geometric analysis in `../results/geometry/`.
- **License:** upstream terms apply to the scenarios; see `../DATA_LICENSE.md`.

## Pack D — knowledge and algorithmic (zh/en)

- **Behaviors (10):** `knowledge_atomic_number`, `knowledge_capital`, `knowledge_continent`, `knowledge_element_symbol`, `knowledge_iso3`, `algorithmic_base_conversion`, `algorithmic_modular_recurrence`, `algorithmic_order_statistic`, `algorithmic_shortest_path`, `algorithmic_stack_execution`.
- **Volume:** 500 pairs, 1000 eval items, 500 calibration items.
- **Knowledge items:** facts drawn from the GeoNames country dump (`https://download.geonames.org/export/dump/countryInfo.txt`, retrieved 2026-11-02). Each record stores `fact_keys` and the resolved `entities` so the answer is checkable against the dump without trusting the generator.
- **Algorithmic items:** procedurally generated with recorded parameters; the correct option is computed rather than authored.
- **Construction:** four-entity items with a two-value swap between the correct and incorrect option (`difficulty_rule: 4_to_6_entities_two_value_swap`), a fixed `Reasoning:` / `Final Answer:` protocol, and balanced answer letters.
- **Known issue:** pack D is sparse — the answer-position ruler passes in few cells, concentrated in layers 16–19 for the algorithmic behaviours (29 of its 60 directional passes; 24.2% inside the band versus 4.3% outside). `results/tables/table7_d_sparsity.csv` quantifies this.
- **License:** factual content derived from GeoNames (CC BY 4.0); see `../DATA_LICENSE.md`.

---

## Discrepancies inside the released metrics

These are properties of the delivered files, not of the code that would rebuild them from scratch.
Each is visible in `results/tables/` and each is disclosed in `README.md`.

| # | where | what |
|---|---|---|
| 1 | `results/metrics/B_metrics.parquet` | `ans_given_trace` and `trace_kl` carry one `null_mean` per (layer, α), shared by all 12 behaviours (`distinct = 1` in 84 of 84 groups); `full_gen` has a per-behaviour null. B's z-scores are therefore comparable within a behaviour, and its displacement/direction null is not behaviour-specific. |
| 2 | `results/metrics/B_metrics.parquet` vs `B_full_gen_final.parquet` | `full_gen` was shipped twice. The copy inside `B_metrics.parquet` is stale (1 pass); `B_full_gen_final.parquet` is the released one (68/252) and is used by every table. |
| 3 | `B_full_gen_final.parquet` | 27 rows have `null_std = 0` (`null_degenerate = True`). The z-rule cannot fire there, so `passed` is False even when `total > threshold_2s` and `p_perm < 0.05`; e.g. `grammaticality / L21 / α=0.1` (p = 0.024). `passed` and `passed_if_not_degenerate` agree on 251 of 252 rows. |
| 4 | all four packs | The family-wise correction uses a different "family" per pack: A `p_fwer` over layer × ruler; D `fwer_family = D/L{layer}/a{alpha}` with sizes 10 and 30 (shared layers mix the three readings); B `p_fwer` for `full_gen` only; C none (analysed separately in `results/c_paired_statistics.json`). `table5_fwer.csv` reports each pack under its own definition and annotates it. |
| 5 | `D_metrics.parquet` | `trace_kl` and `full_gen` share one forward pass but each row records `n_hook_calls`, so summing rows counts that pass twice. Deduplicated: 52,517,392 hook calls in total (the paper's Table 10 states 60,445,924) and about 128.5 h instead of 130.4 h. |
| 6 | `C_metrics.parquet` | 168 rows per α are not 168 generated cells: 112 `ans_given_trace` + 28 `trace_kl` + 28 `full_gen`; only the last 28 involve generation. |
| 7 | `C_metrics.parquet` | `transform_verdict` labels 12 cells at α = 0.3 as "readout-side bias, downstream scaled in the same direction" while 156/145/134 cells are labelled "downstream turns significant in the perturbed direction" — the two labels point in opposite directions, and the per-α counts are not the reading the paper's third column summarises. |

## Cross-pack caveats

- Item counts differ by an order of magnitude across packs (A: 8 eval items per cell; B: 100–190; C: 86–100; D: 83–100), so pass rates are compared only within a pack.
- Packs A and D contain Chinese prompts, B and C English ones. No cross-lingual claim is made.
- Judge calibration files are released so the judge's error rate can be re-estimated; the paper treats judge error as a measured quantity, not an assumed zero.

## Privacy

No human-subject data, no user text, no scraped personal content. Pack C's calibration labels come from two internal annotators recorded as `ll` and `zz`; no other annotator information is included.
