# Reproduction guide

Two levels of reproduction. Level 1 needs no GPU and no model download and takes about a minute; it regenerates every number and table in the paper from the released aggregated metrics. Level 2 re-runs the grid from scratch on a GPU.

---

## Environment

| item | value |
|---|---|
| Python | 3.10+ (tested on 3.11) |
| CPU-only level | `numpy`, `pandas`, `pyarrow` |
| GPU level adds | `torch>=2.0` (CUDA build), `transformer-lens==2.11.0`, `transformers>=4.40`, `accelerate>=0.30`, `safetensors` |
| Model | `Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, bf16 |
| Seed | 3407 for run seeds; null directions use the per-cell seed recorded in the metrics |
| Hardware observed | one 24 GB GPU is sufficient for the 1.5B model |

The exact package versions used to produce the released metrics were `pandas 2.3.3`, `numpy 2.3.5`, `pyarrow` matching pandas 2.x. Rates are reported to three decimals; the CSVs carry full float precision, so a different pandas build may differ in the last digit but not in any reported figure.

---

## Level 1 — regenerate every table (CPU)

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas pyarrow pyyaml
python -m src.harness.run --self-test
python -m src.harness.golden --static
python -m src.analysis.make_tables
```

`--self-test` runs the engine's invariant checks without a model and must end with `harness self-test: PASS`. It covers, among others, F-23 (a run reporting zero hook calls is rejected), the guard against undeclared output columns, the rule that extrapolated columns are written on the first row only, and that the HF backend refuses hook-dependent readings instead of silently returning zeros.

`--static` compares the shipped metrics against the shipped tables and must print `PASS (11/11)`.

`make_tables` writes ten files to `results/tables/`. The values below are what you should see; they are what the paper prints.

**Table 1 — pass counts over the 7 comparison layers**

| pack | `kl` | `ans` | `fg` |
|---|---|---|---|
| A | 180 / 252 | 156 / 252 | 37 / 252 |
| B | 194 / 252 | 227 / 252 | 68 / 252 |
| C | n.e. (84 cells, `null_n = 0`) | n.e. | n.e. |
| D | 82 / 210 | 12 / 210 | 7 / 210 |

**Table 2 — expression conditional on movement ∧ targeting**

| pack | both cells | both → `fg` passes | rest cells | rest → `fg` passes |
|---|---|---|---|---|
| A | 128 | 27 (21.1%) | 124 | 10 (8.1%) |
| B | 183 | 58 (31.7%) | 69 | 10 (14.5%) |
| D | 7 | 1 | 203 | 6 (3.0%) |

C is absent by construction: with no per-cell null there is no `passed` column to condition on.

**Table 4b — pooled pass rate by α**

Pooled over the three readings at a fixed α, on the seven comparison layers: 3 rulers × 84
layer-behaviour pairs = 252 cells per (pack, α). This is the aggregation the paper's dose
sentence quotes ("A from 43.3% to 55.2%, B from 62.7% to 65.1%, D from 14.8% to 17.6%").
The CSV also carries `not_evaluated`, so C's 84 cells at each α are not mistaken for a measured 0%.

| pack | α = 0.03 | α = 0.10 | α = 0.30 | cells |
|---|---|---|---|---|
| A | .433 (109) | .496 (125) | .552 (139) | 252 |
| B | .627 (158) | .663 (167) | .651 (164) | 252 |
| C | n.e. | n.e. | n.e. | 84, `not_evaluated = 84` |
| D | .148 (31) | .157 (33) | .176 (37) | 210 |

The cell count differs by pack because the behaviour count does: A and B have 12 behaviours
(12 × 7 × 3 readings = 252), D has 10 (210), C has 4 (84, all `not_evaluated`).

**Table 7 — pack D directional occupancy**

Band L16–19 (the window burned into Figure 3 and used in §5.3 and App. B.4): 29 of the 60
directional passes inside the band, over 4 layers × 30 behaviours = 120 cells (24.2%); 31 of
720 cells outside (4.3%).

**Table 5 — family-wise significant cells (F-28)**

A: `kl` 20/252, `ans` 145/1008, `fg` 13/252. B: `fg` 39/252 only — the delivered table's `passed_fwer` column is False in every row for `kl` and `ans`, so the CSV marks those two rows "column present but all False" rather than reporting a zero. C: no FWER column, evidenced geometrically in `results/geometry/C_summary.json`. D: `kl` 10/210, `ans` 13/840, `fg` 0/210.

**Table 8 — pack C geometry**

Split-half layers reaching cos ≥ 0.5, out of 4 virtues × 28 layers: 0/112 (original, unweighted), 111/112 (A/B equal-weighted), 112/112 (symmetrized). Cross-virtue mean cosine over layers 0–9 / 10–15 / 16–27: 0.913 / 0.931 / 0.848 raw, 0.948 / 0.959 / 0.873 symmetrized.

**Table 9 — pack C family-wise tests**

420 paired family-wise tests; 0 with `positive_p_fwer < 0.05`; exactly one two-sided significant cell — temperance, L15, α = 0.3, `full_gen`, p = 0.0004, direction negative (family size 84). Input: `results/c_paired_statistics.json`.

If a number disagrees, the released parquet files are the ground truth; `docs/CLAIMS.md` says which file backs which claim.

---

## Level 2 — re-run the grid (GPU)

### 2.1 Sanity-check a config offline

```bash
python -m src.harness.run --config configs/B.yaml --smoke --backend mock --n-pairs 4 --out /tmp/smoke
```

This exercises config parsing, grid enumeration, the mock backend and table writing, with no model and no GPU. It ends by printing the number of rows produced and the number carrying an error. Pack B additionally needs `pilot_work/groups.jsonl`, which ships with the repository.

### 2.2 Run one pack

```bash
python -m src.harness.run --config configs/A.yaml --backend tl --run --out runs/A
```

`--backend tl` loads the model through TransformerLens hooks; `--backend hf` loads it through plain
transformers and supports only `hidden`, `rms` and `generate`. The two hook-dependent readings
(`ans_given_trace`, `trace_kl`) need the hook path, so `--backend hf` is stopped in preflight with a
message rather than producing a table of zeros. Direction extraction is the CAA mean difference over
the pack's `pairs.jsonl`; injection is applied at all positions; α is expressed relative to the
layer's RMS residual norm, so the same α means the same relative perturbation at different layers
and in different packs.

One process walks one config: the sharded scheduler that produced the delivered 4,788-cell grid is
not part of this repository, so a full re-run means re-sharding around this driver or running it for
a long time on one GPU.

The run builds the per-cell null table before scoring: each cell gets its own set of random directions (40 by default, and the harness refuses fewer than 20 — F-10), from which `null_mean`, `null_std` and the permutation p-value are derived. Nothing downstream needs the model again.

### 2.3 Validate the outputs

```bash
python -m src.harness.check config --config configs/A.yaml
python -m src.harness.check table runs/A/metrics.parquet --expect-rulers trace_kl ans_given_trace full_gen
python -m src.harness.check coverage --config configs/A.yaml
```

`check table` enforces column presence, the declared-ruler set and the bookkeeping invariants (`n_hook_calls > 0`, cell counts, null width). `check coverage` reports which grid points exist and which are missing, which is the fastest way to see whether an interrupted run can be resumed.

### 2.4 Re-derive the tables

Point `src/analysis/make_tables.py` at the new metrics (edit `MET` or copy the files into `results/metrics/`), then rerun `python -m src.analysis.make_tables`.

---

## What is deliberately not shipped

Per-sample generations. The full grid produces several hundred GB of `outputs.jsonl`; the released per-cell aggregates contain everything the paper reports and keep the repository at ~21 MB. Consequences a re-user should know:

- The judge cannot be re-scored on the original text, only re-calibrated on `judge_calib.jsonl`.
- Pack B's per-behavior z-scores cannot be recomputed from a single pooled null, because the null versions differ by behavior; the released metrics already carry the per-cell null used.
- Pack C's `n.e.` cells cannot be turned into pass/fail without rebuilding a null table, which requires the model.

---

## Reproducibility notes

- All randomness is seeded: run seed 3407, null directions seeded per cell and recorded.
- `--self-test` also verifies that two draws with the same seed produce bitwise-identical directions, so a seed is sufficient to reproduce a null table.
- The `schema.assert_bitwise_equal` helper is what we used to compare tables across machines; it is exposed for reviewers who want to check a rerun against `results/metrics/`.
