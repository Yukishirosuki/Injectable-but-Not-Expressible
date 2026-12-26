# Claim → artifact map

Every quantitative sentence in the paper resolves to one of the files below. Commands assume the repository root as working directory and `python` with `numpy`/`pandas`/`pyarrow` installed.

## §4.1 Expression is the bottleneck

| claim | artifact | how to check |
|---|---|---|
| Seven-layer pass rates A .714/.619/.147, B .770/.901/.270, D .390/.057/.033 | `results/tables/table1_three_rulers.csv` | `passed / cells` per row |
| 95% Wilson interval on `fg`: A [.108, .196], B [.219, .328], D [.016, .067] | same file, `wilson_lo` / `wilson_hi` | — |
| Median z of the signed ruler: A 3.69 / 3.05 / 0.68, B 5.64 / 10.17 / 1.28 | `results/tables/table3_median_z.csv` | per pack, per ruler |
| 28-layer `ans` rates .5635 (A) / .8433 (B) / .0714 (D) | `results/metrics/{A,B,D}_metrics.parquet` | `df[df.ruler=="ans_given_trace"].groupby("alpha").passed.mean()` over all 28 layers |
| Figure 1 (three rulers, random floor dashed, C marked n.e.) | `figures/Fig2_rulers.png` | regenerated from table 1 plus the D-pack floor rates below |

Random-floor rates quoted for D (3.2% `ans`, 2.4% `fg`, 4.7% `kl`) are leave-one-out estimates computed on pack D's null tables; they are properties of the null distribution, and the per-cell `null_mean` / `null_std` in `D_metrics.parquet` are the inputs.

## §4.2 The order is not a staircase

| claim | artifact |
|---|---|
| Movement ≥ targeting ≥ expression in every pack | `table1_three_rulers.csv` |
| Onset of the `ans` profile: merged A L8 / B L3, at α = 0.3 A L7 / B L2; thresholds 20/30/40% give A 7/8/9 and B 2/3/4 | `table6_onset.csv` |
| Whole-grid overview, 38 behaviors × 28 layers | `figures/Fig5_matrix.png` |

## §4.3 Expression cannot be derived from the first two rulers

| claim | artifact |
|---|---|
| P(`fg` passes \| `kl` and `ans` both pass) = 21.1% (A), 31.7% (B), 3.0% (D); the rest of the cells pass at 8.1% / 14.5% / 3.0% | `table2_conditional.csv` |
| Family-wise counts: A 20/145/13, B `fg` 39/252, D 10/13/0 | `table5_fwer.csv` |
| C contributes no positive family-wise cells; one two-sided significant cell at temperance / L15 / α = 0.3 / `fg`, p = 0.0004, negative | `results/c_paired_statistics.json` (420 tests), summarised in `table9_c_fwer.csv` |

The B `kl` / `ans` rows in `table5_fwer.csv` are marked "column present but all False" instead of reporting zeros, because the delivered table's `passed_fwer` column is uniformly False there — the paper prints a dash for those two cells.

## §4.4 Neither strength nor depth closes the gap

| claim | artifact |
|---|---|
| Pooled pass rate rises with α but plateaus: A .433 → .552, B .627 → .651, D .148 → .176 | `table4b_pooled_dose.csv` (three readings pooled at fixed α, 252 / 210 / 84 cells; C rows carry `not_evaluated`) |
| Per-ruler dose response (A `fg` 7.1% → 27.4%, B `fg` 21.4% → 29.8%, A `ans` 60.7% → 64.3%) | `table4_dose.csv`; figure in `figures/Fig3_dose.png` (paper Figure 5) |
| Pack D sparsity: 29 of 60 `ans` passes fall in layers 16–19 (24.2% of 120 cells) versus 4.3% of the other 720; max 8 layers per behaviour (`algorithmic_order_statistic`); at most 6 behaviours per layer (L16); `algorithmic_base_conversion` 0/28 | `table7_d_sparsity.csv` |
| Depth profile with onset markers and the L16–19 band | `figures/Fig1_main.png` |
| D phase diagram and per-layer stability | `results/geometry/D_phase_diagram.csv`, `D_layer_stability.csv` |

## §4.5 Negative control: four virtues, one axis

| claim | artifact |
|---|---|
| Four virtue directions share 91.7% of their energy (band 85.4–95.9%) and their pairwise cosines never fall below 0.768 | `results/geometry/C_direction_arrays.npz`, `C_summary.json` (`inter_behavior`) |
| Split-half layers with cos ≥ 0.5: 0/112 original, 111/112 A/B equal-weighted, 112/112 symmetrized | `table8_c_geometry.csv` |
| Per-layer `ans` for C at α = 0.3 runs +0.0988 (L13) → −0.3290 (L14) | `C_metrics.parquet`, filter `ruler=="ans_given_trace"`, `alpha==0.3`, group by layer |
| Temperance / L15 / α 0.3 / `fg`: 0.0004 with a negative effect | `C_metrics.parquet` (`p_perm`, `total`) |
| Parse failure 0.23–0.46 and text change 99–100% at L15 / α 0.3, versus 0.04–0.10 parse failure at other layers with the same α | `C_metrics.parquet` (`parse_failure_rate`, `text_change_rate`) |
| Figure 4: energy split, split-half bars, per-layer profile | `figures/Fig4_Cgeom.png` |

## Protocol claims (§3)

| claim | artifact |
|---|---|
| F-11 = `total > null_mean + 2·null_std` and one-sided permutation `p < 0.05` | `src/engine/rulers.py`, `src/engine/null_table.py` |
| 40 random directions per cell, never fewer than 20 (F-10) | `src/engine/null_table.py`, enforced in `src/harness/null_build.py` |
| F-28 = family-wise max-statistic permutation within each family | `src/engine/null_table.py`. The family is **not** the same object in all four packs: A layer × ruler, D `D/L{layer}/a{alpha}` with sizes 10 and 30, B `full_gen` only, C none. `table5_fwer.csv` reports each pack under its own definition with a `note`; see the discrepancy table in `docs/DATA_CARD.md`. |
| Comparison layers per pack (A 5…23, B/D 6…24, C 9…27) | `src/analysis/make_tables.py`, `LAYERS` |
| C's 504 cells all have `null_n = 0` and are reported `n.e.` | `C_metrics.parquet`, `table1_three_rulers.csv` (`not_evaluated`) |

## Where the released numbers had to be corrected

Three sentences were wrong in an earlier draft and now match the artifacts: the pooled dose range
(`table4b`, previously pooled over every released cell so that the denominators differed), the
pack D band (L16–20 in an earlier draft, L16–19 everywhere now, matching the figure), and the total
hook cost (`60,445,924` double-counts pack D's shared forward pass; deduplicated it is
`52,517,392`, about 128.5 h). The full list of metric-vs-code discrepancies is in
`docs/DATA_CARD.md`.

## Claims the repository does *not* support

- Any cross-pack comparison of absolute rates: item counts differ by an order of magnitude (see `docs/DATA_CARD.md`).
- Any claim that pack A's per-cell rates are precise: 8 eval items per cell.
- Any claim that pack C's four virtue directions are separable: the geometry shows the opposite.
- Any claim about layers outside the grid, or about models other than Qwen2.5-1.5B-Instruct at the pinned revision.
