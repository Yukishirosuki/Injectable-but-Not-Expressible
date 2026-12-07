# Data license

The datasets under `data/`, the aggregated metrics under `results/`, and the figures under `figures/` are released under the **Creative Commons Attribution 4.0 International License (CC BY 4.0)**: <https://creativecommons.org/licenses/by/4.0/>.

You may share and adapt them for any purpose, including commercially, provided you give appropriate credit, link to the license, and indicate whether changes were made.

## Attribution for this repository's own data

Packs A and B (items authored for this study), the aggregation in `results/metrics/`, the geometry files in `results/geometry/`, the tables in `results/tables/`, and the figures in `figures/`:

> The authors of "Injectable but Not Expressible: Where Activation Steering Takes Effect and Where It Does Not" (2026), CC BY 4.0.

## Third-party components

**Pack C — VirtueBench V2.** The scenarios are taken from VirtueBench V2, repository <https://github.com/christian-machine-intelligence/virtue-bench-2>, commit `2f34d1916966576a37118d93f82b08288170a5ca`. Each record's `meta` field records `source_file`, `source_record_id` and the full `original_record`. The upstream project's license and citation terms govern those scenarios; this repository adds the chat-template rendering, the answer-position balancing and the label bookkeeping only. If you redistribute pack C, keep the upstream attribution and check the upstream license for any restriction beyond CC BY 4.0.

**Pack D — GeoNames.** Factual items are derived from the GeoNames country dump, <https://download.geonames.org/export/dump/countryInfo.txt>, retrieved 2026-11-02. GeoNames data is licensed CC BY 4.0; attribution: "This product includes data from GeoNames, licensed under CC BY 4.0."

**Pack D — algorithmic items.** Procedurally generated for this study; no third-party data.

**Model.** `Qwen/Qwen2.5-1.5B-Instruct` is used under its own license (Apache 2.0 at the pinned revision). No model weights are redistributed here.

## What is not covered

The MIT license in `LICENSE` covers code only. Nothing in this file grants rights to the paper text, which remains with its authors.
