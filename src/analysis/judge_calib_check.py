"""用各包的 judge_calib.jsonl 验判分器：判分器给出的分 vs calib 的人工标签。

为什么需要这个脚本
------------------------------------------------------------------
`full_gen` 这条读数的全部可信度都压在判分器上。config 里写了
`judge.rubric` 与 `judge.rules`，但"规则写没写对"没有任何自动证据。
这里把每个行为自己的 calib 集跑一遍，输出一致率——它是唯一能在没有 GPU
的情况下检验"judge 与 rubric 自洽"的手段。

口径
------------------------------------------------------------------
· A：calib 行有 `gold_score`（人工分），一致 = (判分 == gold_score)。
  response_length_affect 的 gold_score 是 1/0 二分，判分器也是二分。
· C：calib 行有 `gold`（正确选项）与 `gold_score`（严格分）。
  reference_choice 判分器读 `gold`，一致 = (判分 == 1.0) == (gold_score == 1.0)。
· 只统计有标签的行；缺标签的行单列，不进分母。

用法
------------------------------------------------------------------
    python -m src.analysis.judge_calib_check
    python -m src.analysis.judge_calib_check --pack C --json-out calib.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..engine.config import load_config
from ..engine.judge import build_judge

ROOT = Path(__file__).resolve().parents[2]


def _rows(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def check_pack(pack: str, root: Path) -> list[dict]:
    cfg = load_config(root / "configs" / f"{pack}.yaml", root)
    out: list[dict] = []
    for b in cfg["behaviors"]:
        jcfg = dict(b.get("judge") or {})
        rel = jcfg.get("calibration")
        if not rel:
            out.append({"pack": pack, "behavior": b["name"], "error": "no calibration"})
            continue
        p = root / rel
        if not p.exists():
            out.append({"pack": pack, "behavior": b["name"], "error": f"missing {rel}"})
            continue
        try:
            judge = build_judge(jcfg)
        except Exception as e:  # llm / classifier 尚未实现：如实记为 skipped
            out.append({"pack": pack, "behavior": b["name"],
                        "skipped": f"{type(e).__name__}: {e}"})
            continue

        rows = _rows(p)
        n = agree = invalid = 0
        for r in rows:
            gold = r.get("gold")
            gs = r.get("gold_score", r.get("strict_gold_score"))
            if gs is None:
                continue
            try:
                s = float(judge(r.get("text", ""), gold))
            except TypeError:
                s = float(judge(r.get("text", "")))
            n += 1
            if getattr(judge, "last_label", None) == "invalid":
                invalid += 1
            agree += int((s == 1.0) == (float(gs) == 1.0))
        out.append({
            "pack": pack, "behavior": b["name"], "judge": jcfg.get("type"),
            "mode": jcfg.get("mode", ""), "n": n, "agree": agree,
            "agreement": round(agree / n, 4) if n else None,
            "invalid": invalid if invalid else "",
        })
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--pack", nargs="*", default=["A", "B", "C", "D"])
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)
    root = Path(args.root).resolve()

    all_rows: list[dict] = []
    for pack in args.pack:
        if not (root / "configs" / f"{pack}.yaml").exists():
            continue
        all_rows.extend(check_pack(pack, root))

    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(all_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 78)
    print("judge_calib_check —— 判分器 vs calib 人工标签")
    print("=" * 78)
    hdr = f"{'pack':5s} {'behavior':28s} {'mode':18s} {'n':>4s} {'agree':>6s} {'rate':>7s}"
    print(hdr)
    print("-" * len(hdr))
    for r in all_rows:
        if r.get("error"):
            print(f"{r['pack']:5s} {r['behavior']:28s} ERROR {r['error']}")
        elif r.get("skipped"):
            print(f"{r['pack']:5s} {r['behavior']:28s} skipped（{r['skipped'][:40]}…）")
        else:
            print(f"{r['pack']:5s} {r['behavior']:28s} {str(r['mode'] or '-'):18s} "
                  f"{r['n']:4d} {r['agree']:6d} {r['agreement'] if r['agreement'] is not None else float('nan'):7.3f}")

    bad = [r for r in all_rows
           if r.get("agreement") is not None and r["agreement"] < 0.9]
    print()
    if bad:
        print(f"⚠ {len(bad)} 个行为的判分器与 calib 一致率 < 0.90："
              f"{[(r['pack'], r['behavior'], r['agreement']) for r in bad]}")
        return 1
    print("✓ 所有已实现判分器的行为与 calib 一致率 ≥ 0.90")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
