"""校验入口：config、产物表、目录完整性。

`check.py` 是给四个数据集 owner 用的**反馈回路**，不是给人 1 用的验收器。
它的输出必须能回答："我现在还差什么、差多少"。

三个层级
------------------------------------------------------------------
    --config    结构与文件检查（第一天就能用，不需要跑任何东西）
    --table     校验一个 metrics.parquet 的结构与不变量
    --coverage  检查某个数据集已经产出了哪些格点，缺哪些
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from ..engine import schema
from ..engine.config import check_config, effective_dim, load_config

#: A 包交付表缺的列（早期导出，没有四条件分解）。改数据才能删掉这张清单。
DELIVERED_A_GAP: tuple[str, ...] = (
    "e_to", "e_np_to", "direct", "mediated", "flattening",
    "direct_fraction", "error",
)


def check_config_cli(args) -> int:
    root = Path(args.root).resolve()
    cfg = load_config(args.config, root)
    rep = check_config(cfg, root, check_files=not args.no_files)

    print("=" * 70)
    print(f"config 校验  |  {args.config}")
    print("=" * 70)
    print(rep.render())
    print()
    for k, v in rep.stats.items():
        print(f"  {k:26s} {v}")
    ed = effective_dim(cfg)
    print(f"  {'effective_dim(设计上界)':26s} {ed['effective_dim']:.2f}"
          f"   n_behaviors={ed['n_behaviors']} n_families={ed.get('n_families')}")
    print()
    return 0 if rep.ok else 1


def check_table_cli(args) -> int:
    p = Path(args.table)
    if not p.exists():
        print(f"✗ 文件不存在: {p}")
        return 1
    df = pd.read_parquet(p)
    allow = [c for c in (args.allow_missing or []) if c]
    if getattr(args, "profile", "strict") == "delivered":
        # 交付表的已知缺口：A 的导出没带四条件分解列（见 docs/DATA_CARD.md）。
        # 这不是"允许随便缺列"，而是把这条缺口固定在代码里，改数据才能去掉它。
        allow = sorted(set(allow) | set(DELIVERED_A_GAP))
    try:
        res = schema.validate_table(df, expect_rulers=args.expect_rulers,
                                    allow_missing=allow)
    except schema.SchemaError as e:
        print(f"✗ {e}")
        return 1
    print(f"✓ {res.n_rows} 行通过")
    for w in res.warnings:
        print(f"  ⚠ {w}")
    return 0


def check_coverage_cli(args) -> int:
    """对比 config 里的计划与 runs/ 下的实际产物。"""
    root = Path(args.root).resolve()
    cfg = load_config(args.config, root)
    out_root = Path(cfg.get("output", {}).get("root", "runs")) / cfg["dataset"]

    planned = set()
    for b in cfg["behaviors"]:
        for src in cfg["grid"]["sources"]:
            for L in cfg["grid"]["layers_dense"]:
                for a in cfg["grid"]["alphas"]:
                    planned.add((b["name"], src, L, round(a, 3)))

    found = set()
    if out_root.exists():
        for p in out_root.rglob("metrics.parquet"):
            df = pd.read_parquet(p)
            for _, r in df.iterrows():
                found.add((r["behavior"], r["source"], int(r["layer"]), round(float(r["alpha"]), 3)))

    missing = planned - found
    print("=" * 70)
    print(f"覆盖率  |  {cfg['dataset']}  ({out_root})")
    print("=" * 70)
    print(f"  计划 {len(planned)} 个 (behavior, source, layer, alpha) 单元")
    print(f"  已出 {len(found)}")
    if found:
        by_beh: dict[str, int] = {}
        for b, s, L, a in found:
            by_beh[b] = by_beh.get(b, 0) + 1
        print()
        for b in sorted(by_beh):
            n_plan = len([x for x in planned if x[0] == b])
            print(f"    {b:34s} {by_beh[b]:>5}/{n_plan}")
    if missing:
        print(f"\n  缺 {len(missing)} 个。前 10 个：")
        for m in sorted(missing)[:10]:
            print(f"    {m[0]} / L{m[2]} / a{m[3]} / {m[1]}")
    print()
    return 0 if not missing else 1


def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("config", help="校验 config")
    c.add_argument("--config", required=True)
    c.add_argument("--no-files", action="store_true")

    t = sub.add_parser("table", help="校验 metrics.parquet")
    t.add_argument("table")
    t.add_argument("--expect-rulers", nargs="*", default=None)
    t.add_argument("--allow-missing", nargs="*", default=None,
                   help="点名豁免缺列（只用在对已知缺口做记录时，"
                        "例如 A 包的交付表没带四条件分解列）。"
                        "豁免会打印 warning，不会静默通过。")
    t.add_argument("--profile", choices=["strict", "delivered"], default="strict",
                   help="delivered = 交付表的已知口径（目前只差 A 没有四条件分解列），"
                        "等价于给 A 加一组 --allow-missing。默认 strict。")

    v = sub.add_parser("coverage", help="检查产物覆盖")
    v.add_argument("--config", required=True)

    args = ap.parse_args(argv)
    if args.cmd == "config":
        return check_config_cli(args)
    if args.cmd == "table":
        return check_table_cli(args)
    if args.cmd == "coverage":
        return check_coverage_cli(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
