"""null 表构建器：对每个格点跑 n 个随机方向，落盘。

为什么要单独一个文件而不是塞进 null_table.py
------------------------------------------------------------------
`null_table.py` 的职责是"表长什么样、怎么查、怎么算显著性"，它必须能
在没有模型、没有 torch 的机器上跑（四个人都要用、CI 要跑）。
建表需要真模型，依赖链完全不同，混在一起会让自测被迫加载 torch。

所以这里只做一件事：拿到一个"给定方向 → 效应量"的求值函数，
跑 n 次，交给 null_table 落盘。

求值函数长什么样
------------------------------------------------------------------
    eval_fn(direction: np.ndarray) -> float

`direction` 是**单位方向**，[d_model]。缩放（alpha × RMS）由调用方在
eval_fn 里完成——建表器不碰 alpha 口径，这样它不会成为第二个口径定义。

这个设计让本模块可以在没有模型时单测：传一个合成的 eval_fn 就行。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from ..engine.null_table import (
    NullCell,
    matched_unit_directions,
    save_cell,
    table_path,
)

DirectionEval = Callable[[np.ndarray], float]


# ----------------------------------------------------------------------
# 单个格点
# ----------------------------------------------------------------------
def build_cell(
    *,
    model: str,
    layer: int,
    alpha: float,
    ruler: str,
    positions: str,
    d_model: int,
    eval_fn: DirectionEval,
    n_random: int = 20,
    seed: int = 3407,
    reference: np.ndarray | None = None,
    visibility_fn: Callable[[np.ndarray], float] | None = None,
    root: Path | None = None,
    overwrite: bool = False,
    verbose: bool = True,
) -> NullCell:
    """跑 n 个随机方向，返回（并可选落盘）一个 NullCell。

    Args:
        eval_fn: 单位方向 → 效应量（通常是 Δ 或 total，取决于 ruler）
        reference: 主向量。给了就用它的可见性作匹配目标（F-12）
        visibility_fn: 可见性打分函数；不给则只匹配范数与正交性
        overwrite: 表已存在时是否重建。**默认 False**——
            已有的表是全组的共同基线，不应该被某个人随手覆盖。
    """
    if n_random < 20:
        raise ValueError(
            f"n_random={n_random} < 20。contract F-10：n=5 时 σ 估计的相对误差约 32%，"
            f"门槛会在 ±30% 内乱跳（pilot 的 L15 就差这一点点没通过）"
        )
    if root is not None and not overwrite:
        p = table_path(root, model, layer, alpha, ruler, positions)
        if p.exists():
            import pandas as pd

            df = pd.read_parquet(p)
            if verbose:
                print(f"    [skip] 已存在 {p.name} (n={len(df)})，用 --overwrite 重建")
            return NullCell(
                model=model, layer=layer, alpha=alpha, ruler=ruler,
                positions=positions,
                deltas=df["delta"].to_numpy(dtype="float64"),
            )

    dirs = matched_unit_directions(
        d_model, n_random, seed=seed,
        reference=reference, visibility_fn=visibility_fn,
    )

    deltas = np.empty(len(dirs), dtype="float64")
    t0 = time.time()
    for i, d in enumerate(dirs):
        deltas[i] = float(eval_fn(d))
        if verbose and (i + 1) % 5 == 0:
            print(f"    null {i + 1}/{len(dirs)}  "
                  f"Δ={deltas[i]:+.5f}  ({time.time() - t0:.0f}s)")

    cell = NullCell(
        model=model, layer=layer, alpha=alpha, ruler=ruler,
        positions=positions, deltas=deltas,
    )
    if root is not None:
        p = save_cell(cell, root)
        if verbose:
            print(f"    → {p}  n={cell.n}  mean={cell.mean:+.5f}  "
                  f"std={cell.std:.5f}  门槛={cell.threshold_2s:+.5f}")
    return cell


# ----------------------------------------------------------------------
# 一批格点
# ----------------------------------------------------------------------
def build_grid(
    *,
    model: str,
    d_model: int,
    cells: Iterable[tuple[int, float, str, str]],
    eval_fn_for: Callable[[int, float, str, str], DirectionEval],
    n_random: int = 20,
    seed: int = 3407,
    root: Path | None = None,
    overwrite: bool = False,
) -> list[NullCell]:
    """按 (layer, alpha, ruler, positions) 逐格建表。

    `eval_fn_for(L, a, ruler, pos)` 返回该格点的求值函数。
    **每个格点的 seed 由 (base, layer) 派生**（F-14），这样：
      · 不同层用不同的随机方向（避免"同一批方向碰巧都好"）
      · 但同层不同 alpha 用同一批方向（保证 alpha 曲线的形状不被方向噪声污染）
    第二点很重要：α→0 外推要求曲线本身干净，换方向会让曲线抖动变成
    方向噪声而不是非线性。
    """
    out: list[NullCell] = []
    for (L, a, ruler, pos) in cells:
        cell_seed = seed + 1000 * 0 + L  # F-14: base + 1000*stage_id + layer
        out.append(build_cell(
            model=model, layer=L, alpha=a, ruler=ruler, positions=pos,
            d_model=d_model, eval_fn=eval_fn_for(L, a, ruler, pos),
            n_random=n_random, seed=cell_seed, root=root, overwrite=overwrite,
        ))
    return out


def plan_for_config(cfg: dict) -> list[tuple[int, float, str, str]]:
    """列出某个 config 需要哪些 null 格点。

    密网格只有 ans_given_trace，所以表数 = 层数 × alpha 数。
    若把 full_gen 放进密网格，表数会乘 5 倍而每张表的建表时间也乘几十倍——
    这就是 contract 里把 full_gen 限制在稀疏层的原因。
    """
    grid = cfg["grid"]
    pos = cfg["injection"]["positions"][0] if cfg.get("injection") else "all"
    out = []
    for ruler in grid["rulers_dense"]:
        for L in grid["layers_dense"]:
            for a in grid["alphas"]:
                out.append((L, a, ruler, pos))
    for ruler in grid["rulers_sparse"]:
        if ruler in grid["rulers_dense"]:
            continue  # 已在密网格里算过
        for L in grid["layers_sparse"]:
            for a in grid["alphas"]:
                out.append((L, a, ruler, pos))
    return sorted(set(out))


# ----------------------------------------------------------------------
# 自测
# ----------------------------------------------------------------------
def _self_test() -> int:
    ok = True

    # (1) n<20 必须拒绝
    try:
        build_cell(model="m", layer=0, alpha=0.1, ruler="r", positions="all",
                   d_model=8, eval_fn=lambda d: 0.0, n_random=5, verbose=False)
        print("  ✗ n_random=5 未被拒绝（F-10）")
        ok = False
    except ValueError:
        print("  ✓ n_random < 20 被拒绝（F-10）")

    # (2) 建表：给定一个"只有特定方向有效应"的 eval_fn
    d = 16
    target = np.zeros(d)
    target[0] = 1.0

    def eval_fn(direction: np.ndarray) -> float:
        # 效应 = 与 target 的对齐度。随机方向的期望为 0。
        return float(direction @ target)

    cell = build_cell(
        model="mock", layer=3, alpha=0.1, ruler="ans_given_trace",
        positions="all", d_model=d, eval_fn=eval_fn, n_random=20, seed=0,
        verbose=False,
    )
    if cell.n != 20:
        print(f"  ✗ 应建 20 个方向，得到 {cell.n}")
        ok = False
    else:
        print(f"  ✓ 建表 n=20，mean={cell.mean:+.4f} std={cell.std:.4f}")

    # 随机方向与固定 target 的对齐度，均值应接近 0、且量级约 1/√d
    if abs(cell.mean) > 0.5:
        print(f"  ✗ 随机方向 null 均值偏离 0 太多: {cell.mean:.3f}")
        ok = False
    else:
        print("  ✓ null 均值接近 0（方向抽样无系统偏差）")

    # (3) 同层的不同 alpha 必须拿到同一批方向（F-14）
    n_a = matched_unit_directions(d, 20, seed=3)
    n_b = matched_unit_directions(d, 20, seed=3)
    if not np.allclose(n_a, n_b):
        print("  ✗ 同 seed 的方向不一致（不可复现）")
        ok = False
    else:
        print("  ✓ 同 seed 的方向逐位一致（可复现）")

    # (4) cell_seed 派生规则：不同层不同方向
    s1 = sorted(build_grid(
        model="m", d_model=d, cells=[(3, 0.1, "r", "all")],
        eval_fn_for=lambda *a: eval_fn, n_random=20, seed=7, root=None,
    )[0].deltas)
    s2 = sorted(build_grid(
        model="m", d_model=d, cells=[(4, 0.1, "r", "all")],
        eval_fn_for=lambda *a: eval_fn, n_random=20, seed=7, root=None,
    )[0].deltas)
    if np.allclose(s1, s2):
        print("  ✗ 不同层拿到了同一批随机方向")
        ok = False
    else:
        print("  ✓ 不同层用不同随机方向")

    # (5) plan_for_config 不重复
    cfg = {
        "grid": {
            "layers_dense": [0, 1, 2], "layers_sparse": [1, 2],
            "alphas": [0.1], "rulers_dense": ["ans_given_trace"],
            "rulers_sparse": ["ans_given_trace", "trace_kl"],
        },
        "injection": {"positions": ["all"]},
    }
    plan = plan_for_config(cfg)
    if len(plan) != len(set(plan)):
        print("  ✗ plan 里有重复格点")
        ok = False
    elif len(plan) != 3 + 2:  # dense 3 + sparse 的 trace_kl 2
        print(f"  ✗ plan 数量不对: {len(plan)}，期望 5")
        ok = False
    else:
        print(f"  ✓ plan 去重正确（{len(plan)} 个格点，ans_given_trace 不重复建）")

    print("null_build self-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_self_test())
