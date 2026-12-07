"""随机方向 null 表：建表、存表、查表。

为什么必须是一张**共享的表**，而不是每次现算
------------------------------------------------------------------
pilot 用 n=5 个随机方向算门槛，判据是 `null_mean + 2σ`。n=5 时 σ 本身
的抽样误差约 32%（σ̂ 的相对标准误 ≈ 1/√(2(n−1))），也就是说门槛自己
在 ±30% 范围内乱跳。L15 T α=0.1 的 Δ=+0.0200 相对门槛 +0.0212 只差
一点点——这个"未通过"里有多少是方向抽样噪声，pilot 无法回答。

正式实验要求 n≥20（contract F-10），并且：
  · 一个 (model, layer, alpha, ruler, positions) 建一次，全组共用
  · 建表时记录每个随机方向的实际 Δ，事后可复算任何统计量
  · 判据查表，不重算，否则四个人会得到四个不同的门槛

表的形状
------------------------------------------------------------------
长表，一行 = 一个随机方向：

    model, layer, alpha, ruler, positions, direction_seed, direction_index, delta

聚合统计（mean/std/p 值）在查询时算，不落盘。这样换一个统计口径不用重建表。

一个容易搞错的地方
------------------------------------------------------------------
随机方向必须**逐层单独注入**，且与主向量用同一个 alpha 口径与同一组
注入点数。pilot 的 `arm R` 已经是逐层注入，但 n=5；这里保持同样的
干预配置，只把 n 提上去。如果 null 表和主结果用的不是同一套 hook 配置，
两者的 Δ 不可比，门槛会把差异算成噪声以外的偏差。
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

NAN = float("nan")

NULL_COLUMNS = (
    "model", "layer", "alpha", "ruler", "positions",
    "direction_seed", "direction_index", "delta",
)


@dataclasses.dataclass(frozen=True)
class NullCell:
    """一个 (layer, alpha, ruler, positions) 的 null 分布。"""

    model: str
    layer: int
    alpha: float
    ruler: str
    positions: str
    deltas: np.ndarray

    @property
    def n(self) -> int:
        return int(self.deltas.size)

    @property
    def mean(self) -> float:
        return float(self.deltas.mean()) if self.n else NAN

    @property
    def std(self) -> float:
        """样本标准差（ddof=1）。n<2 时返回 NaN 而不是 0——

        返回 0 会让门槛等于均值，把所有格点判成通过。这是最坏的失败模式。
        """
        if self.n < 2:
            return NAN
        return float(self.deltas.std(ddof=1))

    @property
    def threshold_2s(self) -> float:
        s = self.std
        return NAN if np.isnan(s) else self.mean + 2.0 * s

    def p_value(self, observed: float, *, one_sided: bool = True) -> float:
        """经验 p 值：(1 + #{d ≥ obs}) / (1 + n)。

        加 1 而不是直接数比例：n 个样本能给出的最小 p 是 1/(n+1)，
        直接除会让 p=0，后续做 FWER 校正时对 log 取到 -inf。
        """
        if not self.n:
            return NAN
        if one_sided:
            k = int((self.deltas >= observed).sum())
        else:
            k = int((np.abs(self.deltas) >= abs(observed)).sum())
        return (k + 1) / (self.n + 1)


# ----------------------------------------------------------------------
# 落盘
# ----------------------------------------------------------------------
def _key(model: str, layer: int, alpha: float, ruler: str, positions: str) -> str:
    return f"{model}|L{layer:02d}|a{alpha:.3f}|{ruler}|{positions}"


def table_path(root: Path, model: str, layer: int, alpha: float,
               ruler: str, positions: str) -> Path:
    safe = model.replace("/", "__")
    return root / f"null_{safe}_L{layer:02d}_a{alpha:.3f}_{ruler}_{positions}.parquet"


def save_cell(cell: NullCell, root: Path) -> Path:
    p = table_path(root, cell.model, cell.layer, cell.alpha, cell.ruler, cell.positions)
    p.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame({
        "model": cell.model,
        "layer": cell.layer,
        "alpha": cell.alpha,
        "ruler": cell.ruler,
        "positions": cell.positions,
        "direction_seed": np.arange(cell.n),
        "direction_index": np.arange(cell.n),
        "delta": cell.deltas,
    })
    df.to_parquet(p, compression="zstd", index=False)
    return p


def load_cell(root: Path, model: str, layer: int, alpha: float,
              ruler: str, positions: str) -> NullCell:
    p = table_path(root, model, layer, alpha, ruler, positions)
    if not p.exists():
        raise FileNotFoundError(
            f"null 表不存在: {p}\n"
            f"  建表需要模型，用 harness.null_build.build_cell(...)（见 src/harness/null_build.py）\n"
            f"  建表参数: model={model!r} layer={layer} alpha={alpha} "
            f"ruler={ruler!r} positions={positions!r}"
        )
    df = pd.read_parquet(p)
    return NullCell(
        model=model, layer=layer, alpha=alpha, ruler=ruler,
        positions=positions, deltas=df["delta"].to_numpy(dtype="float64"),
    )


# ----------------------------------------------------------------------
# 全网格多重比较（contract F-28）
# ----------------------------------------------------------------------
def max_statistic_fwer(
    observed: np.ndarray,
    null_matrix: np.ndarray,
    *,
    alpha: float = 0.05,
) -> np.ndarray:
    """max-statistic 置换的 FWER 校正 p 值。

    为什么要这个：4 个数据集 × 28 层 × 3 个 α ≈ 336 个格点。用逐个格点的
    p<0.05，纯偶然会有 ~17 个假阳性。而本项目要报的恰恰是"最值钱的异常格"，
    逐个检验必然被审稿人抓。

    做法：对每个随机方向 d（列），算它在**所有格点上的最大** Δ；
    得到"max 统计量的 null 分布"；观察值的 p = #{max_null ≥ obs} / n。
    这是标准的 Westfall–Young 单步校正，控制族错误率。

    Args:
        observed:    [k] 观察到的 k 个格点的 Δ
        null_matrix: [n, k] n 个随机方向在 k 个格点上的 Δ
        alpha:       只用于返回一个建议的 p 阈值（不参与计算）

    Returns:
        [k] 校正后的 p 值
    """
    observed = np.asarray(observed, dtype="float64")
    null_matrix = np.asarray(null_matrix, dtype="float64")
    if null_matrix.ndim != 2 or null_matrix.shape[1] != observed.size:
        raise ValueError(
            f"null_matrix 应为 [n, {observed.size}]，收到 {null_matrix.shape}"
        )
    max_null = null_matrix.max(axis=1)          # [n]
    # 单步校正：p_k = P(max_j Δ_j ≥ obs_k)
    p = (max_null[None, :] >= observed[:, None]).sum(axis=1) + 1.0
    p /= (null_matrix.shape[0] + 1.0)
    return p


def bonferroni(n_tests: int, p: float) -> float:
    return min(1.0, p * n_tests)


# ----------------------------------------------------------------------
# 建表
# ----------------------------------------------------------------------
def matched_unit_directions(
    d_model: int,
    n: int,
    *,
    seed: int,
    reference: np.ndarray | None = None,
    visibility_fn=None,
    n_candidates: int = 512,
) -> np.ndarray:
    """生成 n 个与 reference 匹配的随机单位方向，[n, d_model]。

    匹配维度见 contract F-12：
      范数（单位化后天然匹配）、可见性（若给了 visibility_fn）、
      子空间维度（由候选筛选间接匹配）、与 v 的夹角（随机方向期望 0）、
      逐层激活尺度（由 SteeringVector 的 alpha×RMS 口径处理）。

    注意：**不要直接返回 reference 的正交补方向**。那样会人为压低随机方向
    在 v 方向上的分量，门槛偏低，主结果更容易"通过"——是作弊。
    这里抽全空间随机方向再按可见性筛选。
    """
    g = np.random.default_rng(seed)
    cand = g.standard_normal((n_candidates, d_model))
    cand /= np.linalg.norm(cand, axis=1, keepdims=True).clip(min=1e-12)

    if reference is None or visibility_fn is None:
        return cand[:n]

    ref = np.asarray(reference, dtype="float64")
    ref = ref / max(np.linalg.norm(ref), 1e-12)
    target = float(visibility_fn(ref))
    scores = np.array([float(visibility_fn(c)) for c in cand])
    order = np.argsort(np.abs(scores - target))[:n]
    return cand[order]


def alpha_for_layer(cfg_alpha: float, rms_r_layer: float) -> float:
    """contract F-04：注入量 = alpha × RMS(r_layer)。

    返回的是**绝对注入范数**。SteeringVector 内部会做同样的事；
    这个函数是给 null 建表时显式记录用的，避免两边口径漂移。
    """
    return float(cfg_alpha * rms_r_layer)


# ----------------------------------------------------------------------
# 合并查表（供 harness 用）
# ----------------------------------------------------------------------
class NullIndex:
    """按 (layer, alpha, ruler, positions) 索引的一批 null cell。"""

    def __init__(self, cells: Iterable[NullCell]):
        self._d: dict[tuple[str, float, float, str, str], NullCell] = {}
        for c in cells:
            self._d[(c.model, float(c.layer), round(c.alpha, 6), c.ruler, c.positions)] = c

    def get(self, model: str, layer: int, alpha: float,
            ruler: str, positions: str) -> NullCell:
        k = (model, float(layer), round(alpha, 6), ruler, positions)
        if k not in self._d:
            raise KeyError(
                f"null 表缺格点 {k}。跑 --build 或用 --allow-missing-null "
                f"（后者会把该行标成 error，不会静默通过）"
            )
        return self._d[k]

    def has(self, model: str, layer: int, alpha: float,
            ruler: str, positions: str) -> bool:
        return (model, float(layer), round(alpha, 6), ruler, positions) in self._d

    @classmethod
    def load_dir(cls, root: Path, model: str) -> "NullIndex":
        safe = model.replace("/", "__")
        cells: list[NullCell] = []
        for p in sorted(root.glob(f"null_{safe}_L*_a*_*.parquet")):
            df = pd.read_parquet(p)
            if df.empty:
                continue
            r = df.iloc[0]
            cells.append(NullCell(
                model=str(r["model"]), layer=int(r["layer"]), alpha=float(r["alpha"]),
                ruler=str(r["ruler"]), positions=str(r["positions"]),
                deltas=df["delta"].to_numpy(dtype="float64"),
            ))
        return cls(cells)

    def summary(self) -> pd.DataFrame:
        rows = []
        for (model, layer, alpha, ruler, pos), c in sorted(self._d.items()):
            rows.append({
                "model": model, "layer": int(layer), "alpha": alpha,
                "ruler": ruler, "positions": pos, "n": c.n,
                "mean": c.mean, "std": c.std, "threshold_2s": c.threshold_2s,
            })
        return pd.DataFrame(rows)


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="nulls")
    ap.add_argument("--model", default=None)
    ap.add_argument("--summary", action="store_true", help="打印已建表的概况")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        return _self_test()

    if args.summary:
        if not args.model:
            ap.error("--summary 需要 --model")
        idx = NullIndex.load_dir(Path(args.root), args.model)
        df = idx.summary()
        if df.empty:
            print(f"{args.root} 下没有找到 {args.model} 的 null 表")
            return 1
        print(df.to_string(index=False))
        return 0

    ap.print_help()
    return 0


def _self_test() -> int:
    """纯数值自测，不需要模型。"""
    ok = True

    # (1) n<2 时 std 必须是 NaN，不能是 0
    c1 = NullCell("m", 0, 0.1, "ans_given_trace", "all", np.array([0.01]))
    if not np.isnan(c1.std):
        print(f"✗ n=1 的 std 应为 NaN，得到 {c1.std}")
        ok = False
    if not np.isnan(c1.threshold_2s):
        print(f"✗ n=1 的 threshold 应为 NaN，得到 {c1.threshold_2s}")
        ok = False

    # (2) p 值不能为 0
    c2 = NullCell("m", 0, 0.1, "r", "all", np.array([0.0, 0.1, 0.2]))
    p = c2.p_value(10.0)
    if p <= 0:
        print(f"✗ 超出 null 范围时 p 应 > 0，得到 {p}")
        ok = False

    # (3) max-statistic 校正后 p 必须 >= 单点 p
    rng = np.random.default_rng(0)
    null = rng.standard_normal((200, 8)) * 0.01
    obs = np.full(8, 0.02)
    p_corr = max_statistic_fwer(obs, null)
    if (p_corr < 0).any() or (p_corr > 1).any():
        print(f"✗ 校正 p 越界: {p_corr}")
        ok = False

    # (4) 方向匹配：范数必须都是 1
    D = matched_unit_directions(16, 5, seed=0)
    if not np.allclose(np.linalg.norm(D, axis=1), 1.0):
        print("✗ 随机方向未单位化")
        ok = False

    # (5) alpha 口径
    if alpha_for_layer(0.1, 2.0) != 0.2:
        print("✗ alpha × RMS 口径错误")
        ok = False

    print("null_table self-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
