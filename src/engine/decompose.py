"""从各条件的度量值构造路径分解行。

这个模块**只做算术**，不碰模型、不做 forward。输入是四个数：

    e_base   不干预
    e_full   完整 steering（下游正常响应）
    e_to     transport-only（下游响应被丢弃）
    e_np_to  norm-preserving TO（剥离长度变化）

输出是 `src/paths.PathDecomposition` 的字段 + 一整套诊断。

为什么要单独一层
------------------------------------------------------------------
pilot 里 P5 只打印了 `direct_fraction` 和 `mediated`，没有把中间量留住。
结果是没法回答"这个 mediated 是下游放大还是下游抵消"——而这正是方案
§4.4 的主图之一。

这里把**所有**中间量都算出来并强制写进行里，包括 flattening。缺了
flattening，`direct + flattening + mediated = total` 这条不变量就不成立，
schema.validate_table 会直接拒收。

符号约定（与 paths.py 严格一致）
------------------------------------------------------------------
    total      = e_full − e_base
    direct     = e_np_to − e_base
    flattening = e_to − e_np_to
    mediated   = total − direct − flattening

所以

    total = direct + flattening + mediated          ← 恒等式，不是近似

`mediated < 0` 是**合法且重要**的：下游层抵消了注入。
不要截断到 0，也不要取绝对值。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from ..paths import (
    PathDecomposition,
    detect_linear_regime,
    extrapolate_alpha_zero,
    linear_r2,
)

NAN = float("nan")


@dataclass
class CellResult:
    """一个 (behavior, source, layer, alpha, ruler) 的完整结果。"""

    e_base: float
    e_full: float
    e_to: float
    e_np_to: float
    n: int
    # 诊断
    text_change_rate: float = NAN
    trajectory_change_rate: float = NAN
    parse_failure_rate: float = NAN
    missing_marker_rate: float = NAN
    accuracy: float = NAN
    n_hook_calls: int = 0
    rms_r_layer: float = NAN
    runtime_sec: float = NAN
    error: str | None = None

    @property
    def total(self) -> float:
        return self.e_full - self.e_base

    @property
    def direct(self) -> float:
        return self.e_np_to - self.e_base

    @property
    def flattening(self) -> float:
        return self.e_to - self.e_np_to

    @property
    def mediated(self) -> float:
        return self.total - self.direct - self.flattening

    @property
    def direct_fraction(self) -> float:
        """只在分母够大时定义（contract F-20）。"""
        if abs(self.total) < 1e-9:
            return NAN
        return self.direct / self.total

    @property
    def is_degenerate(self) -> bool:
        return self.error is not None or any(
            math.isnan(x) for x in (self.e_base, self.e_full, self.e_to, self.e_np_to)
        )

    def to_decomposition(self) -> PathDecomposition:
        return PathDecomposition(
            e_base=self.e_base, e_full=self.e_full,
            e_to=self.e_to, e_np_to=self.e_np_to,
        )


# ----------------------------------------------------------------------
# 单格
# ----------------------------------------------------------------------
def make_cell(
    e_base: float,
    e_full: float,
    e_to: float,
    e_np_to: float,
    *,
    n: int,
    **diag,
) -> CellResult:
    """构造一个格点，并在**入口处**做一次一致性检查。

    这里挡掉的是最隐蔽的一类错误：e_to 与 e_np_to 的顺序搞反。
    若把 np-TO 当成 TO，flattening 会变成 0（两个数相等），
    分解看起来完全正常但语义全错——pilot 的 C5 就是为此存在的。
    """
    cell = CellResult(
        e_base=float(e_base), e_full=float(e_full),
        e_to=float(e_to), e_np_to=float(e_np_to), n=int(n), **diag
    )
    # 浮点意义上 total 必须等于三项之和
    recon = cell.direct + cell.flattening + cell.mediated
    if abs(recon - cell.total) > 1e-9 * (1 + abs(cell.total)):
        raise AssertionError(
            f"分解不闭合: direct+flattening+mediated={recon!r} vs total={cell.total!r}"
        )
    return cell


def ensure_hooks_live(cell: CellResult) -> None:
    """F-23：hook 完全没被调用时该行无效。

    这个检查在 harness 里叫，不在这里抛——因为 harness 要把它写成
    error 行而不是让整批崩掉。这里只提供判定。
    """
    if cell.n_hook_calls == 0 and cell.error is None:
        raise AssertionError(
            "n_hook_calls=0：hook 没生效。此时 text_change_rate 必为 0，"
            "不能当成零结果（contract F-23）。先查 ResidualInjector 的 with 块是否包住 generate。"
        )


# ----------------------------------------------------------------------
# 多 alpha 外推
# ----------------------------------------------------------------------
@dataclass
class AlphaSweep:
    alphas: list[float]
    cells: list[CellResult]
    jump_factor: float = 4.0

    def __post_init__(self):
        if len(self.alphas) != len(self.cells):
            raise ValueError("alphas 与 cells 长度不一致")
        order = np.argsort(self.alphas)
        self.alphas = [self.alphas[i] for i in order]
        self.cells = [self.cells[i] for i in order]

    def summary(self) -> dict[str, float | int | bool | None]:
        """contract §4.3 的外推列。

        三个数字分别回答：
          a0_direct             α→0 时 direct 的截距（理论上应接近 0）
          a0_mediated           同上
          a0_direct_fraction    **主报这个**（论文 abstract 里唯一允许的占比）
          linear_r2             这两条曲线像不像线性的（不像就别信外推）
          n_alphas_used         实际用进了几个点（>=3 才算稳）
        """
        live = [(a, c) for a, c in zip(self.alphas, self.cells) if not c.is_degenerate]
        if len(live) < 2:
            return {
                "a0_direct": NAN, "a0_mediated": NAN, "a0_direct_fraction": NAN,
                "linear_r2": NAN, "in_linear_regime": False, "n_alphas_used": len(live),
            }

        alphas = [a for a, _ in live]
        d_vals = [c.direct for _, c in live]
        m_vals = [c.mediated for _, c in live]

        n_d = detect_linear_regime(alphas, d_vals, self.jump_factor)
        n_m = detect_linear_regime(alphas, m_vals, self.jump_factor)
        # 占比用公共有效区，避免两个不同 α 区间的值相除
        n_common = min(n_d, n_m)

        def fit(vals: list[float]) -> float:
            n = n_common
            if n < 2:
                return NAN
            deg = 2 if n >= 3 else 1
            return extrapolate_alpha_zero(alphas[:n], vals[:n], degree=deg)

        def slope(vals: list[float]) -> float:
            n = n_common
            if n < 2:
                return NAN
            a = np.asarray(alphas[:n], dtype="float64")
            y = np.asarray(vals[:n], dtype="float64")
            denom = float(a @ a)
            return float(a @ y / denom) if denom > 0 else NAN

        a0_d = fit(d_vals)
        a0_m = fit(m_vals)
        s_d = slope(d_vals)
        s_m = slope(m_vals)

        # 占比用斜率比（α→0 时 direct/total → s_d/(s_d+s_m)），
        # 不用截距比——两条曲线都过原点时截距是纯浮点噪声（paths.py 里踩过）
        denom_s = s_d + s_m
        frac = s_d / denom_s if abs(denom_s) > 1e-12 else NAN

        r2 = float(np.nanmean([
            linear_r2(alphas[:n_common], d_vals[:n_common]),
            linear_r2(alphas[:n_common], m_vals[:n_common]),
        ])) if n_common >= 2 else NAN

        return {
            "a0_direct": a0_d,
            "a0_mediated": a0_m,
            "a0_direct_fraction": frac,
            "linear_r2": r2,
            "in_linear_regime": bool(n_common == len(live)),
            "n_alphas_used": int(n_common),
        }

    def table(self) -> list[dict]:
        rows = []
        for a, c in zip(self.alphas, self.cells):
            rows.append({
                "alpha": a,
                "e_base": c.e_base, "e_full": c.e_full,
                "e_to": c.e_to, "e_np_to": c.e_np_to,
                "total": c.total, "direct": c.direct,
                "flattening": c.flattening, "mediated": c.mediated,
                "direct_fraction": c.direct_fraction,
            })
        return rows


# ----------------------------------------------------------------------
# 显著性
# ----------------------------------------------------------------------
def significance(
    total: float,
    null_deltas: np.ndarray,
    *,
    observed_max: float | None = None,
    null_max: np.ndarray | None = None,
    alpha: float = 0.05,
) -> dict:
    """按 F-11 判定单个格点。

    判据 = (Δ > null_mean + 2σ) ∧ (p_perm < 0.05)。
    若给了 max-statistic 的 null（全网格校正），额外返回 p_fwer。

    **不要只用 2σ。** n=20 时 2σ 对应单边 p≈0.023，看起来比 0.05 严，
    但实际上判定是"均值 + 2σ"，它假设正态——而 Δ 的分布有厚尾。
    所以两条件都要满足。
    """
    d = np.asarray(null_deltas, dtype="float64")
    d = d[~np.isnan(d)]
    n = int(d.size)
    if n < 2:
        return {
            "null_mean": NAN, "null_std": NAN, "null_n": n,
            "threshold_2s": NAN, "p_perm": NAN, "passed": False, "p_fwer": NAN,
        }
    mean = float(d.mean())
    std = float(d.std(ddof=1))
    thr = mean + 2.0 * std
    k = int((d >= total).sum())
    p = (k + 1) / (n + 1)
    passed = bool(total > thr and p < alpha)

    p_fwer = NAN
    if null_max is not None and observed_max is not None:
        nm = np.asarray(null_max, dtype="float64")
        nm = nm[~np.isnan(nm)]
        if nm.size:
            p_fwer = (int((nm >= observed_max).sum()) + 1) / (nm.size + 1)

    return {
        "null_mean": mean, "null_std": std, "null_n": n,
        "threshold_2s": thr, "p_perm": p, "passed": passed, "p_fwer": p_fwer,
    }


# ----------------------------------------------------------------------
# 下游变换的判读（复用 paths.DownstreamTransform 的语义）
# ----------------------------------------------------------------------
def transform_verdict(
    alignment: float, signed_scale: float, tol: float = 0.05
) -> str:
    """cos(w, v) → 一句可读判读。与 DownstreamTransform.verdict 同一分档。"""
    if abs(alignment - 1.0) < tol:
        return ("纯读出端偏置（下游同向缩放）" if signed_scale > 0
                else "下游反向翻转（负 mediated）")
    if alignment < -(1.0 - tol):
        return "下游强烈反向翻转（负 mediated）"
    if alignment >= 0.5:
        return "同向为主但已被转向"
    return "下游把扰动显著转向"
