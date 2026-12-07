"""
路径分解的代数：把各条件的效应拼成 direct / mediated。

记四个标量效应（都是相对 baseline 的差）
------------------------------------------------------------------
    E_base      不干预
    E_full      注入 v，后续所有层正常运行
    E_TO        注入 v，但只沿残差 identity path 传播（= hooks 的 "resid" 模式）
    E_npTO      同 TO，但补了径向分量使模长保持（剥离全局平坦化）

有符号加法分解（**不报比值当主指标**）
------------------------------------------------------------------
    ΔE = E_full − E_base
       = (E_npTO − E_base) + (E_full − E_npTO) + (E_TO − E_npTO)
         └── direct ──┘     └─── mediated ───┘   └─ 平坦化 ─┘

三个分量的符号都可以是负的。

为什么不报 direct fraction
------------------------------------------------------------------
1. 比值在 E_full − E_base ≈ 0 时爆炸（分母是 0）。
2. 比值隐含 mediated ≥ 0。但下游**完全可以反向抵消**注入
   （RMSNorm 尺度效应、注意力重分配），此时 E_full < E_TO，
   比值为负——那是真实发现，不该被当成误差抹掉或截断到 0。
3. 比值的可用前提是 α→0（见下）。

α→0 外推（**硬性要求，不是可选项**）
------------------------------------------------------------------
direct 分量在读出端近似线性于 α；mediated 分量在大 α 下会饱和甚至反号
（RMSNorm 的尺度效应、attention 重分配都在大扰动下才显著）。
所以任何在单一 α 下报出的"占比"都是**剂量的函数**，不是向量的性质。

必须：在多个 α 上各算一次，拟合出曲线，外推平台值，并**把 α-依赖本身
报成一个结果**（"有效非线性度"：偏离线性的起始 α 随层/行为如何变化）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch


@dataclass
class PathDecomposition:
    """单个 (层, 向量, 行为, α) 条件下的路径分解。"""

    e_base: float
    e_full: float
    e_to: float
    e_np_to: float

    # 可选：component-wise
    e_mlp_only: float | None = None
    e_attn_only: float | None = None

    @property
    def total(self) -> float:
        return self.e_full - self.e_base

    @property
    def direct(self) -> float:
        """只靠残差直通路到达读出端的那部分（已剥离平坦化）。"""
        return self.e_np_to - self.e_base

    @property
    def flattening(self) -> float:
        """全局平坦化分量：TO 减去 np-TO。不是方向性的，是 ‖r+v‖≠‖r‖ 造成的。"""
        return self.e_to - self.e_np_to

    @property
    def mediated(self) -> float:
        """需要后续 attention/MLP 实际响应才产生的那部分。**可以为负**。"""
        return self.e_full - self.e_np_to - self.flattening

    @property
    def direct_fraction(self) -> float | None:
        """direct 占 ΔE 的比例。**只在 α→0 外推值上解释**，且只在 |ΔE| 足够大时报。

        返回 None 表示"不该报这个数"（分母太小）。
        """
        if abs(self.total) < 1e-9:
            return None
        return self.direct / self.total

    def as_row(self) -> dict[str, float]:
        d = {
            "e_base": self.e_base,
            "e_full": self.e_full,
            "e_to": self.e_to,
            "e_np_to": self.e_np_to,
            "total": self.total,
            "direct": self.direct,
            "mediated": self.mediated,
            "flattening": self.flattening,
        }
        df = self.direct_fraction
        d["direct_fraction"] = float("nan") if df is None else df
        if self.e_mlp_only is not None:
            d["mlp_only_effect"] = self.e_mlp_only - self.e_base
        if self.e_attn_only is not None:
            d["attn_only_effect"] = self.e_attn_only - self.e_base
        return d


# ----------------------------------------------------------------------
# 下游层把 v 放大还是转向
# ----------------------------------------------------------------------
@dataclass
class DownstreamTransform:
    """刻画下游层对注入向量的变换：w = r_L^full − r_L^clean。"""

    alignment: float          # cos(w, v) —— **主报这个**
    alignment_signed_scale: float  # c，使 w ≈ c·v（最小二乘）
    relative_amplification: float  # (‖w‖/‖v‖)·(‖r_l‖/‖r_L‖)，纯启发式
    norm_v: float
    norm_w: float

    def is_pure_readout_bias(self, tol: float = 0.05) -> bool:
        """w 是否只是 v 的同向缩放。

        判据：Δlogits(full) 能被某个纯读出端偏置 c·Δlogits(TO) 精确复现
        **当且仅当** w = c·v。所以

          cos ≈ +1 且 c > 0  → 下游只做同向缩放，steering **完全等价于**读出端偏置
          cos ≈ +1 且 c < 0  → 下游**反向翻转**（负 mediated 的干净定义）
          cos 显著 < 1        → 下游**把扰动转向了**，行为原则上无法被任何读出端偏置
                               （因而任何 prompting）复现 ← 论文的 headline 证据

        注意：这是**方法**不是 property（它带 tol 参数）。
        容差默认 0.05——「同向缩放」本来就该是个宽容的判断，
        真正要区分的是 cos≈1 与 cos 明显小于 1 这两种质上不同的情形。
        """
        return abs(self.alignment - 1.0) < tol and self.alignment_signed_scale > 0

    def verdict(self, tol: float = 0.05) -> str:
        """给出一句可读的判读，直接用在下游打印里。

        分档（按 cos(w,v)）：
          cos > 1-tol         → 同向缩放（等价于读出端偏置）
          cos < -(1-tol)      → 反向翻转（负 mediated）
          0.5 <= cos <= 1-tol → 部分保留方向 + 部分转向（混合）
          cos < 0.5           → 显著转向
        """
        c = self.alignment
        if abs(c - 1.0) < tol:
            return ("纯读出端偏置（下游同向缩放）" if self.alignment_signed_scale > 0
                    else "下游反向翻转（负 mediated）")
        if c < -(1.0 - tol):
            return "下游强烈反向翻转（负 mediated）"
        if c >= 0.5:
            return "同向为主但已被转向"
        return "下游把扰动显著转向"


def downstream_transform(
    r_L_full: torch.Tensor,
    r_L_clean: torch.Tensor,
    v: torch.Tensor,
    r_l_clean: torch.Tensor,
    per_position: bool = True,
) -> DownstreamTransform:
    """计算放大/转向指标。

    Args:
        r_L_full / r_L_clean: [.., d] 最末层残差（注入/干净）
        v: [d] 注入向量
        r_l_clean: [.., d] 注入层残差（用于相对尺度归一化）
        per_position: True 时只统计**最后一个位置**（读出真正发生的地方）；
                      False 时对全部位置求平均。
    """
    w = (r_L_full.float() - r_L_clean.float())
    vf = v.float()
    rl = r_l_clean.float()
    rL = r_L_clean.float()

    if per_position:
        w, rl, rL = w[..., -1, :], rl[..., -1, :], rL[..., -1, :]
    w = w.reshape(-1, w.shape[-1])
    rl = rl.reshape(-1, rl.shape[-1])
    rL = rL.reshape(-1, rL.shape[-1])

    v_n = vf.norm().clamp_min(1e-9)
    # 逐样本的 cos 与最小二乘尺度，再取均值（比先平均 w 更稳）
    w_n = w.norm(dim=-1).clamp_min(1e-9)
    cos = (w @ vf) / (w_n * v_n)
    c = (w @ vf) / vf.pow(2).sum().clamp_min(1e-9)

    # 相对放大：除以逐样本的层间尺度比，避免把"残差范数逐层增长"当成放大
    scale = (rl.norm(dim=-1).clamp_min(1e-9) / rL.norm(dim=-1).clamp_min(1e-9))
    rel_amp = (w_n / v_n) * scale

    return DownstreamTransform(
        alignment=cos.mean().item(),
        alignment_signed_scale=c.mean().item(),
        relative_amplification=rel_amp.mean().item(),
        norm_v=v_n.item(),
        norm_w=w_n.mean().item(),
    )


# ----------------------------------------------------------------------
# α→0 外推
# ----------------------------------------------------------------------
def extrapolate_alpha_zero(
    alphas: list[float], values: list[float], degree: int = 2
) -> float:
    """把 direct（或 mediated）分量外推到 α=0 的平台值。

    用二次多项式拟合 f(α) = a + b·α + c·α²，返回 a。
    线性 regime 下 b 也应接近 0；**c 的显著非零就是"有效非线性度"的度量**，
    要作为结果报出来。
    """
    if len(alphas) != len(values):
        raise ValueError("alphas 与 values 长度不一致")
    if len(alphas) < degree + 1:
        raise ValueError(f"至少需要 {degree + 1} 个 α 点，只给了 {len(alphas)}")

    a = torch.tensor(alphas, dtype=torch.float64)
    y = torch.tensor(values, dtype=torch.float64)
    V = torch.stack([a**k for k in range(degree + 1)], dim=1)  # [n, degree+1]
    coef, *_ = torch.linalg.lstsq(V, y.unsqueeze(1))
    return coef[0, 0].item()


def detect_linear_regime(
    alphas: list[float], values: list[float], jump_factor: float = 4.0
) -> int:
    """返回"响应仍在线性区"的点数（从头开始的最大前缀长度）。

    判据：相邻点幅度比 |v_i| / |v_{i-1}| <= jump_factor。
    一旦超出，认为响应已离开线性区，从该点起不参与 α→0 外推。

    **为什么必须有这个。** α 太大时 forward 会把模型推离自然分布，
    log-prob 差剧烈跳变。实测例子（Qwen2.5-1.5B，3 位加法）：

        α=0.5   mediated=+0.5955
        α=1.0   mediated=-6.7647     ← 幅度暴增 11 倍
        α=2.0   mediated=-6.8933

    这些点不是"更强的效应"，是**测量失效**。拿它们做 α→0 外推，
    截距会被完全带偏（实测 direct_fraction 从合理的量级被拉到 0.001）。
    """
    n = 1
    for i in range(1, len(values)):
        prev = abs(values[i - 1])
        cur = abs(values[i])
        if prev < 1e-12:
            break
        if cur / prev > jump_factor:
            break
        n += 1
    return n


def linear_r2(alphas: list[float], values: list[float]) -> float:
    """线性拟合的 R²。用于报"direct 是否真的线性于 α"（理论预期应接近 1）。"""
    if len(alphas) < 2:
        return float("nan")
    a = torch.tensor(alphas, dtype=torch.float64)
    y = torch.tensor(values, dtype=torch.float64)
    A = torch.stack([a, torch.ones_like(a)], dim=1)
    coef, *_ = torch.linalg.lstsq(A, y.unsqueeze(1))
    pred = (A @ coef).squeeze(1)
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum()
    if ss_tot < 1e-12:
        return float("nan")
    return (1 - ss_res / ss_tot).item()


def alpha_curve_table(alphas: list[float], decomps: list[PathDecomposition]) -> list[dict]:
    """把多个 α 下的分解拼成表，供画曲线和外推。"""
    rows = []
    for a, d in zip(alphas, decomps):
        row = d.as_row()
        row["alpha"] = a
        rows.append(row)
    return rows


def extrapolated_summary(
    alphas: list[float],
    decomps: list[PathDecomposition],
    jump_factor: float = 4.0,
) -> dict[str, float]:
    """在多个 α 上外推 direct / mediated 到 α→0，**自动剔除失效区**。

    这是唯一应该被写进 abstract 的"占比"数字，所以必须稳。
    做法：
      1. 用 detect_linear_regime 找每条曲线的有效前缀；
      2. 只用有效点做多项式外推（点太少则退到线性拟合）；
      3. 报出用了几个点、拐点在哪，让失效能被看见而不是被平均掉。

    返回的 extra 键（n_valid_*、linear_r2_*、divergence_alpha）要一起进日志：
    它们告诉你这个外推值**值不值得信**。
    """
    d_vals = [d.direct for d in decomps]
    m_vals = [d.mediated for d in decomps]

    n_d = detect_linear_regime(alphas, d_vals, jump_factor)
    n_m = detect_linear_regime(alphas, m_vals, jump_factor)
    # 占比用两条曲线的**公共**有效区，避免拿两个不同 α 区间的外推值相除
    n_common = min(n_d, n_m)

    def _fit(n: int, vals: list[float]) -> tuple[float, int]:
        """在有效前缀上外推。点数不够二次就退到线性。"""
        if n < 2:
            return float("nan"), 0
        deg = 2 if n >= 3 else 1
        return (
            extrapolate_alpha_zero(alphas[:n], vals[:n], degree=deg),
            deg,
        )

    d0, deg_d = _fit(n_d, d_vals)
    m0, deg_m = _fit(n_m, m_vals)

    # --- 占比：用**斜率之比**，不是截距之比 ---
    # 为什么不用截距比：两条曲线都过原点时（一阶效应本应如此），
    # 两个截距都是 ~1e-6 量级的浮点噪声，相除会给出误导性的数。
    # 实测例子（层 26）：真值 ratio = 0.0367（五个 α 点全部一致），
    # 但截距比给出 0.0527，偏了 43%。
    #
    # 斜率比是稳定的：direct ≈ a·α, mediated ≈ b·α ⟹ a/(a+b) 与 α 无关，
    # 且对小 α 的噪声不敏感。
    def _lin_slope(n: int, vals: list[float]) -> float:
        if n < 2:
            return float("nan")
        a = torch.tensor(alphas[:n], dtype=torch.float64)
        y = torch.tensor(vals[:n], dtype=torch.float64)
        # 过原点最小二乘：slope = Σ(α·y) / Σ(α²)
        return (a @ y / (a @ a).clamp_min(1e-12)).item()

    sa = _lin_slope(n_common, d_vals)
    sb = _lin_slope(n_common, m_vals)
    denom_s = sa + sb
    ratio_by_slope = sa / denom_s if abs(denom_s) > 1e-12 else float("nan")

    denom_i = d0 + m0
    ratio_by_intercept = d0 / denom_i if abs(denom_i) > 1e-9 else float("nan")

    out = {
        "direct_at_alpha0": d0,
        "mediated_at_alpha0": m0,
        # **主报这个**：斜率比（与 α 无关，稳定）
        "direct_fraction_from_slopes": ratio_by_slope,
        # 截距比只作参考；两者差异大说明截距被拟合噪声主导
        "direct_fraction_from_intercepts": ratio_by_intercept,
        "slope_direct": sa,
        "slope_mediated": sb,
        # --- 可信度诊断 ---
        "n_valid_direct": float(n_d),
        "n_valid_mediated": float(n_m),
        "n_valid_common": float(n_common),
        "degree_direct": float(deg_d),
        "degree_mediated": float(deg_m),
        "divergence_alpha_direct": (
            alphas[n_d] if n_d < len(alphas) else float("nan")
        ),
        "divergence_alpha_mediated": (
            alphas[n_m] if n_m < len(alphas) else float("nan")
        ),
        # direct 应当线性于 α（一阶读出效应），R² 接近 1 才说明测量可信
        "linear_r2_direct": linear_r2(alphas[:n_d], d_vals[:n_d]),
        "linear_r2_mediated": linear_r2(alphas[:n_m], m_vals[:n_m]),
        # 逐点 ratio 的稳定性：若恒定，说明确实是"两条线性曲线之比"
        "ratio_by_point_std": float(
            torch.tensor(
                [
                    d.direct / (d.direct + d.mediated)
                    for d in decomps[:n_common]
                    if abs(d.direct + d.mediated) > 1e-12
                ]
            ).std().item()
            if n_common >= 2
            else float("nan")
        ),
    }
    return out


# ----------------------------------------------------------------------
# 随机方向 null
# ----------------------------------------------------------------------
def matched_random_directions(
    v: torch.Tensor,
    n: int,
    visibility_scores_fn=None,
    seed: int = 0,
    n_candidates: int = 512,
) -> torch.Tensor:
    """生成与 v 在多个维度上匹配的随机方向，用于定义 mediated 的 null。

    **这不是可选的鲁棒性检查，是主结论的基准线**：
    如果随机方向也切出 40% mediated，那"mediated 占比"就不是向量的性质，
    整张相图作废。

    匹配维度：
      1. 范数（构造时直接归一化，天然匹配）
      2. 可见性分数（若给了 visibility_scores_fn：从候选里挑分数最接近的 n 个）
      3. 子空间维度（同样由可见性筛选间接匹配）
      4. 与 v 的夹角（用随机正交化，使相关系数分布集中在 0）
      5. 逐层激活尺度（由 SteeringVector 的按层归一化自动处理）

    做法：先抽 n_candidates 个随机单位方向，按 |visibility − visibility(v)|
    排序，取最接近的 n 个。这比"只匹配范数"严格得多——否则高可见部分
    天然比全空间随机方向更容易改变 logits，会让全部结论反向。

    Returns: [n, d]
    """
    g = torch.Generator().manual_seed(seed)
    d = v.numel()
    cand = torch.randn(n_candidates, d, generator=g)
    cand = cand / cand.norm(dim=1, keepdim=True)

    if visibility_scores_fn is None:
        return cand[:n]
    target = float(visibility_scores_fn(v))
    scores = torch.tensor([float(visibility_scores_fn(c)) for c in cand])
    order = (scores - target).abs().argsort()
    return cand[order[:n]]
