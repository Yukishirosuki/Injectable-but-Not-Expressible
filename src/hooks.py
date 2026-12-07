"""
因果路径分解：干净激活缓存 + 四种因果干预模式。

核心恒等式（本文件所有实现都围绕它）
------------------------------------------------------------------
设残差流递归为

    r_i = r_{i-1} + a_i(r_{i-1}) + m_i(r_{i-1})          i = 0 .. L-1

其中 a_i 是第 i 个 block 的 attention 输出，m_i 是 MLP 输出，下标 i 指 block 序号。
在层 l 注入向量 v 即 r_l := r_l^clean + v。

Transport-only（TO）的含义：让注入的 v 只沿残差 identity path 传播到读出端，
后续层对 v 的响应全部不计入。归纳可得闭式解

    r_L^TO = r_L^clean + v          对任意注入层 l 成立          (★)

即：**TO 从任何层注入都严格等价于"把 v 直接加到最后一层的残差输出上"**。

(★) 是本项目的地基：它让 direct 分量变成一次额外 forward 就能算出的量，
同时给出一个强正控（见 verify.py 的 check_direct_equivalence）。

四种干预模式
------------------------------------------------------------------
所有模式都从**同一个干净运行**的缓存出发，差别只在干预哪些点、以及
是"加"还是"替换"：

  mode="full"       不干预。baseline。
  mode="steer"      **full steering**：只在第 l 层**加** v，下游正常响应。
                    这才是通常说的 "activation steering"，含 mediated 分量。
  mode="resid"      **transport-only**：所有 resid_post[i>=l] 替换为 c_i + v
                    → 下游响应被丢弃，只有 identity path 到达读出端。
                      这是 (★) 的直接实现，direct 分量的定义来源。
  mode="block"      覆盖 attn_out[i] := c_attn_i, mlp_out[i] := c_mlp_i  for i > l
                    → 数学上与 "resid" 严格等价，但走的是块输出代码路径。
                      用作**交叉验证**：两套实现给同结果 = hook 语义没搞错。
  mode="mlp_only"   冻结 attn_out[i] := c_attn_i          for i > l
                    → 只有 MLP 能传播 v 的影响（attention 的响应被丢弃）。
                      "mediated 里经由 MLP 的那部分"。
  mode="attn_only"  冻结 mlp_out[i] := c_mlp_i            for i > l
                    → 只有 attention 能传播 v 的影响（MLP 的输出被钉回干净值）。

**steer 与 resid 的区别是整个项目的地基。** 早期版本把 resid 当作 "full"，
于是 e_full ≡ e_to，mediated 恒等于 0 而且不报任何错。verify.py 的 C7
专门守这条。
                      "mediated 里经由 attention 的那部分"。

为什么 mlp_only / attn_only 用"冻结对方输出"而不是钉住 resid_mid
------------------------------------------------------------------
**绝不能依赖 hook_resid_mid**：它在并行残差架构（GPT-NeoX / Pythia / Falcon）
里根本不存在。那类模型算的是

    x = ln1(r_{i-1});  a_i = attn(x);  m_i = mlp(x);  r_i = r_{i-1} + a_i + m_i

两个子层读同一个输入，没有中间的 "resid_mid"。而串行残差（GPT-2 / Llama）是

    resid_mid = r_{i-1} + a_i;   m_i = mlp(ln2(resid_mid));   r_i = resid_mid + m_i

"冻结对方输出"这个写法**同时覆盖两种架构**。以并行架构验算 mlp_only：

    r_i^TO = r_{i-1}^TO + c_attn_i + m_i(ln1(r_{i-1}^TO))
           = (c_{i-1} + v) + c_attn_i + m_i(ln1(c_{i-1}+v))
    c_i    = c_{i-1} + c_attn_i + m_i(ln1(c_{i-1}))
    ⟹ 偏离 = v(identity) + [MLP 的响应]        ← attention 不响应，MLP 响应 ✓

串行架构同样成立（resid_mid = r_{i-1}^TO + c_attn_i 带着 v 喂给 MLP）。

两条推导（这是 component-wise mediation 正确性的依据）
------------------------------------------------------------------
记 c_* 为干净运行的对应值。

[resid == block]  设 r_{i-1} = c_{i-1} + v，且 attn_out / mlp_out 被覆盖为
   干净缓存值 c_attn_i, c_mlp_i。则

      r_i^TO = r_{i-1}^TO + c_attn_i + c_mlp_i
             = (c_{i-1} + v) + c_attn_i + c_mlp_i
             = c_i + v                                                    ✓

   关键在于被覆盖的 c_attn_i / c_mlp_i 是**干净运行里算出来的值**，所以那次
   基于脏输入的计算结果被完全丢弃，不参与传播。

[attn_only]  冻结 mlp_out：偏离量纯粹由 attention 的响应逐层累积。      ✓
[mlp_only]   冻结 attn_out：偏离量纯粹由 MLP 的响应逐层累积。           ✓

**重要**：attn_only 与 mlp_only 的效应之和不等于 full 的 mediated 分量——
Transformer 对二者是非线性交互的。这个不相等（超可加/次可加）本身就是结果，别当成 bug。

范数归一化
------------------------------------------------------------------
残差流范数逐层增长，若每层用同一个 α，深层注入的向量"个头天生更大"，
层效应里会混进纯尺度效应。故 SteeringVector 一律按**目标层的激活范数**归一化：
实际注入量 v_eff = alpha * rms(r_l) * unit(direction)。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Sequence

import torch

HookFn = Callable[[torch.Tensor, object], torch.Tensor]
FwdHooks = list[tuple[str, HookFn]]

SteeringMode = Literal["full", "steer", "resid", "block", "mlp_only", "attn_only"]

# 缓存里每个 block 保留的 hook 点。
#
# **刻意不含 hook_resid_mid**：它在并行残差架构（GPT-NeoX / Pythia / Falcon）
# 里根本不存在。mlp_only / attn_only 两种模式改用"冻结对方子层输出"来实现，
# 不依赖这个架构相关的点（见 build_hooks 的说明）。
#
# 若某个模型连 hook_attn_out / hook_mlp_out 都缺，先用 model_io.discover()
# 看实际可用的名字，再回来改这里。
CACHE_STEMS: tuple[str, ...] = (
    "hook_resid_post",  # r_i（block i 的输出，= resid_pre[i+1]）
    "hook_attn_out",    # a_i
    "hook_mlp_out",     # m_i
)


# ----------------------------------------------------------------------
# 向量
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class SteeringVector:
    """一个待注入的方向 + 一个按层激活范数归一化的强度。

    alpha 是**相对强度**：alpha=1 表示注入向量的 RMS 等于该层残差流的 RMS。
    这样同一 alpha 在不同层代表相同的"相对扰动幅度"，层间比较才有意义。
    """

    direction: torch.Tensor  # [d_model]，不必已归一化
    alpha: float = 1.0
    normalize_direction: bool = True  # 默认用单位方向，尺度完全交给 alpha

    def at_layer(self, r_ref: torch.Tensor) -> torch.Tensor:
        """返回注入到参考激活 r_ref 上时应使用的向量，形状 [d_model]。

        注意：direction 可能来自 CPU 上的缓存（如 pairs.py 的激活缓存），
        而 r_ref 是模型 forward 的 GPU 张量。必须先同步设备，否则相乘报错。
        """
        d = self.direction.to(r_ref.device)  # 关键：与 r_ref 同设备
        if self.normalize_direction:
            n = d.norm()
            if n == 0:
                raise ValueError("direction is the zero vector")
            d = d / n
        # 用参考激活的 RMS 作为尺度单位（与 RMSNorm 的口径一致）
        scale = r_ref.float().pow(2).mean().sqrt()
        return (self.alpha * scale).to(r_ref.dtype) * d.to(r_ref.dtype)

    def scaled(self, alpha: float) -> "SteeringVector":
        return SteeringVector(self.direction, alpha, self.normalize_direction)


def norm_preserving_c(v: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """求 c 使 ‖r + v + c·r̂‖ = ‖r‖（np-TO 用的径向补偿系数）。

    RMSNorm 只保留方向，所以 TO 中真正起作用的是切向分量；但 ‖r+v‖ ≠ ‖r‖
    会引入一个**全局分布平坦化**分量，它本身就能改变行为，会被误算进 direct。
    补一个径向分量把长度拉回来，就能把"长度效应"与"方向效应"分离。

    推导：把 v 分解为 v = v_par·r̂ + v_tan（v_tan ⊥ r̂）。则
        ‖r + v + c·r̂‖² = (‖r‖ + v_par + c)² + ‖v_tan‖² = ‖r‖²
    令 s = ‖r‖ + v_par + c，取正根（保持原有朝向）：
        c = √(‖r‖² − ‖v_tan‖²) − ‖r‖ − v_par

    自检特例：
      v ⊥ r   → ‖v_tan‖=‖v‖, v_par=0 → c ≈ −‖v‖²/(2‖r‖)   （小 v 时）
      v ∥ +r̂  → ‖v_tan‖=0, v_par=+‖v‖ → c = −‖v‖           （长度拉回）
      v ∥ −r̂  → ‖v_tan‖=0, v_par=−‖v‖ → c = +‖v‖

    支持广播：v 与 r 可具有任意前导维度，最后一维是 d_model。
    输入 [d], [d]   → 返回标量张量
    输入 [b,s,d],[b,s,d] → 返回 [b,s]

    Raises:
        ValueError: 若 ‖v_tan‖ > ‖r‖，不存在实数解（扰动已大于原向量长度）。
    """
    # 设备对齐：v 可能来自 CPU 缓存，r 来自 GPU forward
    r = r.to(v.device) if r.device != v.device else r
    rf = r.float()
    vf = v.float()
    r_hat = rf / rf.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    v_par = (vf * r_hat).sum(dim=-1, keepdim=True)
    v_tan_sq = vf.pow(2).sum(dim=-1, keepdim=True) - v_par.pow(2)
    r_norm_sq = rf.pow(2).sum(dim=-1, keepdim=True)
    if bool((v_tan_sq > r_norm_sq).any()):
        bad = (v_tan_sq - r_norm_sq).max().item()
        raise ValueError(
            "no real norm-preserving compensation: max(||v_tan||^2 - ||r||^2) "
            f"= {bad:.4f}"
        )
    s = (r_norm_sq - v_tan_sq).clamp_min(0.0).sqrt()
    c = s - rf.norm(dim=-1, keepdim=True) - v_par
    return c.squeeze(-1).to(r.dtype)


# ----------------------------------------------------------------------
# 干净运行缓存
# ----------------------------------------------------------------------
def capture_clean(model, tokens: torch.Tensor) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """跑一次干净 forward，缓存所有 block 的 4 个 hook 点。

    Returns:
        (cache, logits)；cache 的键形如 "blocks.3.hook_resid_post"。
        所有张量已 detach，可直接用于构造常量覆盖。
    """
    cache: dict[str, torch.Tensor] = {}

    def saver(name: str) -> HookFn:
        def fn(act: torch.Tensor, hook) -> torch.Tensor:
            cache[name] = act.detach().clone()
            return act  # 不修改
        return fn

    fwd_hooks: FwdHooks = [
        (f"blocks.{i}.{stem}", saver(f"blocks.{i}.{stem}"))
        for i in range(model.cfg.n_layers)
        for stem in CACHE_STEMS
    ]
    with torch.no_grad():
        logits = model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)
    return cache, logits


def _match(x: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
    """把 x 对齐到 act 的设备与 dtype。

    **每个 hook 都必须经过这一步。** 原因：向量常来自 CPU 上的激活缓存
    （pairs.py 刻意存 CPU 省显存），而 hook 里的 act 在 GPU 上。
    不做对齐会在最出乎意料的位置抛 "found at least two devices"，
    或者更糟——静默地算出一个错的值。
    """
    return x.to(device=act.device, dtype=act.dtype)


def _const_override(value: torch.Tensor) -> HookFn:
    """返回一个把激活无条件替换为 value 的 hook（忽略输入激活）。

    这正是"覆盖"语义所需：我们要求该点的值等于 c_* + v，
    与本次跑里实际算出了什么无关。
    """

    def fn(act: torch.Tensor, hook) -> torch.Tensor:
        return _match(value, act).expand_as(act)

    return fn


def _const_override_plus_v(value: torch.Tensor, v: torch.Tensor) -> HookFn:
    """覆盖为 value + v，广播到激活形状。"""

    def fn(act: torch.Tensor, hook) -> torch.Tensor:
        val = _match(value, act)
        out = val + _match(v, act).view(*([1] * (val.dim() - 1)), -1)
        return out.expand_as(act)

    return fn


def _add_v(v: torch.Tensor, skip_bos: bool = False) -> HookFn:
    """**加**上 v（不替换）——这是 full steering 用的注入。

    与 _const_override_plus_v 的区别很关键，是整个项目最容易搞错的地方：
      _const_override_plus_v  把激活**替换**为 c_i + v → 本次算出的值被丢弃 → TO
      _add_v                  在本次算出的激活上**加** v → 下游会正常响应 → full

    skip_bos 默认 False：与 TO 的 `c_i + v`（对所有位置生效）保持一致。
    两种条件唯一的差别必须是"下游是否重算"，不能混入位置口径的差异。
    """

    def fn(act: torch.Tensor, hook) -> torch.Tensor:
        vb = _match(v, act).view(*([1] * (act.dim() - 1)), -1)
        if skip_bos and act.dim() >= 2 and act.shape[-2] > 1:
            out = act.clone()
            out[..., 1:, :] = out[..., 1:, :] + vb
            return out
        return act + vb

    return fn


# ----------------------------------------------------------------------
# 四种干预模式
# ----------------------------------------------------------------------
def build_hooks(
    model,
    cache: dict[str, torch.Tensor],
    layer: int,
    v: torch.Tensor,
    mode: SteeringMode = "resid",
) -> FwdHooks:
    """构造指定模式的 fwd_hooks。

    Args:
        layer: 注入层 l。v 被加到 r_l ^ clean 上。
        v: [d_model] 已定标的向量（用 SteeringVector.at_layer 得到）。
        mode:
          "full"     返回空列表（不干预）。
          "resid"    主实现：resid_post[i] := c_i + v,  i >= l。
          "block"    交叉验证：attn_out/mlp_out[i] := c_*, i > l。
          "mlp_only" 只让 MLP 传播：attn_out[i] := c_attn_i, i > l。
          "attn_only"只让 attention 传播：mlp_out[i] := c_mlp_i, i > l。

    Note:
        **所有非 full 模式都必须在 resid_post[layer] 上注入 v**——第 l 层是注入点。
        resid 模式在 i >= layer 上覆盖；其余模式只在 i = layer 注入，i > layer 的
        部分是"选择让哪些计算参与传播"。
    """
    L = model.cfg.n_layers
    if mode in ("full", "baseline"):
        return []

    if not 0 <= layer < L:
        raise ValueError(f"layer {layer} out of range [0, {L})")

    inject_name = f"blocks.{layer}.hook_resid_post"

    if mode == "steer":
        # **full steering**：只在第 l 层加 v。下游层随后正常计算——
        # 它们"看到"了被改动的残差并作出响应，这正是 mediated 的来源。
        return [(inject_name, _add_v(v))]

    # 以下都是 TO 家族：注入点被**替换**为 c_l + v，本次算出的值被丢弃
    hooks: FwdHooks = [(inject_name, _const_override_plus_v(cache[inject_name], v))]

    if mode == "resid":
        # 注入层之后的每一层 resid_post 都钉成 c_i + v
        for i in range(layer + 1, L):
            name = f"blocks.{i}.hook_resid_post"
            hooks.append((name, _const_override_plus_v(cache[name], v)))

    elif mode == "block":
        # 后续层输出回放干净值 → 无任何下游计算参与传播
        for i in range(layer + 1, L):
            for stem in ("hook_attn_out", "hook_mlp_out"):
                name = f"blocks.{i}.{stem}"
                hooks.append((name, _const_override(cache[name])))

    elif mode == "mlp_only":
        # 冻结 attention 输出 → 只有 MLP 能传播 v 的偏离。
        # 不依赖 hook_resid_mid（并行残差架构里没有这个点）。
        for i in range(layer + 1, L):
            name = f"blocks.{i}.hook_attn_out"
            hooks.append((name, _const_override(cache[name])))

    elif mode == "attn_only":
        # 冻结 MLP 输出 → 只有 attention 能传播 v 的偏离。
        for i in range(layer + 1, L):
            name = f"blocks.{i}.hook_mlp_out"
            hooks.append((name, _const_override(cache[name])))

    else:
        raise ValueError(f"unknown mode: {mode!r}")

    return hooks


@torch.no_grad()
def run_steered(
    model,
    tokens: torch.Tensor,
    cache: dict[str, torch.Tensor] | None = None,
    layer: int | None = None,
    v: torch.Tensor | None = None,
    mode: SteeringMode = "full",
) -> torch.Tensor:
    """跑一次（可能被干预的）forward，返回 logits。

    mode="full" 时不需要 cache/layer/v。
    """
    hooks = [] if mode == "full" else build_hooks(model, cache, layer, v, mode)
    return model.run_with_hooks(tokens, fwd_hooks=hooks)


# ----------------------------------------------------------------------
# 读出端干预：TO 的等价参考实现
# ----------------------------------------------------------------------
def direct_readout_logits(model, tokens: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """把 v 直接加到**最后一层**的残差输出上，再走 final norm + unembed。

    这是 (★) 的右侧：TO 从任何层注入都应当等于这个结果。
    verify.py 用它做 direct equivalence 检查（这也是最便宜的一次 forward）。
    """
    L = model.cfg.n_layers
    with torch.no_grad():
        return model.run_with_hooks(
            tokens, fwd_hooks=direct_readout_hooks(model, v)
        )


def norm_preserving_hooks(
    model, cache: dict[str, torch.Tensor], v: torch.Tensor
) -> FwdHooks:
    """np-TO 的 hook 形式：在最末层注入 v + c·r̂（模长保持）。

    与 norm_preserving_logits 同一个干涉，但返回 hooks 以便与
    answer_logprob_diff 这类"需要双序列 batch"的度量组合使用。
    """
    L = model.cfg.n_layers
    name = f"blocks.{L - 1}.hook_resid_post"
    r_last = cache[name]
    # 先按 v 的设备算好补偿量，再在 hook 里对齐到 act
    r_last = r_last.to(v.device) if r_last.device != v.device else r_last
    v_b = v.view(*([1] * (r_last.dim() - 1)), -1)
    c = norm_preserving_c(v_b, r_last)
    r_hat = r_last / r_last.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    delta = v_b + c.unsqueeze(-1) * r_hat

    def fn(act: torch.Tensor, hook) -> torch.Tensor:
        return act + _match(delta, act).expand_as(act)

    return [(name, fn)]


def direct_readout_hooks(model, v: torch.Tensor) -> FwdHooks:
    """TO 的读出端等价实现的 hook 形式。"""
    L = model.cfg.n_layers
    name = f"blocks.{L - 1}.hook_resid_post"

    def fn(act: torch.Tensor, hook) -> torch.Tensor:
        vb = _match(v, act).view(*([1] * (act.dim() - 1)), -1)
        return act + vb

    return [(name, fn)]


def norm_preserving_logits(
    model, tokens: torch.Tensor, cache: dict[str, torch.Tensor], v: torch.Tensor
) -> torch.Tensor:
    """np-TO 的 logits 形式。与 norm_preserving_hooks 等价。"""
    return model.run_with_hooks(
        tokens, fwd_hooks=norm_preserving_hooks(model, cache, v)
    )


def first_order_logits(
    model, tokens: torch.Tensor, cache: dict[str, torch.Tensor], v: torch.Tensor
) -> torch.Tensor:
    """一阶读出：z ≈ f(r) + J_f(r)·v，其中 f = unembed ∘ ln_final。

    用作 np-TO 的**正确性检查**：np-TO 与它在 O(‖v‖²) 内一致。
    而 "W_U·N(r) + W_U·v" 不是合法目标——它含径向分量、尺度还差一个
    √d/‖r‖ 因子，拿它做比对只会得到一个混合了两种效应的差。

    这里用 torch.func.jvp 精确求 JVP，因此**对 LayerNorm / RMSNorm 都适用**，
    不需要手写任何 norm 的 Jacobian。
    """
    L = model.cfg.n_layers
    r = cache[f"blocks.{L - 1}.hook_resid_post"]
    d = r.shape[-1]
    v_flat = v.to(r.dtype).view(-1)
    r2 = r.reshape(-1, d)
    v2 = v_flat.expand(r2.shape[0], d)

    def readout(h: torch.Tensor) -> torch.Tensor:
        return model.unembed(model.ln_final(h))

    # 注意：torch.func.jvp 不能在 torch.no_grad() 下调用（需要 AD 迹）。
    primal, tangent = torch.func.jvp(readout, (r2,), (v2,))
    z = (primal + tangent).reshape(*r.shape[:-1], -1).detach()
    return z


# ----------------------------------------------------------------------
# 便捷：一次拿到全部条件
# ----------------------------------------------------------------------
@torch.no_grad()
def all_conditions(
    model,
    tokens: torch.Tensor,
    layer: int,
    steering: SteeringVector,
) -> dict[str, torch.Tensor]:
    """给定注入层与向量，一次性算出所有条件的 logits。

    返回键：
        baseline     不干预
        steer        **full steering**：只在 l 层加 v，下游正常响应
        resid        TO：所有 resid_post[i>=l] 钉成 c_i + v（下游响应被丢弃）
        block        与 resid 等价的另一套实现（交叉验证用）
        mlp_only     只有 MLP 传播
        attn_only    只有 attention 传播
        direct       TO 的读出端等价实现（= 直接加在最末层）
        np_to        TO + 模长保持（剥离全局平坦化）
        first_order  np-TO 的一阶 JVP 近似（正确性检查用）

    **注意 steer 与 resid 的区别是整个项目的核心**：
        steer  感受野 = 下游层看到被改动的残差 → 含 mediated
        resid  感受野 = 只有 identity path     → 纯 direct
    之前的版本把 resid 当成了 "full"，导致 mediated 恒等于 0。
    """
    cache, logits_clean = capture_clean(model, tokens)
    L = model.cfg.n_layers
    r_ref = cache[f"blocks.{layer}.hook_resid_post"]
    v = steering.at_layer(r_ref)

    out = {
        "baseline": logits_clean,
        "steer": run_steered(model, tokens, cache, layer, v, "steer"),
        "resid": run_steered(model, tokens, cache, layer, v, "resid"),
        "block": run_steered(model, tokens, cache, layer, v, "block"),
        "mlp_only": run_steered(model, tokens, cache, layer, v, "mlp_only"),
        "attn_only": run_steered(model, tokens, cache, layer, v, "attn_only"),
        "direct": direct_readout_logits(model, tokens, v),
        "np_to": norm_preserving_logits(model, tokens, cache, v),
        "first_order": first_order_logits(model, tokens, cache, v),
    }
    return out


if __name__ == "__main__":
    print(__doc__)
