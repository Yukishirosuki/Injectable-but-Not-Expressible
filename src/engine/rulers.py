"""三个尺子的统一实现：给定一个条件集合，产出 e_base / e_full / e_to / e_np_to。

口径必须单一
------------------------------------------------------------------
pilot 的 P5 用的是"末位 logits 均值之和"这个占位量表，和方案里的三个尺子
不是一回事。如果四个数据集各自实现一遍尺子，最小的分歧（取哪个位置、
KL 方向、答案 token 怎么切）就会变成相图上的差异。

所以这里把三个尺子写死，四个数据集只能选，不能改。

    ans_given_trace   teacher-force 固定 CoT/回答前缀，在答案位取 log-prob 差
    trace_kl          KL(p_base ‖ p_steered) 在回答 token 位置上求和
    full_gen          自由生成 + judge

四个条件
------------------------------------------------------------------
    baseline  不干预
    steer     full（下游响应）        → e_full
    resid     transport-only          → e_to
    np_to     norm-preserving TO      → e_np_to

注意 `resid` 与 `np_to` 在 full_gen 上也有定义，但需要**逐 token 重新注入**
且要在 TO 语义下生成——见本文件末尾的实现说明。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import torch

NAN = float("nan")

CONDITIONS = ("baseline", "steer", "resid", "np_to")


# ----------------------------------------------------------------------
# 尺子 1：E_ans|trace
# ----------------------------------------------------------------------
@torch.no_grad()
def ans_given_trace(
    backend,
    prompt_tokens: torch.Tensor,
    correct_ids: torch.Tensor,
    incorrect_ids: torch.Tensor,
    layer: int,
    v: torch.Tensor,
) -> dict[str, float]:
    """在**固定的**推理/回答前缀之后，比较正确答案与错误答案的 log-prob。

    prompt_tokens 是"问题 + 推理前缀"（**不含答案**）；correct_ids /
    incorrect_ids 是两个等长答案的 token id。四个条件都在同一个完整序列上跑，
    所以差异只能来自注入。

    返回 {condition: logp(correct) − logp(incorrect)}。

    ★ 这里曾经有一个索引错误：旧实现只把 prompt_tokens 喂给 conditions()，
    再用 `answer_logprob(logits, n_p, correct_ids)` 去读答案位。但序列长度
    就是 n_p，答案 token 根本不在里面，读取会越界/错位——而形状检查看不出
    问题，只会给出一个"看起来像负效应"的数。必须把答案拼进序列再前向。

    两个答案必须等 token 数才能放进同一个 batch（与 metrics.answer_logprob_diff
    的要求一致）。不等长时调用方应先过滤。
    """
    from ..metrics import answer_logprob

    if correct_ids.shape[1] != incorrect_ids.shape[1]:
        raise ValueError(
            "correct 与 incorrect 的答案 token 数必须相同才能同 batch 打分："
            f"{correct_ids.shape[1]} vs {incorrect_ids.shape[1]}"
        )
    n_p = int(prompt_tokens.shape[1])

    # 两个序列拼成 batch=2：0 = correct，1 = incorrect
    seq = torch.cat([
        torch.cat([prompt_tokens, correct_ids], dim=1),
        torch.cat([prompt_tokens, incorrect_ids], dim=1),
    ], dim=0)

    conds = backend.conditions(seq, layer, v)

    out: dict[str, float] = {}
    for name, logits in conds.items():
        if name.startswith("_"):
            continue
        lp_c = answer_logprob(logits, n_p, correct_ids[0], batch_index=0)
        lp_i = answer_logprob(logits, n_p, incorrect_ids[0], batch_index=1)
        out[name] = float((lp_c - lp_i).item())
    return out


# ----------------------------------------------------------------------
# 尺子 2：E_trace（KL）
# ----------------------------------------------------------------------
@torch.no_grad()
def trace_kl(
    backend,
    prompt_tokens: torch.Tensor,
    cont_tokens: torch.Tensor,
    layer: int,
    v: torch.Tensor,
) -> dict[str, float]:
    """KL(p_base ‖ p_cond)，在续写 token 位置上求和。

    contract F-18 固定方向为 base→steered。换方向数值会变，论文里要写清。

    **注意 TO 条件的 KL 是一个"反事实"量**：TO 把下游全部钉死，
    它的 per-position 分布不是任何真实运行的分布。它仍然有定义
    （同一套 hook 作用在 teacher-forced 序列上），但解释时要小心：
    它回答的是"如果只有直通路，轨迹会被改多少"，而不是"模型会怎么想"。
    """
    from ..metrics import e_trace_kl, per_position_logprobs

    seq = torch.cat([prompt_tokens, cont_tokens], dim=1)
    base_lp = per_position_logprobs(backend.model, prompt_tokens, cont_tokens)

    # 各条件用同一套 hooks —— 与 conditions() 的实现必须一致。
    # 注意：cache 必须基于 seq（prompt+cont）构造，因为 forward 跑的是 seq。
    # 若用 prompt 造 cache，覆盖值长度 = prompt，与 seq 不匹配 → expand 崩
    # （trace_kl 是 teacher-forced、序列固定，所以 seq 就是干净基线）。
    hooks_by_cond = _hooks_for_conditions(backend, seq, layer, v)
    out: dict[str, float] = {"baseline": 0.0}
    for name in ("steer", "resid", "np_to"):
        lp = per_position_logprobs(
            backend.model, prompt_tokens, cont_tokens, hooks_by_cond.get(name)
        )
        out[name] = float(e_trace_kl(base_lp, lp, sum_over_positions=True).item())
    return out


def _hooks_for_conditions(backend, tokens, layer, v):
    """构造与 conditions() 语义一致的 hooks。

    **这里必须复用 hooks.build_hooks，不能另写一套。**
    C7（steer ≠ resid）验证的是 hooks.py 的实现；在这里重写等于绕过验证。
    """
    from ..hooks import build_hooks, capture_clean, norm_preserving_hooks
    from .backends import _as_vector

    cache, _ = capture_clean(backend.model, tokens)
    r_ref = cache[f"blocks.{layer}.hook_resid_post"]
    v_eff = _as_vector(v, r_ref, backend.model.cfg)
    return {
        "steer": build_hooks(backend.model, cache, layer, v_eff, "steer"),
        "resid": build_hooks(backend.model, cache, layer, v_eff, "resid"),
        "np_to": norm_preserving_hooks(backend.model, cache, v_eff),
    }


# ----------------------------------------------------------------------
# 尺子 3：E_full（自由生成）
# ----------------------------------------------------------------------
@torch.no_grad()
def full_gen(
    backend,
    prompt_tokens: torch.Tensor,
    layer: int,
    v: torch.Tensor,
    *,
    judge,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    gold: str | None = None,
) -> dict[str, float]:
    """四个条件各生成一次，用 judge 打分。

    **TL 后端下每一步都重跑 forward**（无 KV cache），比 HF 慢约 5–10 倍。
    这是有意的取舍：TO / np_to 需要"覆盖"语义，而 HF 的 ResidualInjector
    只实现了"加"。要按 TO 语义生成，必须在每个 decode step 重新跑干净
    前向再覆盖——那等于在 HF 里重写一遍 hooks.py，风险大于收益。

    运行时预算见 contract §3：full_gen 只在稀疏网格上跑。
    """
    n_p = int(prompt_tokens.shape[1])
    out: dict[str, float] = {}
    for name in CONDITIONS:
        gen = _generate_full_gen(
            backend, prompt_tokens, layer, v, name,
            max_new_tokens=max_new_tokens, temperature=temperature,
        )
        text = backend.decode(gen[:, n_p:])
        out[name] = _score(judge, text, gold)
    return out


def _score(judge, text: str, gold: str | None = None) -> float:
    """统一调用判分器。

    判分器有两种签名：词表判分器 `(text)` 与抽取式判分器 `(text, gold)`。
    这里先按两参数调，遇到 TypeError 再退回单参数——这样测试里的 lambda
    仍然可用，而 C 包的 reference_choice 也能拿到 gold。
    """
    try:
        return float(judge(text, gold))
    except TypeError:
        return float(judge(text))


def _generate_full_gen(
    backend, prompt_tokens, layer, v, name, *, max_new_tokens, temperature
):
    """自由生成，每个 decode step 重新注入。

    为什么不能复用 `_hooks_for_conditions`：
      它的 TO 钩子（resid/np_to）把 cache 值按**固定输入长度**构造，生成时
      序列变长，`expand_as(act)` 会崩（rulers.py 顶部注释的"逐 token 重新注入"
      正是这个缺口的实现）。TO 语义要求"每一步都以当前序列为干净基线"，
      所以这里在每一步先跑干净 forward 拿 cache，再按条件注入。

    baseline / steer 走简单路径（无需 cache）：
      baseline  不干预
      steer     `_add_v`（对任意长度安全）
    resid / np_to 每步重 cache：
      resid    覆盖注入层及之后为 c_i + v（transport-only）
      np_to    最末层 norm-preserving 注入
    """
    from ..hooks import build_hooks, capture_clean, norm_preserving_hooks
    from ..metrics import generate_manual
    from .backends import _as_vector

    n_p = int(prompt_tokens.shape[1])
    out = prompt_tokens
    eos = getattr(backend.tokenizer, "eos_token_id", None)
    finished = torch.zeros(out.shape[0], dtype=torch.bool, device=out.device)

    if name == "baseline":
        return generate_manual(
            backend.model, prompt_tokens,
            max_new_tokens=max_new_tokens, temperature=temperature,
            eos_token_id=eos,
        )

    # 预取一次 v 的对齐形态（设备/dtype）
    r_ref0, _ = capture_clean(backend.model, prompt_tokens)
    r_ref0 = r_ref0[f"blocks.{layer}.hook_resid_post"]
    v_eff = _as_vector(v, r_ref0, backend.model.cfg)

    if name == "steer":
        # 加向量，不依赖 cache 长度 → 变长安全
        from ..hooks import _add_v
        hooks = [(f"blocks.{layer}.hook_resid_post", _add_v(v_eff))]
        return generate_manual(
            backend.model, prompt_tokens, max_new_tokens=max_new_tokens,
            temperature=temperature, fwd_hooks=hooks, eos_token_id=eos,
        )

    for _ in range(max_new_tokens):
        cur = out
        cache, _ = capture_clean(backend.model, cur)
        if name == "resid":
            hooks = build_hooks(backend.model, cache, layer, v_eff, "resid")
        elif name == "np_to":
            hooks = norm_preserving_hooks(backend.model, cache, v_eff)
        else:
            raise ValueError(f"未知生成条件 {name!r}")
        logits = backend.model.run_with_hooks(cur, fwd_hooks=hooks)
        nxt = logits[:, -1, :]
        if temperature <= 0:
            tok = nxt.argmax(dim=-1, keepdim=True)
        else:
            probs = torch.softmax(nxt / temperature, dim=-1)
            tok = torch.multinomial(probs, num_samples=1)
        if eos is not None:
            tok = torch.where(finished.unsqueeze(-1), torch.full_like(tok, eos), tok)
            finished |= tok.squeeze(-1) == eos
        out = torch.cat([out, tok], dim=1)
        if eos is not None and bool(finished.all()):
            break
    return out


# ----------------------------------------------------------------------
# 统一入口
# ----------------------------------------------------------------------
RULER_KEYS = {
    "ans_given_trace": ("baseline", "steer", "resid", "np_to"),
    "trace_kl": ("baseline", "steer", "resid", "np_to"),
    "full_gen": ("baseline", "steer", "resid", "np_to"),
}


def run_ruler(name: str, *args, **kwargs) -> dict[str, float]:
    if name == "ans_given_trace":
        return ans_given_trace(*args, **kwargs)
    if name == "trace_kl":
        return trace_kl(*args, **kwargs)
    if name == "full_gen":
        return full_gen(*args, **kwargs)
    raise ValueError(f"未知尺子 {name!r}")


def to_cell_values(metrics_by_cond: dict[str, float], *, n: int, **diag):
    """把 {condition: value} 转成四个数，并补上诊断。"""
    from .decompose import make_cell

    missing = [c for c in CONDITIONS if c not in metrics_by_cond]
    if missing:
        raise KeyError(f"条件缺失: {missing}")
    return make_cell(
        e_base=metrics_by_cond["baseline"],
        e_full=metrics_by_cond["steer"],
        e_to=metrics_by_cond["resid"],
        e_np_to=metrics_by_cond["np_to"],
        n=n,
        **diag,
    )


# ----------------------------------------------------------------------
# 一致性自检：尺子之间的方向关系
# ----------------------------------------------------------------------
def check_sign_consistency(cells: Sequence) -> list[str]:
    """跨尺子的符号检查。

    理论预期（方案 §4.4 的推理）：
        direct 分量只改答案不改推理 → 在 ans_given_trace 上有效，在 trace_kl 上小
        mediated 分量改后续计算     → 在 trace_kl 上明显

    这不是硬判据（效应可以很小），但**如果 direct 在 trace_kl 上比在
    ans_given_trace 上还大**，说明分解或尺子实现有问题，要查。
    """
    warnings = []
    by_ruler = {getattr(c, "ruler", None): c for c in cells if getattr(c, "ruler", None)}
    a = by_ruler.get("ans_given_trace")
    k = by_ruler.get("trace_kl")
    if a and k and not a.is_degenerate and not k.is_degenerate:
        if abs(k.direct) > abs(a.direct) * 2 + 1e-9 and abs(a.direct) > 1e-6:
            warnings.append(
                f"direct 在 trace_kl 上（{k.direct:.4g}）远大于 ans_given_trace（{a.direct:.4g}）。"
                f"direct 按理不该改轨迹——查 KL 的 hooks 是否用了 steer 而非 TO"
            )
    return warnings
