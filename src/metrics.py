"""
三个行为度量（"三把尺子"）。

为什么需要三个
------------------------------------------------------------------
只看"答案对错"会**看不见**最重要的 mediated 效应——因为它改变的是
**推理轨迹**，而最终答案可能碰巧还对。三个度量的严格性递减、覆盖面递增：

    E_ans|trace   固定推理过程，只看答案偏好        最严格，无轨迹分叉
    E_trace       看推理过程本身有没有被改写        中间层
    E_full        端到端行为                         最宽松，含轨迹分叉

预注册的核心预测（写进论文，跑之前先写下）：
  - direct 分量只改答案、不改推理 → 在 E_ans|trace 上有效，在 E_trace 上几乎无影响。
  - mediated 分量要改后续计算 → 会改动推理轨迹 → E_trace 上有明显 KL。
所以把 (direct 占比, E_trace) 画成散点图，应当**负相关**。
如果这个预测失败，说明"direct/mediated"这套区分没有行为对应物——
这本身是要报的结果，不是要藏起来的失败。

度量口径提醒
------------------------------------------------------------------
所有比较都必须在**同一批别、同一 generation 参数、同一 prompt 模板**下做。
E_full 的分数差要用 paired 统计（同题同模型），别用两组独立均值的 t 检验——
配对比独立敏感得多，而且题目难度是主要方差来源。
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Callable, Sequence

import torch

FwdHook = tuple[str, Callable]


# ----------------------------------------------------------------------
# 带 hook 的生成
# ----------------------------------------------------------------------
@contextmanager
def with_hooks(model, fwd_hooks: list[FwdHook]):
    """在 with 块内的所有 forward 都应用 fwd_hooks。

    优先用 TransformerLens 的 model.hooks 上下文管理器（快）；
    不可用时退化为"手动逐 token 生成"（见 generate_manual）。
    """
    if hasattr(model, "hooks"):
        with model.hooks(fwd_hooks=fwd_hooks):
            yield
    else:
        raise RuntimeError(
            "model 没有 .hooks 上下文管理器；请用 generate_manual() 逐 token 生成"
        )


@torch.no_grad()
def generate_manual(
    model,
    tokens: torch.Tensor,
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    fwd_hooks: list[FwdHook] | None = None,
    eos_token_id: int | None = None,
) -> torch.Tensor:
    """逐 token 生成，每一步都重新应用 fwd_hooks。

    比 model.generate 慢，但**完全不依赖 TL 版本**，且保证 hook 在每一步生效。
    机制主实验（小规模、需要精确对齐）建议用它；大批量 E_full 再用快路径。
    """
    fwd_hooks = fwd_hooks or []
    # tokenizer 可能不存在（如测试用的 mock 模型）→ 退化为无 EOS 停止
    tok = getattr(model, "tokenizer", None)
    eos = eos_token_id if eos_token_id is not None else getattr(tok, "eos_token_id", None)
    out = tokens
    finished = torch.zeros(out.shape[0], dtype=torch.bool, device=out.device)

    for _ in range(max_new_tokens):
        logits = model.run_with_hooks(out, fwd_hooks=fwd_hooks)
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
# 尺子 1：E_ans|trace —— 答案序列的 log-prob 差
# ----------------------------------------------------------------------
# 为什么不能只算"最后一位的 logit 差"
# -------------------------------------------------------------------
# logit 差要求答案编码成**单个 token**，否则没定义。但常见 tokenizer
# （Pythia / GPT-NeoX 等）把数字**逐位切开**：
#     " 506"  →  [" 5", "0", "6"]        （3 个 token）
# 于是"单 token 答案"这个过滤条件会把所有算术样本都丢掉。
#
# 正确做法是**答案序列的 log-prob 之和**，它是 logit 差的严格推广：
#     logit 差   = z_correct − z_incorrect
#     logprob 差 = logsoftmax(z)_c − logsoftmax(z)_i
#                = (z_c − logZ) − (z_i − logZ) = z_c − z_i     ← 完全相同
# 单 token 时两者等价；多 token 时前者无定义，而后者自然可用。
def answer_logprob(
    logits: torch.Tensor,
    prompt_len: int,
    answer_ids: torch.Tensor,
    batch_index: int = 0,
) -> torch.Tensor:
    """答案序列在给定 prompt 下的 log-prob 之和（teacher forcing）。

    Args:
        logits: [batch, seq, vocab]，seq = prompt_len + answer_len
        prompt_len: prompt 的 token 数（prompt_tokens.shape[1]）
        answer_ids: [answer_len] 答案的 token id
        batch_index: 取 batch 里第几个样本

    Returns: 标量，Σ_t log p(answer_t | prompt, answer_<t)
    """
    n_a = answer_ids.shape[0]
    if n_a == 0:
        return torch.tensor(0.0, device=logits.device)
    # 预测答案第 t 个 token 的 logits 在位置 prompt_len - 1 + t
    start = prompt_len - 1
    if start < 0:
        raise ValueError(
            f"prompt_len={prompt_len}：没有位置可用来预测第一个答案 token。"
            "确认 prompt 至少含 BOS 或一个 token。"
        )
    sel = logits[batch_index, start : start + n_a, :].float()
    lp = torch.log_softmax(sel, dim=-1)
    return lp.gather(1, answer_ids.view(-1, 1)).sum()


def answer_logprob_diff(
    model,
    prompt_tokens: torch.Tensor,
    correct_tokens: torch.Tensor,
    incorrect_tokens: torch.Tensor,
    fwd_hooks: list[FwdHook] | None = None,
) -> torch.Tensor:
    """logp(correct | prompt) − logp(incorrect | prompt)。

    调用方保证正负答案 token 数相同（tokenize_pairs 已过滤），
    所以两条序列等长，可以拼成一个 batch 一次 forward。

    **这是 E_ans|trace 的通用形式**：单 token 答案时退化为 logit 差。
    """
    if correct_tokens.shape[1] != incorrect_tokens.shape[1]:
        raise ValueError(
            "正负答案 token 数必须相同才能同 batch 打分："
            f"{correct_tokens.shape[1]} vs {incorrect_tokens.shape[1]}"
        )
    n_p = prompt_tokens.shape[1]
    seq = torch.cat(
        [
            torch.cat([prompt_tokens, correct_tokens], dim=1),
            torch.cat([prompt_tokens, incorrect_tokens], dim=1),
        ],
        dim=0,
    )
    logits = model.run_with_hooks(seq, fwd_hooks=fwd_hooks or [])
    lp_c = answer_logprob(logits, n_p, correct_tokens[0], batch_index=0)
    lp_i = answer_logprob(logits, n_p, incorrect_tokens[0], batch_index=1)
    return lp_c - lp_i


def logit_diff(
    logits: torch.Tensor,
    correct_ids: torch.Tensor,
    incorrect_ids: torch.Tensor | Sequence[torch.Tensor],
    position: int = -1,
) -> torch.Tensor:
    """logit(正确答案) − mean(logit(错误选项))，逐样本返回。

    仅在**答案确实编码成单个 token** 时使用（如 MCQA 的 A/B/C/D 标签）。
    开放答案（数字、短语）请用 answer_logprob_diff。

    Args:
        logits: [batch, seq, vocab]
        correct_ids: [batch]
        incorrect_ids: [batch] 或长度不等的 id 列表（每题错误选项数可不同）
        position: 取哪个位置的 logits
    """
    z = logits[:, position, :]
    pos = z.gather(1, correct_ids.view(-1, 1)).squeeze(1)

    if isinstance(incorrect_ids, torch.Tensor) and incorrect_ids.dim() == 2:
        neg = z.gather(1, incorrect_ids).mean(dim=1)
    else:  # 变长：逐样本求均值
        vals = []
        for i, ids in enumerate(incorrect_ids):
            ids_t = torch.as_tensor(ids, device=z.device).view(-1)
            vals.append(z[i].gather(0, ids_t).mean())
        neg = torch.stack(vals)
    return pos - neg


@torch.no_grad()
def e_ans_given_trace(
    model,
    prompt_tokens: torch.Tensor,
    cot_tokens: torch.Tensor,
    correct_ids: torch.Tensor,
    incorrect_ids,
    fwd_hooks: list[FwdHook] | None = None,
) -> torch.Tensor:
    """teacher-force 一段**固定的** CoT，只读最后答案位的 logit 差。

    推理轨迹完全不变，所以这里没有跨 rollout 的对齐问题——
    这是 direct/mediated 分解唯一可以严格做的度量。

    Returns: [batch] 的 logit 差。
    """
    seq = torch.cat([prompt_tokens, cot_tokens], dim=1)
    logits = model.run_with_hooks(seq, fwd_hooks=fwd_hooks or [])
    return logit_diff(logits, correct_ids, incorrect_ids, position=-1)


# ----------------------------------------------------------------------
# 尺子 2：E_trace —— CoT 轨迹 KL 与改写率
# ----------------------------------------------------------------------
@torch.no_grad()
def per_position_logprobs(
    model,
    prompt_tokens: torch.Tensor,
    cot_tokens: torch.Tensor,
    fwd_hooks: list[FwdHook] | None = None,
) -> torch.Tensor:
    """teacher-force prompt + CoT，返回**每个 CoT 位置**的 log-softmax 分布。

    Returns: [batch, n_cot, vocab] 的 log 概率。
    """
    seq = torch.cat([prompt_tokens, cot_tokens], dim=1)
    logits = model.run_with_hooks(seq, fwd_hooks=fwd_hooks or [])
    p = prompt_tokens.shape[1]
    n = cot_tokens.shape[1]
    # 位置 p-1 .. p+n-2 的 logits 预测 cot 的第 0 .. n-1 个 token
    sel = logits[:, p - 1 : p - 1 + n, :].float()
    return torch.log_softmax(sel, dim=-1)


def e_trace_kl(
    lp_base: torch.Tensor, lp_steered: torch.Tensor, sum_over_positions: bool = True
) -> torch.Tensor:
    """E_trace：KL(p_base ‖ p_steered) 在 CoT 位置上求和（或求平均），再对样本取平均。

    方向说明：用 KL(p_base ‖ p_steered) 是因为 p_base 是"自然分布"，
    对它的期望有明确解释（steering 造成的编码代价）。方向会影响数值大小，
    论文里要写清用的是哪个方向。
    """
    p = lp_base.exp()
    kl = (p * (lp_base - lp_steered)).sum(dim=-1)  # [batch, n_cot]
    return kl.sum(dim=1).mean() if sum_over_positions else kl.mean()


def trajectory_change_rate(
    base_texts: Sequence[str], steered_texts: Sequence[str]
) -> float:
    """轨迹改写率：逐 token 不一致率（长度不同时按最长对齐，缺位算不一致）。"""
    if not base_texts:
        return 0.0
    tot = mism = 0
    for a, b in zip(base_texts, steered_texts):
        ta, tb = a.split(), b.split()
        n = max(len(ta), len(tb))
        tot += n
        mism += sum(1 for i in range(n) if i >= len(ta) or i >= len(tb) or ta[i] != tb[i])
    return mism / max(tot, 1)


# ----------------------------------------------------------------------
# 尺子 3：E_full —— 自由生成 + 判定
# ----------------------------------------------------------------------
@dataclass
class EFullResult:
    base_scores: torch.Tensor
    steered_scores: torch.Tensor

    @property
    def delta(self) -> torch.Tensor:
        """逐样本的配对差。报这个，而不是两组均值的差。"""
        return self.steered_scores - self.base_scores

    def summary(self) -> dict[str, float]:
        d = self.delta.float()
        n = d.numel()
        return {
            "mean_delta": d.mean().item(),
            "std_delta": d.std().item() if n > 1 else 0.0,
            "se_delta": (d.std() / n**0.5).item() if n > 1 else 0.0,
            "base_mean": self.base_scores.float().mean().item(),
            "steered_mean": self.steered_scores.float().mean().item(),
            "n": n,
        }


def answer_match_score(generations: Sequence[str], golds: Sequence[str]) -> torch.Tensor:
    """最简单可靠的判定：从生成文本里抽最终答案，与 gold 做规范化字符串匹配。

    抽答案的规则要针对具体数据集写（"#### 42" / "\\boxed{42}" / "Answer: 42"）。
    这里只做规范化 + 末次出现匹配，作为 Day1-3 的起步实现。
    正式实验请换成严格验证器，并**同时报告 parse failure rate**。
    """
    import re

    def norm(s: str) -> str:
        s = s.strip().lower()
        s = re.sub(r"[\s,]+", "", s)
        s = s.rstrip(".0") if re.fullmatch(r"-?\d+\.?0*", s) else s
        return s

    scores = []
    for gen, gold in zip(generations, golds):
        g = norm(gold)
        m = re.findall(r"-?\d+(?:\.\d+)?", gen.replace(",", ""))
        scores.append(1.0 if m and norm(m[-1]) == g else 0.0)
    return torch.tensor(scores, dtype=torch.float32)


def parse_failure_rate(generations: Sequence[str]) -> float:
    """无法从生成里抽出任何答案的比例。

    必须和 E_full 一起报：steering 的"增益"经常只是把原本解析失败的回答
    变得可解析了。这个数字是论文里最便宜、也最容易致命的一个检查。
    """
    import re

    bad = sum(1 for g in generations if not re.findall(r"-?\d+(?:\.\d+)?", g.replace(",", "")))
    return bad / max(len(generations), 1)


# ----------------------------------------------------------------------
# 输出长度 —— 必备的伪影指标
# ----------------------------------------------------------------------
def mean_output_length(generations: Sequence[str]) -> float:
    """平均 token 数。DiffMean 会吸收长度方向，这是已知失败模式，
    所以长度分布必须与 E_full 一起报。"""
    if not generations:
        return 0.0
    return sum(len(g.split()) for g in generations) / len(generations)


def length_matched_pairs(
    base_gens: Sequence[str], steered_gens: Sequence[str], tol: float = 0.15
) -> list[int]:
    """返回**长度匹配**的样本下标。

    跑一个只保留长度差异在 tol 以内样本的敏感性分析：
    如果 steering 的增益在长度匹配子集上消失，那增益就是长度伪影。
    """
    idx = []
    for i, (a, b) in enumerate(zip(base_gens, steered_gens)):
        la, lb = len(a.split()), len(b.split())
        if la == 0:
            continue
        if abs(lb - la) / la <= tol:
            idx.append(i)
    return idx
