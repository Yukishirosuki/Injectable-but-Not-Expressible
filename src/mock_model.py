"""
最小可运行的假模型，用于在本地验证 hooks.py / verify.py 的正确性。

为什么需要它
------------------------------------------------------------------
真模型在服务器上，每次改动都要上传→跑→贴报错，一轮十几分钟。
而这个项目里最容易出错的**不是数值**，是：

  · hook 的施加顺序与 recompute 语义
  · 设备/dtype 对齐
  · 各模式（steer / resid / block / mlp_only / attn_only）的干涉语义
  · 读出端路径（unembed ∘ ln_final vs W_U 右乘）

这些**与模型大小无关**，一个 3 层、d_model=32 的假模型就能全部覆盖。
本文件实现一个严格遵守 TransformerLens 语义的极小 transformer，
让 verify.py 的 C1–C7 能在本地跑完。

TL 的 hook 语义（本文件严格照此实现）
------------------------------------------------------------------
串行残差（GPT-2 / Llama / Qwen）一个 block 内：

    pre   = r_{i-1}
    a     = attn(ln1(pre))          →  hook_attn_out 在此施加
    mid   = pre + a                 →  hook_resid_mid 在此施加
    m     = mlp(ln2(mid))           →  hook_mlp_out 在此施加
    post  = mid + m                 →  hook_resid_post 在此施加

**关键**：每个 hook 的输出都会**重算**下游。也就是说改了 hook_attn_out，
resid_mid 与 resid_post 都会随之变化。这正是 `_add_v`（full steering）
与 `_const_override_plus_v`（TO）产生不同结果的原因——
如果 hook 只是"读"而不影响下游，整篇论文的核心区分就不存在了。

并行残差（GPT-NeoX / Pythia / Falcon）：

    pre   = r_{i-1}
    a     = attn(ln1(pre))
    m     = mlp(ln1(pre))            ← 两个子层读同一个输入
    post  = pre + a + m
    没有 resid_mid

本文件两种都支持，用来验证 mlp_only / attn_only 的架构无关性。
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


class _HookPoint:
    """模拟 TL 的 HookPoint：只携带 name，供 hook 函数读取。"""

    def __init__(self, name: str):
        self.name = name


@dataclass
class MockCfg:
    n_layers: int
    d_model: int
    d_vocab: int
    parallel_residual: bool = False


class MockUnembed(nn.Module):
    """模拟 TL 的 Unembed 模块。

    两点必须与真实 TL 一致，否则测不出真实 bug：
      1. **权重叫 W_U，不是 weight**——这正是 Qwen2.5 上
         `model.unembed.weight` 抛 AttributeError 的原因。
      2. **W_U 的形状是 [d_model, d_vocab]**（不是 [d_vocab, d_model]），
         forward 做 `x @ W_U`。消费方必须处理朝向。
    """

    def __init__(self, d_model: int, d_vocab: int):
        super().__init__()
        self.W_U = nn.Parameter(torch.randn(d_model, d_vocab) * 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x @ self.W_U


class MockBlock(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.W_attn = nn.Linear(d_model, d_model, bias=False)
        self.W_mlp = nn.Linear(d_model, d_model, bias=False)

    def attn(self, pre: torch.Tensor) -> torch.Tensor:
        return self.W_attn(self.ln1(pre))

    def mlp(self, inp: torch.Tensor) -> torch.Tensor:
        return self.W_mlp(self.ln2(inp))


class MockModel(nn.Module):
    """严格遵守 TL hook 语义的极小 transformer。

    `run_with_hooks(tokens, fwd_hooks=[(name, fn)])` 的行为与真实模型一致：
    hook 的输出会传播到下游（recompute）。
    """

    def __init__(
        self,
        n_layers: int = 3,
        d_model: int = 32,
        d_vocab: int = 64,
        parallel_residual: bool = False,
        seed: int = 0,
    ):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.cfg = MockCfg(n_layers, d_model, d_vocab, parallel_residual)
        self.embed = nn.Embedding(d_vocab, d_model)
        self.blocks = nn.ModuleList([MockBlock(d_model) for _ in range(n_layers)])
        self.ln_final = nn.LayerNorm(d_model)
        self.unembed = MockUnembed(d_model, d_vocab)
        with torch.no_grad():
            for p in self.parameters():
                p.copy_(torch.randn_like(p, generator=g) * 0.3)

        # 与 TL 的 hook_dict 对齐的可用 hook 名清单
        self.hook_dict = self._build_hook_dict()

    def _build_hook_dict(self) -> dict[str, _HookPoint]:
        d: dict[str, _HookPoint] = {}
        stems = ["hook_resid_pre", "hook_attn_out", "hook_mlp_out", "hook_resid_post"]
        if not self.cfg.parallel_residual:
            stems.insert(2, "hook_resid_mid")
        for i in range(self.cfg.n_layers):
            for s in stems:
                name = f"blocks.{i}.{s}"
                d[name] = _HookPoint(name)
        return d

    def to_tokens(self, text: str, prepend_bos: bool = False) -> torch.Tensor:
        """确定性伪 tokenizer：按字符码取模映射到 vocab。长度 = 字符数。"""
        ids = [(ord(c) % (self.cfg.d_vocab - 1)) + 1 for c in text]
        if prepend_bos:
            ids = [0] + ids
        return torch.tensor([ids], dtype=torch.long)

    def to_string(self, ids: torch.Tensor) -> str:
        """伪 detokenizer：把 id 反向映射回单个字符。

        Mock 的 vocab 只有 64，无法真有意义地还原文本。这里返回一个
        **含数字的占位串**，让下游的"抽第一个整数"逻辑有东西可处理，
        从而能端到端跑通 freegen 的管道。真实语义不在测试范围内。
        """
        flat = ids.reshape(-1).tolist()
        # 用 id 直接当"数字"回写，模拟模型输出一个数
        if not flat:
            return ""
        return f" {sum(flat) % 1000}"

    @property
    def tokenizer(self):
        """给 metrics.generate_manual 用的最小 tokenizer 垫片。"""
        return _MockTokenizer()

    def run_with_hooks(self, tokens: torch.Tensor, fwd_hooks=None) -> torch.Tensor:
        if tokens.dim() == 1:
            tokens = tokens.unsqueeze(0)

        # 按 hook 名归组，保持注册顺序
        hooks: dict[str, list] = {}
        for name, fn in (fwd_hooks or []):
            hooks.setdefault(name, []).append(fn)

        def apply(name: str, act: torch.Tensor) -> torch.Tensor:
            for fn in hooks.get(name, []):
                act = fn(act, _HookPoint(name))
            return act

        par = self.cfg.parallel_residual
        r = self.embed(tokens)

        for i, blk in enumerate(self.blocks):
            p = f"blocks.{i}."
            pre = apply(p + "hook_resid_pre", r)
            a = blk.attn(pre)
            a = apply(p + "hook_attn_out", a)

            if par:
                # 两个子层读同一个输入 → 没有 resid_mid
                m = blk.mlp(pre)
                m = apply(p + "hook_mlp_out", m)
                r = apply(p + "hook_resid_post", pre + a + m)
            else:
                mid = pre + a                       # ← 用**已 hook** 的 a 重算
                mid = apply(p + "hook_resid_mid", mid)
                m = blk.mlp(mid)                    # ← 用**已 hook** 的 mid 重算
                m = apply(p + "hook_mlp_out", m)
                r = apply(p + "hook_resid_post", mid + m)

        return self.unembed(self.ln_final(r))


class _MockTokenizer:
    """空垫片：让 metrics.generate_manual 能拿到 eos_token_id。"""

    eos_token_id = None
    pad_token_id = None


def make_mock(parallel: bool = False, seed: int = 0) -> MockModel:
    m = MockModel(parallel_residual=parallel, seed=seed)
    m.eval()
    return m
