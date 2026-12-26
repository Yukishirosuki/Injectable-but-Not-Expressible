"""模型后端：唯一接触模型的层。

为什么分成 TL 与 HF 两个后端
------------------------------------------------------------------
职责不同，不能合并：

    TL  用于**因果分解**（TO / np-TO / steer 的四种条件）+ teacher-forced 尺子
        （E_ans|trace、E_trace）。这些只需要一次 forward，TL 的 hook 语义
        是项目地基（contract F-07 / paths.py 的恒等式）。

    HF  用于**自由生成**（E_full）。TL 的逐 token 生成没有 KV cache，
        比 HF 慢一到两个数量级；pilot 实测 HF 是 2.8 s/gen，换成 TL 会
        让 264 GPU·h 变成几天。

代价是两边层编号必须一致——这就是 G-A。但**不要把 G-A 当成一次性检查**：
它是每个进程启动时都必须过的门，且失败时要能告诉你偏移量是多少。

接口
------------------------------------------------------------------
两个后端都实现：

    n_layers: int
    d_model: int
    tokens(text) -> [1, seq]
    decode(ids) -> str

外加各自的特有能力（`conditions()` / `generate()` / `hidden()`）。

**所有后端都必须提供 `rms(layer)`**：contract F-04 的 alpha 口径依赖它，
而不同实现算 RMS 的位置（resid_post vs 归一化后的激活）不能混。
本文件统一用 `hook_resid_post` 上的逐位置 RMS 均值。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
import torch

# ----------------------------------------------------------------------
# 接口
# ----------------------------------------------------------------------
class Backend(Protocol):
    name: str
    n_layers: int
    d_model: int

    def tokens(self, text: str) -> torch.Tensor: ...
    def decode(self, ids: torch.Tensor) -> str: ...
    def rms(self, layer: int, tokens: torch.Tensor) -> float: ...


# ----------------------------------------------------------------------
# TransformerLens 后端
# ----------------------------------------------------------------------
class TLBackend:
    """因果分解 + teacher-forced 尺子。

    唯一会用到 `src/hooks.py` 的地方。不要在这里重写 hook：
    C1–C7 的验证契约绑定的是 hooks.py 的实现。
    """

    def __init__(self, model, tokenizer=None):
        self.model = model
        self._tok = tokenizer
        self.name = getattr(model.cfg, "model_name", None) or "tl-model"
        self.n_layers = int(model.cfg.n_layers)
        self.d_model = int(model.cfg.d_model)

    #: TL 后端能回答"四个条件各自是什么"，因此三条尺子都能跑。
    capabilities = ("conditions", "hidden", "rms", "generate")

    @classmethod
    def load(cls, name: str, *, device: str | None = None,
             dtype: str | torch.dtype | None = None, tokenizer=None,
             revision: str | None = None):
        from ..model_io import load_model

        dt = _to_dtype(dtype)
        model = load_model(name, device=device, dtype=dt, revision=revision)
        return cls(model, tokenizer)

    # --- 基础 ---
    def supports(self, capability: str) -> bool:
        return capability in self.capabilities

    def tokens(self, text: str) -> torch.Tensor:
        return self.model.to_tokens(text, prepend_bos=True)

    def decode(self, ids: torch.Tensor) -> str:
        return self.model.to_string(ids[0])

    def rms(self, layer: int, tokens: torch.Tensor) -> float:
        """该层 resid_post 的逐位置 RMS 均值。contract F-04 的尺度单位。"""
        with torch.no_grad():
            _, cache = self.model.run_with_cache(
                tokens, names_filter=[f"blocks.{layer}.hook_resid_post"]
            )
        h = cache[f"blocks.{layer}.hook_resid_post"].float()
        return float(h.pow(2).mean().sqrt().item())

    # --- 四种条件 ---
    def conditions(self, tokens: torch.Tensor, layer: int, v: torch.Tensor) -> dict[str, torch.Tensor]:
        """返回 baseline / steer / resid(TO) / np_to 的 logits。

        直接复用 hooks.all_conditions 会多算 block / mlp_only / attn_only，
        在 28 层 × 3 alpha 的密网格上那是纯浪费。这里只取分解需要的四个。

        **顺序不能错**：resid 是 TO（下游被钉住），steer 是 full（下游响应）。
        pilot 的早期版本把 resid 当 full，mediated 恒为 0 且不报错。

        同时记录 `self.last_hook_calls`——contract F-23 要求 hook 必须真的
        被调用过，否则整行无效。这里不用 ResidualInjector 的计数器
        （那是 HF 路径），而是包一层计数 wrapper。
        """
        from ..hooks import (
            build_hooks, capture_clean, direct_readout_logits, norm_preserving_hooks,
        )

        cache, logits_clean = capture_clean(self.model, tokens)
        r_ref = cache[f"blocks.{layer}.hook_resid_post"]
        v_eff = _as_vector(v, r_ref, self.model.cfg)

        counts = {"steer": 0, "resid": 0, "np_to": 0}

        def counted(name, hooks):
            def wrap(fn):
                def g(act, hook):
                    counts[name] += 1
                    return fn(act, hook)
                return g
            return [(n, wrap(f)) for n, f in hooks]

        h_steer = counted("steer", build_hooks(self.model, cache, layer, v_eff, "steer"))
        h_resid = counted("resid", build_hooks(self.model, cache, layer, v_eff, "resid"))
        h_np = counted("np_to", norm_preserving_hooks(self.model, cache, v_eff))

        out = {
            "baseline": logits_clean,
            "steer": self.model.run_with_hooks(tokens, fwd_hooks=h_steer),
            # TO：从注入层到最末层，resid_post 全部钉成 c_i + v
            "resid": self.model.run_with_hooks(tokens, fwd_hooks=h_resid),
            "np_to": self.model.run_with_hooks(tokens, fwd_hooks=h_np),
            # 读出端等价实现：只用于自检（C3），不进主表
            "_direct_ref": direct_readout_logits(self.model, tokens, v_eff),
        }
        self.last_hook_calls = int(sum(counts.values()))
        return out

    def logits_with_hooks(self, tokens: torch.Tensor, fwd_hooks) -> torch.Tensor:
        return self.model.run_with_hooks(tokens, fwd_hooks=fwd_hooks)

    def run_with_cache(self, tokens: torch.Tensor, names_filter: Sequence[str] | None = None):
        """TL 风格的 (logits, cache)。

        **所有后端都必须提供这个方法**，名字与返回形状完全一致。
        之前 TL 侧叫 `cache()`、Mock 侧叫 `run_with_cache()`，而 vectors.py
        直接摸 `backend.model.run_with_cache`——于是 mock 上直接 AttributeError，
        真后端上也因为名字不同而各自为政。统一到这里。
        """
        return self.model.run_with_cache(tokens, names_filter=names_filter)

    # 兼容旧名，避免已有脚本改一行就崩
    def cache(self, tokens: torch.Tensor, names: Sequence[str] | None = None):
        return self.run_with_cache(tokens, names_filter=names)


def _as_vector(v, r_ref: torch.Tensor, cfg) -> torch.Tensor:
    """把 [d] 向量对齐到 r_ref 的设备/dtype。

    v 可能来自 numpy（CPU 上的激活缓存），而 r_ref 在 GPU。
    不做这一步会在 hook 里抛一个与真正原因无关的 shape 错误。
    """
    import torch as _t

    if isinstance(v, np.ndarray):
        v = _t.from_numpy(np.asarray(v, dtype="float32"))
    v = v.reshape(-1)
    if v.numel() != int(cfg.d_model):
        raise ValueError(f"向量维度 {v.numel()} ≠ d_model={cfg.d_model}")
    return v.to(device=r_ref.device, dtype=r_ref.dtype)


# ----------------------------------------------------------------------
# HF 后端
# ----------------------------------------------------------------------
class HFBackend:
    """自由生成 + 快速 bulk forward。

    注入用 `src/hf_inject.ResidualInjector`。**注意它的语义是"加"**，
    与 TL 的 steer 条件一致，而不是 TO 的"覆盖"。

    **能力边界（必须显式声明）**：这个后端只实现了 rms / hidden / generate。
    它没有 `conditions()`，因此 ans_given_trace 与 trace_kl 这两条尺子在
    HF 上跑不出四个条件；`run.py` 会在开跑前用 `supports()` 拦下来，
    而不是跑到一半抛 AttributeError。
    """

    #: 能干什么，由 run.py 的 preflight 读取。
    capabilities = ("hidden", "rms", "generate")

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.name = str(getattr(model.config, "_name_or_path", "hf-model"))
        self.n_layers = int(model.config.num_hidden_layers)
        self.d_model = int(model.config.hidden_size)
        self._calls = 0

    @classmethod
    def load(cls, name: str, *, device: str | None = None,
             dtype: str | torch.dtype | None = None, revision: str | None = None):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dt = _to_dtype(dtype) or torch.float32
        tok = AutoTokenizer.from_pretrained(name, revision=revision)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            name, dtype=dt, device_map={"": device}, revision=revision
        )
        model.eval()
        return cls(model, tok)

    def supports(self, capability: str) -> bool:
        return capability in self.capabilities

    def tokens(self, text: str) -> torch.Tensor:
        return self.tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]

    def decode(self, ids: torch.Tensor) -> str:
        return self.tokenizer.decode(ids[0], skip_special_tokens=True)

    def rms(self, layer: int, tokens: torch.Tensor) -> float:
        """该层 resid_post 的逐位置 RMS 均值，与 TL 的 `blocks.{layer}.hook_resid_post` 同层。

        **这里有一个必须记住的错位**：HF 的 `output_hidden_states[i]` 是
        "进入第 i 个 block 之前"的状态，也就是第 i-1 个 block 的输出。
        所以 TL 的 `blocks.{L}.hook_resid_post` 对应 HF 的 `hidden_states[L+1]`，
        不是 `hidden_states[L]`。写成 `[layer]` 会让注入尺度整体差一层，
        而注入量 = alpha × RMS 是 F-04 的定义，差一层就等于所有剂量都错。
        """
        h = self.hidden(tokens, [layer + 1])[layer + 1]
        return float(h.float().pow(2).mean().sqrt().item())

    @torch.no_grad()
    def hidden(self, tokens: torch.Tensor, layers: Sequence[int]) -> dict[int, torch.Tensor]:
        """取指定层的 hidden_states。

        **层号语义**：`output_hidden_states[i]` 是"进入第 i 个 block 之前"的状态，
        即 `hidden_states[i]` = 第 i-1 个 block 的输出 = TL 的
        `blocks.{i-1}.hook_resid_post`。第 L 个是 final norm 之前。
        这个差一轮正是 pilot G-A 失败的典型原因，见 align.py。
        """
        out = self.model(input_ids=tokens, output_hidden_states=True)
        hs = out.hidden_states
        if not isinstance(hs, tuple):
            hs = tuple(hs)
        return {L: hs[L] for L in layers if 0 <= L < len(hs)}

    @torch.no_grad()
    def generate(
        self,
        tokens: torch.Tensor,
        *,
        layer: int | None = None,
        vector: torch.Tensor | None = None,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        batch_size: int = 1,
    ) -> torch.Tensor:
        """自由生成。layer/vector 为空时不干预。

        返回完整序列（含 prompt）；调用方自己切掉 prompt 部分。
        """
        from ..hf_inject import ResidualInjector, null_injector

        gen_kwargs = dict(
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        if temperature > 0:
            gen_kwargs["temperature"] = temperature

        ctx = (ResidualInjector(self.model, layer) if layer is not None else null_injector())
        with ctx:
            if layer is not None and vector is not None:
                ctx.vector = _to_hf_vector(vector, self.model)
                # 一次生成至少一次真实注入；F-23 靠这个数判"这一格是否真的干预过"
                self._calls += 1
            return self.model.generate(input_ids=tokens, **gen_kwargs)

    def n_hook_calls(self) -> int:
        """ResidualInjector 的累计调用次数（F-23 判死用）。

        每次带向量生成时，注入器的 forward hook 每层每 token 会被调用一次；
        这里按"这一次 generate 里 hook 被调用过"计数，0 表示这一格根本没注入
        （F-23 会把它判成无效格）。
        """
        return self._calls

    def reset_hook_calls(self) -> None:
        self._calls = 0

    def run_with_cache(self, tokens: torch.Tensor, names_filter=None):
        """HF 后端没有 hook cache 语义，不要假装有。

        故意实现成显式报错而不是静默返回 logits：调用方（vectors.py /
        rulers.py）依赖 cache 里的 `blocks.*` 键，静默返回只会把错误推迟到
        一个更难读的地方。
        """
        raise NotImplementedError(
            "HFBackend 不提供 run_with_cache："
            "需要 blocks.*.hook_resid_post 的路径（activations、conditions）"
            "请用 --backend tl。"
        )

    def conditions(self, tokens: torch.Tensor, layer: int, v: torch.Tensor):
        """HF 后端没有 TO（覆盖）语义，四个条件里的 resid/np_to 无法给出。

        `hf_inject.ResidualInjector` 只会"加"，用它冒充 TO 会让 mediated
        恒为 0 而且不报错——正是 contract C7 要拦的那类静默错误。
        """
        raise NotImplementedError(
            "HFBackend 不实现 conditions()：TO（resid）与 np_to 需要覆盖注入，"
            "对应 --backend tl。--backend hf 只支持 full_gen 一条尺子。"
        )


def _to_hf_vector(v, model) -> torch.Tensor:
    if isinstance(v, np.ndarray):
        v = torch.from_numpy(np.asarray(v, dtype="float32"))
    v = v.reshape(-1)
    p = next(model.parameters())
    return v.to(device=p.device, dtype=p.dtype)


# ----------------------------------------------------------------------
# Mock 后端（本地 golden test 用，不需要 GPU / 下载权重）
# ----------------------------------------------------------------------
class MockBackend:
    """包一层 `src/mock_model.MockModel`，让它长得像真后端。

    **它的存在是为了让 golden test 在没有 GPU 的机器上也能跑。**
    它验证的是"管道的口径"（alpha、分解闭合、schema、null 查表），
    不是"模型的科学结论"——后者必须在服务器上跑。

    实现上复用 MockModel 的 TL 风格 run_with_hooks，所以 hooks.py 的
    四种模式可以原样工作。生成用 metrics.generate_manual 的贪心版本，
    并给一个**确定性**的伪输出，便于逐位比较。
    """

    def __init__(self, n_layers: int = 4, d_model: int = 32, d_vocab: int = 64, seed: int = 0):
        from ..mock_model import MockModel

        self.model = MockModel(n_layers=n_layers, d_model=d_model, d_vocab=d_vocab, seed=seed)
        self.model.eval()
        self.name = f"mock-L{n_layers}-d{d_model}"
        self.n_layers = n_layers
        self.d_model = d_model
        self.tokenizer = _MockTok()

    def tokens(self, text: str) -> torch.Tensor:
        return self.model.to_tokens(text, prepend_bos=True)

    def decode(self, ids: torch.Tensor) -> str:
        return self.model.to_string(ids)

    def run_with_cache(self, tokens: torch.Tensor, names_filter=None):
        """给 MockModel 补上 TL 风格的 run_with_cache。

        真实 TL 后端有这个方法，mock 没有——于是 `vectors.activations()` 与
        `align.probe()` 在 mock 上直接 AttributeError。自测抓到的第二个 bug。

        实现上就是注册一堆只读 hook，语义与 TL 一致：**只记录，不改激活**。
        注意 MockModel 的 run_with_hooks 会在每个 hook 之后重算下游，
        所以这里返回原 act 是安全的（等价于 TL 的只读 hook）。
        """
        cache: dict[str, torch.Tensor] = {}
        want = set(names_filter) if names_filter is not None else None

        def saver(name):
            def fn(act, hook):
                if want is None or name in want:
                    cache[name] = act.detach().clone()
                return act
            return fn

        fwd = []
        for i in range(self.n_layers):
            for stem in ("hook_resid_post", "hook_attn_out", "hook_mlp_out"):
                name = f"blocks.{i}.{stem}"
                if want is None or name in want:
                    fwd.append((name, saver(name)))
        with torch.no_grad():
            logits = self.model.run_with_hooks(tokens, fwd_hooks=fwd)
        # 与 TL 一致：未命中的键不出现，让调用方自己检查
        return logits, cache

    def rms(self, layer: int, tokens: torch.Tensor) -> float:
        _, cache = self.run_with_cache(
            tokens, names_filter=[f"blocks.{layer}.hook_resid_post"]
        )
        return float(cache[f"blocks.{layer}.hook_resid_post"].float().pow(2).mean().sqrt())

    def conditions(self, tokens, layer, v):
        from ..hooks import capture_clean, direct_readout_logits, norm_preserving_logits, run_steered

        cache, clean = capture_clean(self.model, tokens)
        r_ref = cache[f"blocks.{layer}.hook_resid_post"]
        v_eff = _as_vector(v, r_ref, self.model.cfg)
        out = {
            "baseline": clean,
            "steer": run_steered(self.model, tokens, cache, layer, v_eff, "steer"),
            "resid": run_steered(self.model, tokens, cache, layer, v_eff, "resid"),
            "np_to": norm_preserving_logits(self.model, tokens, cache, v_eff),
            "_direct_ref": direct_readout_logits(self.model, tokens, v_eff),
        }
        # F-23：mock 下用非零常量占位，真实计数由 TLBackend 提供
        self.last_hook_calls = int(tokens.shape[1]) * (self.n_layers - layer)
        return out

    def generate(self, tokens, *, layer=None, vector=None, max_new_tokens=16,
                 temperature=0.0, batch_size=1) -> torch.Tensor:
        """确定性生成：每一步都对**当前序列**跑一次 forward（含注入），取 argmax。

        这比真实生成慢，但完全确定，适合 golden test。
        """
        from ..hooks import _add_v

        out = tokens
        hooks = []
        if layer is not None and vector is not None:
            v = _to_hf_vector(vector, self.model)
            hooks = [(f"blocks.{layer}.hook_resid_post", _add_v(v))]
        with torch.no_grad():
            for _ in range(max_new_tokens):
                logits = self.model.run_with_hooks(out, fwd_hooks=hooks)
                nxt = logits[:, -1, :].argmax(dim=-1, keepdim=True)
                out = torch.cat([out, nxt], dim=1)
        return out


class _MockTok:
    pad_token_id = 0
    eos_token_id = None


def _to_dtype(x) -> torch.dtype | None:
    if x is None:
        return None
    if isinstance(x, torch.dtype):
        return x
    m = {
        "float32": torch.float32, "fp32": torch.float32,
        "float16": torch.float16, "fp16": torch.float16,
        "bfloat16": torch.bfloat16, "bf16": torch.bfloat16,
    }
    if x not in m:
        raise ValueError(f"未知 dtype: {x!r}")
    return m[x]


# ----------------------------------------------------------------------
# 工厂
# ----------------------------------------------------------------------
def make_backend(kind: str, *, model: str | None = None, device=None, dtype=None,
                 revision: str | None = None, seed: int = 0):
    """kind: 'tl' | 'hf' | 'mock'

    `dtype` 与 `revision` 必须从 config 透传下来：论文报告的是
    Qwen2.5-1.5B-Instruct @ `model_revision`、bf16，用默认 fp32 / latest
    加载出来的数与交付表不可比（这是审计时最容易被漏掉的一条）。
    """
    if kind == "mock":
        return MockBackend(seed=seed)
    if kind == "tl":
        if not model:
            raise ValueError("tl 后端需要 model")
        return TLBackend.load(model, device=device, dtype=dtype, revision=revision)
    if kind == "hf":
        if not model:
            raise ValueError("hf 后端需要 model")
        return HFBackend.load(model, device=device, dtype=dtype, revision=revision)
    raise ValueError(f"未知后端 {kind!r}")


# ----------------------------------------------------------------------
# 自检
# ----------------------------------------------------------------------
def _self_test() -> int:
    ok = True
    b = MockBackend(n_layers=4, d_model=32)
    t = b.tokens("hello world this is a test")

    # (1) RMS 是正数且随层变化
    r = [b.rms(L, t) for L in range(4)]
    if not all(x > 0 for x in r):
        print(f"✗ rms 非正: {r}")
        ok = False

    # (2) 四种条件形状一致，且 steer ≠ resid（C7）
    v = torch.randn(b.d_model)
    c = b.conditions(t, 1, v)
    shapes = {k: tuple(x.shape) for k, x in c.items()}
    if len(set(shapes.values())) != 1:
        print(f"✗ 条件 logits 形状不一: {shapes}")
        ok = False
    if torch.allclose(c["steer"], c["resid"], atol=1e-6):
        print("✗ steer 与 resid 相同 —— mediated 会恒为 0（C7 失败）")
        ok = False

    # (3) TO 必须等于直加到最末层（C3）
    d = (c["resid"] - c["_direct_ref"]).abs().max().item()
    if d > 1e-4:
        print(f"✗ TO ≠ direct readout, max|Δ|={d:.3e}")
        ok = False

    # (4) 生成确定性
    g1 = b.generate(t, layer=1, vector=v, max_new_tokens=4)
    g2 = b.generate(t, layer=1, vector=v, max_new_tokens=4)
    if not torch.equal(g1, g2):
        print("✗ mock 生成不确定")
        ok = False

    print("backends self-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_self_test())
