"""
往 HF 模型（transformers）的残差流里注入向量。

为什么需要这个，而不是直接用 TransformerLens
------------------------------------------------------------------
本项目有两套用途，需求不同：

  1. **生成**（rollout 采样、自由生成评测）
     → 需要 HF 的 KV cache 与成熟的 padding 支持。TransformerLens 的
       generate 在这些方面支持有限，而生成是这个 pilot 最贵的部分
       （数千条 × 数百 token），用批处理是必须的。

  2. **激活抽取 + 因果路径分解**
     → 需要 TL 的 hook 语义（C1–C7 已验证）。这部分保持 TL 不变。

所以模型加载两份：TL 一份、HF 一份。1.5B fp16 各约 3GB，24GB 卡上没问题。

★ 层对齐是本文件唯一的风险点
------------------------------------------------------------------
HF 里 hook `model.model.layers[L]` 的 forward 输出，等价于 TL 的
`hook_resid_post[L]`（block L 的输出）。如果偏一位，注入的层就错了，
而且**不会报错**——只会让所有结果难以解释。

所以 pilot 里有一道 G0 门（见 replay.cross_check_layers）：同一段文本
分别过 TL 与 HF，比较 `hook_resid_post[L]` 与 HF 第 L 层输出，要求
逐位接近（fp16 容差）。不过就别往下跑。
"""
from __future__ import annotations

import torch


def decoder_layers(hf_model) -> torch.nn.ModuleList:
    """定位 decoder block 列表。覆盖主流架构，不硬编码路径。"""
    for path in (
        ("model", "layers"),          # Llama / Qwen / Mistral 系
        ("transformer", "h"),         # GPT-2 系
        ("model", "decoder", "layers"),
        ("gpt_neox", "layers"),
    ):
        obj = hf_model
        try:
            for attr in path:
                obj = getattr(obj, attr)
        except AttributeError:
            continue
        if isinstance(obj, (list, torch.nn.ModuleList)):
            return obj
    raise RuntimeError(
        "找不到 decoder block 列表；请在 hf_inject.decoder_layers 里补上该架构的路径。"
    )


class ResidualInjector:
    """在解码器第 `layer_idx` 层的输出上加一个向量。

    用法：
        with ResidualInjector(hf_model, L, vector) as inj:
            inj.vector = v_eff           # 可以在 with 块内随时改
            out = hf_model.generate(...)

    注入语义与 TL 一致（**加**，不替换），所以下游会正常响应——
    这正是 full steering，与 TO 的"覆盖"相反。这一点是整个项目的地基，
    搞反了会让 direct/mediated 分解失去意义。
    """

    def __init__(self, hf_model, layer_idx: int, positions: str = "all"):
        if positions not in ("all", "last"):
            raise ValueError(f"positions 必须是 'all' 或 'last'，收到 {positions!r}")
        self.layer_idx = layer_idx
        self.positions = positions
        self.layer = decoder_layers(hf_model)[layer_idx]
        self.vector: torch.Tensor | None = None
        self.n_calls = 0
        self._handle = None

    def _hook(self, module, args, output):
        if self.vector is None:
            return output
        self.n_calls += 1
        is_tuple = isinstance(output, tuple)
        hs = output[0] if is_tuple else output
        v = self.vector.to(device=hs.device, dtype=hs.dtype)
        if self.positions == "last":
            hs = hs.clone()
            hs[:, -1, :] = hs[:, -1, :] + v
        else:
            hs = hs + v
        return (hs,) + output[1:] if is_tuple else hs

    def __enter__(self) -> "ResidualInjector":
        self._handle = self.layer.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        return False


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def null_injector():
    """无注入占位，让调用方不必写 if/else 两套分支。"""
    return _NullCtx()
