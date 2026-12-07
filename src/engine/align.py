"""G-A：TL 与 HF 的层对齐探测。

pilot 的失败长什么样
------------------------------------------------------------------
    max|Δ| = 7.056e+00（容差 5e-02）
      L0: 0.117   L7: 5.507   L15: 6.970   L27: 7.056

注意 L0 只差 0.117 而 L27 差 7.06 —— 这个模式本身就在提示原因：
**偏移量随层数增长**，说明两边不是"差一个固定层号"，而是其中一边多了一层
或一边的层号口径整体错开。一个固定 -1 的偏移会让每一层都差一整层，
而不是逐层递增。

所以本文件不只是判 ok/fail，还要把**偏移量找出来**：

    对每个候选偏移 k ∈ {-2,-1,0,+1,+2}，比较 TL 的 blocks.(L-k) 与 HF 的
    hidden_states[L]，报每一层的误差。误差在某个 k 上整体接近 0 的那个，
    就是真实偏移。

HF 的 hidden_states 口径（这是最容易错的地方）
------------------------------------------------------------------
transformers 的 `output_hidden_states=True` 返回 L+1 个张量：

    hidden_states[0]       embedding 之后，进入 block 0 之前
    hidden_states[i]       **block i-1 的输出**        i = 1..L-1
    hidden_states[L]       **block L-1 的输出**，再经 final norm 之前

而 TL 的 `blocks.{i}.hook_resid_post` 是 block i 的输出。于是：

    TL  blocks.{i}.hook_resid_post  ≡  HF  hidden_states[i+1]

所以正确比较是 `hidden_states[L+1]`，不是 `hidden_states[L]`。
如果 pilot 里写的是后者，就正好是一个固定 -1 的层错位——但实测误差
逐层增长，不是固定错位。这提示还有第二个原因（见下）。

第二个嫌疑：Qwen2 的 RMSNorm 与 TL 的归一化点
------------------------------------------------------------------
如果两边在 `resid_post` 之外还差着一次 norm（例如一边取的是 norm 之后的
输入、一边取的是 block 输出），误差会随深度累积，因为 norm 的尺度修正
每次都在不同的激活上应用。这种情况下 max|Δ| 会随层单调增长——与实测吻合。

对策：本文件同时比较**归一化后的方向**（cos），而不只是绝对误差。
如果 cos 逐层接近 1 而绝对误差大，说明只是 scale 问题（多半是 norm 口径），
对齐本身是对的，改容差即可；如果 cos 也随层变差，那才是层号错。

这是一个重要的诊断区分：
    cos 好、max|Δ| 大   → 尺度口径问题，可用（但要在论文里说明）
    cos 差              → 层号错位，不可用

用法
------------------------------------------------------------------
    python -m src.engine.align --model Qwen/Qwen2.5-1.5B-Instruct
    python -m src.engine.align --model ... --probe-offsets   # 打印偏移表
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

# 默认探测的层。稀疏取，覆盖早中晚三段。
DEFAULT_PROBE_LAYERS = (0, 1, 2, 7, 13, 15, 21, 27)


@dataclass
class LayerResult:
    layer: int
    max_abs_diff: float      # 绝对误差（受 scale 影响）
    cos: float               # 方向一致性（不受 scale 影响）
    rel_scale: float         # ‖hf‖ / ‖tl‖
    shape_ok: bool


@dataclass
class AlignReport:
    model: str
    per_layer: dict[int, LayerResult] = field(default_factory=dict)
    tolerance_abs: float = 5e-2
    tolerance_cos: float = 0.999
    offset: int | None = None            # TL 需要平移的量（None = 没探测）
    offset_table: dict[int, float] = field(default_factory=dict)  # {shift: max_err}
    verdict: str = "UNKNOWN"
    hint: str = ""

    @property
    def max_abs(self) -> float:
        return max((r.max_abs_diff for r in self.per_layer.values()), default=float("inf"))

    @property
    def min_cos(self) -> float:
        return min((r.cos for r in self.per_layer.values()), default=0.0)

    @property
    def ok(self) -> bool:
        """硬门：方向一致 + 绝对误差在容差内。"""
        return self.verdict == "OK"

    def to_dict(self) -> dict:
        return {
            "model": self.model,
            "verdict": self.verdict,
            "ok": self.ok,
            "hint": self.hint,
            "max_diff": self.max_abs,
            "min_cos": self.min_cos,
            "tolerance": self.tolerance_abs,
            "tolerance_cos": self.tolerance_cos,
            "offset": self.offset,
            "offset_table": {str(k): float(v) for k, v in self.offset_table.items()},
            "per_layer": {
                str(k): {
                    "max_abs_diff": r.max_abs_diff,
                    "cos": r.cos,
                    "rel_scale": r.rel_scale,
                    "shape_ok": r.shape_ok,
                }
                for k, r in self.per_layer.items()
            },
        }


# ----------------------------------------------------------------------
# 核心
# ----------------------------------------------------------------------
def _model_device(model) -> torch.device:
    """取模型实际所在的设备。

    **不要假设 TL 和 HF 在同一个设备上。** 典型情形：TL 由 load_model 默认
    放到 cuda，而 HF 用 AutoModelForCausalLM.from_pretrained 加载后仍在 cpu。
    此时两边缓存张量相减会抛
        RuntimeError: Expected all tensors to be on the same device
    这正是服务器上跑 --probe-offsets 时崩溃的原因。

    兜底顺序：参数 → cfg.device → cpu。
    """
    try:
        return next(model.parameters()).device
    except (StopIteration, AttributeError, TypeError):
        pass
    cfg = getattr(model, "cfg", None)
    dev = getattr(cfg, "device", None) if cfg is not None else None
    return torch.device(dev) if dev is not None else torch.device("cpu")


@torch.no_grad()
def probe(
    tl_model,
    hf_model,
    tokenizer,
    texts: Sequence[str],
    *,
    layers: Sequence[int] = DEFAULT_PROBE_LAYERS,
    tolerance_abs: float | None = None,
    tolerance_cos: float = 0.999,
) -> AlignReport:
    """在**同一批 token id** 上比较 TL 与 HF 的残差流。

    token id 必须由**同一个 tokenizer** 产生。如果 TL 和 HF 各自 tokenize，
    两边的 BOS 处理可能不同（TL 默认 prepend_bos=True，HF 不是），
    位置就整体错开一位，看起来像层对齐问题。这里统一从 HF tokenizer 取 id。

    设备：两边各取自己的，id 分别 .to() 各自设备；比较前统一 **.cpu()**。
    绝不能假设两边同设备（见 `_model_device`）。

    容差：`tolerance_abs=None` 时按 HF 模型的 dtype 自动取
    （见 `tolerance_for_dtype`）。fp32 下是 5e-2，bf16 下放宽到 1.0——
    因为 massive activation 的绝对误差随尾数精度剧烈变化，
    而**层号正确性不随 dtype 变化**。
    """
    if tolerance_abs is None:
        hf_dtype = getattr(hf_model, "dtype", None)
        tolerance_abs = tolerance_for_dtype(hf_dtype)

    name = str(getattr(getattr(hf_model, "config", None), "_name_or_path", "model"))
    rep = AlignReport(model=name, tolerance_abs=tolerance_abs, tolerance_cos=tolerance_cos)

    # ★ 先把探测层裁剪到两边都真实存在的范围。
    # 否则一个 4 层模型配默认的 (0,1,2,7,13,15,21,27) 会得到一串 inf，
    # 最后被判成 SHAPE_MISMATCH——一个与"层号错位"完全无关、很容易误导的结论。
    n_tl = int(getattr(getattr(tl_model, "cfg", None), "n_layers", 10**9))
    n_hf = len(_hf_blocks(hf_model))
    n_common = min(n_tl, n_hf)
    layers = [L for L in layers if L < n_common]
    if not layers:
        rep.verdict = "NO_DATA"
        rep.hint = (f"探测层全部超出模型范围：TL n_layers={n_tl}, HF n_blocks={n_hf}")
        return rep
    # 不在这里 print：这是库函数，调用方（CLI / golden / 测试）自己决定要不要说话。

    cap: dict[int, torch.Tensor] = {}
    handles = []

    n_hf_blocks = n_hf

    def make_hook(block_idx, target, n_blocks):
        """捕获 HF 第 block_idx 个 block 的输出。

        ★ 这里曾有一个静默 bug：判越界写的是 `bi < len(target)`，而 target
        就是**正在被填充**的 cap。第一个 hook 触发时 len(cap)==0，条件恒假，
        于是 cap 永远是空字典，G-A 无条件报 SHAPE_MISMATCH。
        越界必须以 block 总数为界，不能以"已存了几个"为界。
        """

        def fn(module, args, output):
            hs = output[0] if isinstance(output, tuple) else output
            if 0 <= block_idx < n_blocks:
                target[block_idx] = hs.detach().float().cpu()
            return output
        return fn

    hf_dev = _model_device(hf_model)
    tl_dev = _model_device(tl_model)

    # 抓所有层，避免多次 forward。block i 的输出存到 cap[i]。
    hf_blocks = _hf_blocks(hf_model)
    for i in range(len(hf_blocks)):
        handles.append(hf_blocks[i].register_forward_hook(
            make_hook(i, cap, n_hf_blocks)))

    try:
        for text in texts:
            ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]

            _, tl_cache = tl_model.run_with_cache(
                ids.to(tl_dev),
                names_filter=[f"blocks.{L}.hook_resid_post" for L in layers],
            )
            hf_model(input_ids=ids.to(hf_dev))

            for L in layers:
                key = f"blocks.{L}.hook_resid_post"
                if key not in tl_cache:
                    rep.per_layer[L] = LayerResult(L, float("inf"), 0.0, float("nan"), False)
                    continue
                a = tl_cache[key].detach().float().cpu()
                # ★ 正确口径：TL blocks.L ≡ HF hidden_states[L+1] ≡ HF block L 的输出
                if L not in cap:
                    rep.per_layer[L] = LayerResult(L, float("inf"), 0.0, float("nan"), False)
                    continue
                b = cap[L]  # 已在 hook 里 .cpu()

                if a.shape != b.shape:
                    rep.per_layer[L] = LayerResult(L, float("inf"), 0.0, float("nan"), False)
                    continue

                diff = (a - b).abs().max().item()
                af, bf = a.reshape(-1), b.reshape(-1)
                cos = float(torch.nn.functional.cosine_similarity(af, bf, dim=0))
                scale = (bf.norm() / af.norm().clamp_min(1e-12)).item()
                prev = rep.per_layer.get(L)
                if prev is None or diff > prev.max_abs_diff:
                    rep.per_layer[L] = LayerResult(L, diff, cos, scale, True)
    finally:
        for h in handles:
            h.remove()

    rep.verdict, rep.hint = _verdict(rep)
    return rep


def tolerance_for_dtype(dtype: torch.dtype | None) -> float:
    """按 dtype 给对齐容差（contract F-03b）。

    为什么容差必须绑定 dtype，而不是一个固定的 5e-2：
    Qwen2.5 有 massive activation（个别维度值可达数百），尾数精度直接决定
    这些维度的绝对误差。实测（Qwen2.5-1.5B-Instruct，同一对权重）：

        fp32  → max|Δ| = 2.93e-03，cos = 1.000000   （3 个 ULP 量级）
        fp16  → max|Δ| = 7.06e+00，逐层单调累积     （pilot 的假警报）

    两者差 2400 倍，而**层号完全一样**。所以：

        · 用 fp32 判定"结构是否正确"（最干净）
        · 用 bf16/fp16 跑实验时，容差按 dtype 放宽，但**不要**因此怀疑层号

    bf16 尾数 8 位，比 fp16 的 11 位更差，所以给它最宽的容差。
    """
    if dtype is None:
        return 5e-2
    if dtype == torch.float32:
        return 5e-2
    if dtype == torch.float16:
        return 5e-1      # pilot 实测 7.06 ≫ 这个值，所以 fp16 下必须用 fp32 复核
    if dtype == torch.bfloat16:
        return 1.0
    return 5e-2


def _verdict(rep: AlignReport) -> tuple[str, str]:
    if not rep.per_layer:
        return "NO_DATA", "没有可比较的层"
    if any(not r.shape_ok for r in rep.per_layer.values()):
        return "SHAPE_MISMATCH", (
            "层形状不一致：多半是两边层数不同（MLP 层/嵌入层是否计入层数），"
            "或模型带 MTP/多 token prediction 头"
        )

    max_abs = rep.max_abs
    min_cos = rep.min_cos

    if max_abs <= rep.tolerance_abs:
        return "OK", ""

    if min_cos >= rep.tolerance_cos:
        return "SCALE_ONLY", (
            f"方向完全一致（min cos={min_cos:.6f}），但绝对误差 {max_abs:.3e} 超容差。"
            f"这是**尺度口径**问题，不是层号错——多半是 bf16 累积误差或 norm 口径。"
            f"处理：确认两边 dtype 一致；若一致，把 tolerance 改成与 dtype 绑定的值。"
            f"此时分解仍然可用（direct/mediated 用的是同一个读出端）。"
        )

    # 方向也不一致 → 找偏移
    diffs = [rep.per_layer[L].max_abs_diff for L in sorted(rep.per_layer)]
    growing = all(diffs[i] <= diffs[i + 1] * 1.5 for i in range(len(diffs) - 1))
    if growing and diffs[-1] > diffs[0]:
        return "LAYER_SHIFT", (
            "误差随层单调增长（L0 小、深层大）。这不是固定 -1 错位，"
            "而是**逐层累积**的对齐错误。最可能的原因按概率：\n"
            "      1. HF 用的是 hidden_states[L]（= block L-1 输出）而不是 hidden_states[L+1]"
            "——但那会是一个固定错位，除非同时在深层的 norm 点也不同；\n"
            "      2. TL 的 hook_resid_post 含 block 内最后一次 norm，而 HF 的 block 输出不含；\n"
            "      3. 两边 tokenize 不同（BOS / padding），位置逐层漂移。\n"
            "      跑 --probe-offsets 看哪个 shift 能让误差塌下去。"
        )
    return "MISALIGNED", (
        "层号或 BOS 口径不一致。先确认两边用的是**同一批 token id**"
        "（TL 默认 prepend_bos=True，HF 不是），再跑 --probe-offsets。"
    )


@torch.no_grad()
def probe_offsets(
    tl_model,
    hf_model,
    tokenizer,
    text: str,
    *,
    shifts: Sequence[int] = (-2, -1, 0, 1, 2),
    layers: Sequence[int] = (0, 1, 7, 15),
) -> dict[int, float]:
    """对每个候选 shift，比较 TL blocks.(L) 与 HF block (L+shift)。

    返回 {shift: max_abs_diff}。最小的那个就是真实偏移。
    这个函数的存在意义：pilot 只报了一个"失败"，没有报"差几层"，
    于是要重新猜一遍。
    """
    dev = _model_device(hf_model)
    tl_dev = _model_device(tl_model)
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"]

    _, tl_cache = tl_model.run_with_cache(
        ids.to(tl_dev),
        names_filter=[f"blocks.{L}.hook_resid_post"
                      for L in layers if L < tl_model.cfg.n_layers],
    )

    cap: dict[int, torch.Tensor] = {}
    handles = []
    blocks = _hf_blocks(hf_model)

    def make(i):
        def fn(module, args, output):
            hs = output[0] if isinstance(output, tuple) else output
            # 在 hook 里就搬到 CPU：HF 与 TL 可能不同设备，比较时必须同设备
            cap[i] = hs.detach().float().cpu()
            return output
        return fn

    for i in range(len(blocks)):
        handles.append(blocks[i].register_forward_hook(make(i)))
    try:
        hf_model(input_ids=ids.to(dev))
    finally:
        for h in handles:
            h.remove()

    out: dict[int, float] = {}
    for s in shifts:
        worst = 0.0
        any_ok = False
        for L in layers:
            key = f"blocks.{L}.hook_resid_post"
            j = L + s
            if key not in tl_cache or j not in cap:
                continue
            a = tl_cache[key].detach().float().cpu()
            b = cap[j]
            if a.shape != b.shape:
                worst = float("inf")
                continue
            any_ok = True
            worst = max(worst, (a - b).abs().max().item())
        out[s] = worst if any_ok else float("inf")
    return out


def _hf_blocks(hf_model):
    """取 HF 的 transformer block 列表。兼容 Qwen/Llama/GPT2 的常见结构。"""
    for attr in ("model", "transformer", "gpt_neox"):
        m = getattr(hf_model, attr, None)
        if m is None:
            continue
        for layers_attr in ("layers", "h", "blocks"):
            layers = getattr(m, layers_attr, None)
            if layers is not None:
                return layers
    if hasattr(hf_model, "layers"):
        return hf_model.layers
    raise AttributeError("找不到 HF 的 block 列表")


# ----------------------------------------------------------------------
# 打印
# ----------------------------------------------------------------------
def render(rep: AlignReport) -> str:
    icon = "✓" if rep.ok else "✗"
    lines = [
        "=" * 70,
        f"G-A 层对齐  |  {rep.model}",
        "=" * 70,
        f"  容差: max|Δ| ≤ {rep.tolerance_abs:.1e}, cos ≥ {rep.tolerance_cos}",
        "",
        f"  {'层':>4} {'max|Δ|':>12} {'cos':>10} {'‖hf‖/‖tl‖':>12}",
    ]
    for L in sorted(rep.per_layer):
        r = rep.per_layer[L]
        lines.append(
            f"  L{L:>3} {r.max_abs_diff:>12.4e} {r.cos:>10.6f} {r.rel_scale:>12.4f}"
        )
    lines += ["", f"  {icon} 判定: {rep.verdict}   max|Δ|={rep.max_abs:.4e}  min_cos={rep.min_cos:.6f}"]
    if rep.hint:
        lines.append("")
        for ln in rep.hint.splitlines():
            lines.append("    " + ln)
    if rep.offset_table:
        best = min(rep.offset_table, key=rep.offset_table.get)
        lines += ["", "  偏移探测 (TL blocks.L vs HF block L+shift)："]
        for s, e in sorted(rep.offset_table.items()):
            mark = " ← 最小" if s == best else ""
            lines.append(f"      shift={s:+d}  max|Δ|={e:.4e}{mark}")
    lines.append("=" * 70)
    return "\n".join(lines)


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import json
    from pathlib import Path

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--tolerance", type=float, default=5e-2)
    ap.add_argument("--probe-offsets", action="store_true")
    ap.add_argument("--prompt", action="append", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    from ..model_io import load_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dt = None
    if args.dtype:
        from .backends import _to_dtype
        dt = _to_dtype(args.dtype)

    # ★ 两边必须显式用**同一个** device。
    # 之前 HF 只在用户传了 --device 时才 .to()，而 TL 的 load_model 默认落到 cuda，
    # 于是"TL 在 cuda、HF 在 cpu"，probe_offsets 里张量相减直接抛
    #   RuntimeError: Expected all tensors to be on the same device
    # （服务器上第一次跑就是这么崩的）。这里把默认设备定死成一致的一套。
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}  dtype: {dt or torch.float32}")

    print(f"加载 HF: {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model)
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=dt or torch.float32)
    hf = hf.to(device)
    hf.eval()

    print(f"加载 TL: {args.model}")
    tl = load_model(args.model, device=device, dtype=dt or torch.float32)

    prompts = args.prompt or [
        "The capital of France is",
        "Q: What is 141 + 365?\nA:",
        "请用一句话评价这件事。",
    ]
    rep = probe(tl, hf, tok, prompts, tolerance_abs=args.tolerance)

    if args.probe_offsets:
        rep.offset_table = probe_offsets(tl, hf, tok, prompts[0])

    print(render(rep))
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(rep.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"  → {args.json_out}")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
