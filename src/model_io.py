"""
模型加载与接口发现。

为什么要单独一个文件
------------------------------------------------------------------
TransformerLens 4.x 移除了 HookedTransformer（改用 TransformerBridge +
enable_compatibility_mode），而 3.x 只有 HookedTransformer。本地和服务器上
装的版本可能不同，hook 名、cfg 属性名、读出模块名都可能不一样。

如果直接写死 model.unembed(model.ln_final(h))，在服务器上要么报错、要么
**静默算错**（读出口错一个模块，logits 就完全不对，但形状照样对）。

所以这里做三件事：
  1. load_model()   —— 兼容两个版本的加载器
  2. discover()     —— 探测实际可用的 hook 名 / cfg 属性 / 读出口，**打印出来**
  3. make_readout() —— 返回读出口函数，并用**自检**验证它正确
     自检方法：把缓存里的 resid_post[L-1] 喂给读出口，结果必须等于
     模型完整 forward 的 logits。不等就说明读出口找错了。

用法（上传到服务器后第一步就跑这个）：
    python -m src.model_io --model pythia-160m
"""

from __future__ import annotations

from typing import Any, Callable, Iterable

import torch

# 残差流上我们需要的 hook 点（TransformerLens 命名）。
#
# **刻意不含 hook_resid_mid**：它在并行残差架构（GPT-NeoX / Pythia / Falcon）
# 里不存在——那类模型的两个子层读同一个输入，没有中间点。
# mlp_only / attn_only 用"冻结对方子层输出"实现，故不需要它。
REQUIRED_STEMS: tuple[str, ...] = (
    "hook_resid_post",  # r_i
    "hook_attn_out",    # a_i
    "hook_mlp_out",     # m_i
)


# ----------------------------------------------------------------------
# 加载
# ----------------------------------------------------------------------
def load_model(
    name: str,
    device: str | None = None,
    dtype: torch.dtype | None = None,
    revision: str | None = None,
):
    """加载一个 HookedTransformer 风格的模型，兼容 TransformerLens 3.x / 4.x。

    4.x 路径会启用 compatibility mode，以便继续使用
    `blocks.{i}.hook_resid_post` 这类经典 hook 名和 cfg.n_layers。

    `revision` 必须由 config 的 `model_revision` 传下来：论文报告的权重是
    一个固定 commit，不给 revision 就等于"加载 latest"，数字不可复现。
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype or torch.float32

    # revision 只在给了的时候才传：旧版 TL 的签名里没有这个关键字。
    kw = {"device": device, "dtype": dtype}
    if revision:
        kw["revision"] = revision

    try:  # TransformerLens 3.x
        from transformer_lens import HookedTransformer

        model = HookedTransformer.from_pretrained(name, **kw)
        model.tl_version = "3.x"
    except ImportError:  # TransformerLens 4.x
        from transformer_lens import TransformerBridge

        model = TransformerBridge.boot_transformers(name, **kw)
        if hasattr(model, "enable_compatibility_mode"):
            model.enable_compatibility_mode()
        model.tl_version = "4.x"

    model.eval()
    return model


# ----------------------------------------------------------------------
# cfg 访问
# ----------------------------------------------------------------------
def cfg_int(model, *names: str) -> int:
    """按顺序尝试从 model.cfg 里取一个整数。"""
    for n in names:
        v = getattr(model.cfg, n, None)
        if isinstance(v, int):
            return v
    raise AttributeError(
        f"model.cfg 里找不到 {names}；实际可用的属性：{_cfg_keys(model)}"
    )


def _cfg_keys(model) -> list[str]:
    cfg = getattr(model, "cfg", None)
    if cfg is None:
        return ["<no cfg>"]
    return sorted(k for k in dir(cfg) if not k.startswith("_"))


def n_layers(model) -> int:
    return cfg_int(model, "n_layers", "num_layers", "n_layer")


def d_model(model) -> int:
    return cfg_int(model, "d_model", "hidden_size", "n_embd")


# ----------------------------------------------------------------------
# 读出口
# ----------------------------------------------------------------------
def make_readout(model, verify: bool = True, tokens: torch.Tensor | None = None) -> Callable:
    """返回最终的 "残差 → logits" 读出函数。

    依次尝试：
      A. model.unembed ∘ model.ln_final        （TL 3.x / 4.x compat）
      B. model.ln_final → W_U 右乘              （4.x 少了 unembed 时）
      C. W_U 右乘（无 final norm）               （最后手段，通常不对）

    若 verify=True 且给了 tokens，会做自检：把 resid_post[L-1] 喂进读出口，
    结果必须与模型完整 forward 的 logits 一致。**这一步不能省**——
    读出口错一个模块，logits 完全不对但形状照样对，后续所有数字都会静默错。
    """
    candidates: list[tuple[str, Callable]] = []

    unembed = getattr(model, "unembed", None)
    ln_final = getattr(model, "ln_final", None)
    if callable(unembed) and callable(ln_final):
        candidates.append(("unembed∘ln_final", lambda h: unembed(ln_final(h))))

    W_U = getattr(model, "W_U", None)
    if W_U is not None:
        if callable(ln_final):
            candidates.append(("W_U∘ln_final", _make_W_U_path(ln_final, W_U)))
        candidates.append(("W_U (no final norm)", _make_W_U_path(None, W_U)))

    if not candidates:
        raise AttributeError(
            "找不到读出口。请检查 model 上是否存在 unembed / ln_final / W_U；"
            "实际属性：" + str(sorted(k for k in dir(model) if not k.startswith("_"))[:60])
        )

    if not (verify and tokens is not None):
        return candidates[0][1]

    # ---- 自检：用干净 forward 的 logits 作为标准答案 ----
    from .hooks import capture_clean

    cache, logits_ref = capture_clean(model, tokens)
    L = n_layers(model)
    r_last = cache[f"blocks.{L - 1}.hook_resid_post"]

    for label, fn in candidates:
        with torch.no_grad():
            z = fn(r_last)
        if z.shape != logits_ref.shape:
            print(f"  [readout] {label}: 形状不符 {tuple(z.shape)} vs "
                  f"{tuple(logits_ref.shape)}，跳过")
            continue
        err = (z.float() - logits_ref.float()).abs().max().item()
        ok = err < 1e-3
        print(f"  [readout] {label}: max|Δlogits| = {err:.3e} "
              f"{'✓ 采用' if ok else '✗ 不符'}")
        if ok:
            return fn

    raise RuntimeError(
        "所有候选读出口都无法复现模型的 logits。请在服务器上跑 "
        "`python -m src.model_io --model <name>` 看结构，再手动指定读出口。"
    )


def _make_W_U_path(ln_final: Callable | None, W_U: torch.Tensor) -> Callable:
    """构造 h → logits 的路径，自动处理 W_U 的两种朝向。"""

    def fn(h: torch.Tensor) -> torch.Tensor:
        x = ln_final(h) if ln_final is not None else h
        w = W_U.to(x.dtype)
        if w.shape[-1] == x.shape[-1]:
            return x @ w          # [d_model, d_vocab]
        if w.shape[0] == x.shape[-1]:
            return x @ w.T        # [d_vocab, d_model]
        raise ValueError(f"W_U 形状 {tuple(w.shape)} 与 d_model={x.shape[-1]} 不匹配")

    return fn


# ----------------------------------------------------------------------
# 探测
# ----------------------------------------------------------------------
def unembed_matrix(model, d_model: int | None = None) -> torch.Tensor:
    """取出 unembedding 权重，**统一归一化为 [d_vocab, d_model]**。

    **不要直接写 model.unembed.weight。** TransformerLens 的 `Unembed` 是
    自定义模块，权重叫 `W_U`（Qwen2.5 上写 .weight 会抛
    AttributeError: 'Unembed' object has no attribute 'weight'）。

    朝向也要处理：真实 TL 里 `model.W_U` 是 **[d_model, d_vocab]**，
    而有些实现给 **[d_vocab, d_model]**。这里统一转成 [d_vocab, d_model]，
    消费方就可以无脑写 `v @ W`（v 是 [d_model]）。
    """
    cand: list[tuple[str, torch.Tensor]] = []
    un = getattr(model, "unembed", None)
    if un is not None:
        for attr in ("W_U", "weight", "U", "W"):
            x = getattr(un, attr, None)
            if isinstance(x, torch.Tensor) and x.dim() == 2:
                cand.append((f"unembed.{attr}", x))
    for attr in ("W_U", "U"):
        x = getattr(model, attr, None)
        if isinstance(x, torch.Tensor) and x.dim() == 2:
            cand.append((f"model.{attr}", x))

    if not cand:
        raise AttributeError(
            "找不到 unembedding 权重矩阵。已尝试 unembed.{W_U,weight,U,W} 与 model.{W_U,U}；"
            f"unembed 上的可用属性："
            + str(sorted(k for k in dir(un) if not k.startswith("_"))[:40] if un is not None else "无")
        )

    label, w = cand[0]
    if d_model is None:
        d_model = getattr(model.cfg, "d_model", None) or getattr(model.cfg, "hidden_size", None)
    if d_model is not None and w.shape[0] == d_model and w.shape[1] != d_model:
        w = w.T  # [d_model, d_vocab] → [d_vocab, d_model]
    return w


def discover(model, tokens: torch.Tensor | None = None) -> dict[str, Any]:
    """打印模型的实际结构，用于在服务器上定位 hook 名与读出口。"""
    L = n_layers(model)
    d = d_model(model)
    info: dict[str, Any] = {
        "tl_version": getattr(model, "tl_version", "?"),
        "n_layers": L,
        "d_model": d,
        "cfg_keys": _cfg_keys(model),
    }

    # hook 点：优先用 hook_dict / hook_points，退化到手动构造名字
    names: Iterable[str] = []
    try:
        names = list(model.hook_dict.keys())
    except Exception:
        try:
            names = [hp.name for hp in model.hook_points]
        except Exception:
            names = [f"blocks.{i}.{s}" for i in range(L) for s in REQUIRED_STEMS]

    info["n_hooks"] = len(list(names)) if not isinstance(names, list) else len(names)
    sample = [n for n in names if n.startswith("blocks.0.")]
    info["block0_hooks"] = sorted(sample)

    print("=" * 68)
    print("模型结构探测")
    print("=" * 68)
    print(f"  TransformerLens: {info['tl_version']}")
    print(f"  n_layers={L}, d_model={d}")
    print(f"  blocks.0 上的 hook 点：")
    for n in info["block0_hooks"]:
        print(f"      {n}")

    missing = []
    for s in REQUIRED_STEMS:
        if f"blocks.0.{s}" not in info["block0_hooks"]:
            missing.append(s)
    info["missing_stems"] = missing
    if missing:
        print(f"\n  ⚠ 缺失必需的 hook 点：{missing}")
        print("    需要用等价名字替换（见 hooks.CACHE_STEMS），否则实验无法进行。")
    else:
        print("\n  ✓ 三个必需 hook 点齐全")

    # --- 残差结构识别 ---
    # 有 hook_resid_mid → 串行残差（GPT-2 / Llama / Qwen）：
    #     resid_mid = r_{i-1} + a_i;  m_i = mlp(ln2(resid_mid));  r_i = resid_mid + m_i
    # 无 → 并行残差（GPT-NeoX / Pythia / Falcon）：
    #     x = ln1(r_{i-1});  a_i = attn(x);  m_i = mlp(x);  r_i = r_{i-1} + a_i + m_i
    #
    # **注意 block0_hooks 里存的是完整名**（"blocks.0.hook_resid_mid"），
    # 早期版本拿短名去查，永远返回 False，把 Qwen2.5 这类串行残差模型
    # 误判成并行。这里改成按完整名查。
    # 这不影响计算（mlp_only/attn_only 已改成架构无关），但会误导结果解读。
    has_mid = f"blocks.0.hook_resid_mid" in info["block0_hooks"]
    info["residual_arch"] = "serial" if has_mid else "parallel"
    info["residual_arch_name"] = (
        "串行残差 (GPT-2 / Llama / Qwen 式)" if has_mid
        else "并行残差 (GPT-NeoX / Pythia / Falcon 式)"
    )
    print(f"\n  残差结构：{info['residual_arch_name']}")
    if has_mid:
        print("    （有 hook_resid_mid；本项目仍用架构无关的 mlp_only/attn_only）")
    else:
        print("    （无 hook_resid_mid，属正常；mlp_only/attn_only 已用通用实现）")

    if tokens is not None:
        print("\n  读出口自检：")
        try:
            make_readout(model, verify=True, tokens=tokens)
            info["readout_ok"] = True
        except Exception as e:
            info["readout_ok"] = False
            print(f"    ✗ {type(e).__name__}: {e}")

    print("=" * 68)
    return info


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="pythia-160m")
    ap.add_argument("--device", default=None)
    ap.add_argument("--prompt", default="The capital of France is")
    args = ap.parse_args()

    model = load_model(args.model, args.device)
    tokens = model.to_tokens(args.prompt)
    discover(model, tokens)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
