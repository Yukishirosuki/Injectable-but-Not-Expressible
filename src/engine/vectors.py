"""从对比对的激活构造 CAA 向量。

与 pilot 的 groupvec.py 的关系
------------------------------------------------------------------
groupvec.py 是为 GSM8K 的**混合组**（同一题多条 rollout）设计的：
配对差、优势加权、白化、检索。正式实验里四个数据集的行为结构差异很大，
不能再假设"同一题有多条 rollout"。

所以这里提供一个更小的共用核心：

    activations(backend, items, layers, pool) -> [n_items, n_layers, d]
    caa_vector(acts, labels, layer)          -> [d]
    stability(acts, labels, layer)           -> split-half cos 等

groupvec.py 保留给 GSM8K 那条线；新代码用这里。**不要两边都改**——
两个实现会给同一批数据不同的向量，而差异正好落在论文的横轴上。

字段名对齐
------------------------------------------------------------------
输出的 npz 必须能被 groupvec 与 paths 同时消费，所以键名沿用 pilot：

    vectors.npz:  vectors [n_layers, d]  rms [n_layers]  layers  meta

用法
------------------------------------------------------------------
    python -m src.engine.vectors --self-test
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

NAN = float("nan")


# ----------------------------------------------------------------------
# 激活抽取
# ----------------------------------------------------------------------
@dataclass
class PairItem:
    """一条对比样本。

    positive / negative 是**两段文本**，各自独立 forward。
    不要拼成一个 batch 后再比较——它们的 token 数通常不同。

    为什么不用 pilot 的"同一题多条 rollout"：
    情感/词汇/性格类行为的正确与错误不是"模型答对答错"，而是"两种表达"。
    强行套混合组的框架会得到一组语义不明的向量。
    """

    positive: str
    negative: str
    behavior: str = ""
    meta: dict = field(default_factory=dict)


@torch.no_grad()
def activations(
    backend,
    items: Sequence[PairItem],
    layers: Sequence[int],
    *,
    pool: str = "response_last",
    batch_size: int = 8,
    verbose: bool = True,
) -> np.ndarray:
    """返回 [n_items, n_layers, 2, d_model] 的 float32 激活。

    第 3 维 0 = positive，1 = negative。

    `pool` 的语义与 contract §3.1 一致：
        prompt_last    最后一个 **prompt** token（这里整段就是 prompt）
        response_last  最后一个 token
        cot_last       行为没有自然 CoT，用 response_last 代替并警告
        cot_mean       全部位置平均

    **不要在这里做左 padding 的偏移修正**——这个函数逐条 forward，
    没有 padding。批量只是为了吞吐，若实现成 batch，必须重新引入
    replay.py 里那个 `off = maxlen - L_` 的偏移，而那个偏移正是
    pilot 里最容易静默出错的地方。所以这里**故意**逐条跑。
    """
    if pool == "cot_last":
        # 情感/词汇类行为没有 CoT 边界。静默退化成 response_last 会
        # 让四个数据集的口径悄悄分叉，所以这里明确警告。
        print("    ⚠ pool=cot_last 在没有 CoT 结构的行为上不可靠（contract D-2），按 response_last 处理")
        pool = "response_last"
    if pool not in ("prompt_last", "response_last", "cot_mean"):
        raise ValueError(f"未知 pool={pool!r}")

    d = backend.d_model
    out = np.zeros((len(items), len(layers), 2, d), dtype=np.float32)

    for i, it in enumerate(items):
        for vi, text in enumerate((it.positive, it.negative)):
            ids = backend.tokens(text)
            if ids.shape[1] == 0:
                raise ValueError(f"空序列: item {i} variant {vi}")
            _, cache = backend.run_with_cache(
                ids, names_filter=[f"blocks.{L}.hook_resid_post" for L in layers]
            )
            for li, L in enumerate(layers):
                h = cache[f"blocks.{L}.hook_resid_post"][0].float()  # [seq, d]
                if pool == "prompt_last":
                    x = h[-1]
                elif pool == "response_last":
                    x = h[-1]
                else:  # cot_mean
                    x = h.mean(dim=0)
                out[i, li, vi] = x.cpu().numpy()

        if verbose and (i + 1) % 50 == 0:
            print(f"    抽激活 {i + 1}/{len(items)}")

    return out


def _layer_slice(acts: np.ndarray, layer_idx: int) -> np.ndarray:
    """取某一层的激活，[n_items, 2, d]。

    acts 的形状是 **[n_items, n_layers, 2, d]**（见 `activations()`），
    所以层在第 1 维。写成 `acts[layer_idx]` 会静默取到第 layer_idx 个
    **样本**——形状恰好还能往下算，于是错误一路传到向量、相图和结论。
    这是自测抓到的第一个 bug，保留这个函数作为唯一入口。
    """
    if acts.ndim != 4:
        raise ValueError(
            f"acts 应为 [n_items, n_layers, 2, d]，收到 {acts.shape}。"
            f"若这是单层的 [n, 2, d]，请显式加一维。"
        )
    if not 0 <= layer_idx < acts.shape[1]:
        raise IndexError(f"layer_idx={layer_idx} 越界（n_layers={acts.shape[1]}）")
    return acts[:, layer_idx]


def caa_vector(acts: np.ndarray, layer_idx: int, idx: np.ndarray | None = None) -> np.ndarray:
    """mean(positive) − mean(negative)。act 形状见 `_layer_slice`。"""
    a = _layer_slice(acts, layer_idx)
    if idx is not None:
        a = a[idx]
    return a[:, 0].mean(0) - a[:, 1].mean(0)


def whiten_vectors(acts: np.ndarray, layer_idx: int, eps: float = 1e-6) -> np.ndarray:
    """白化后的 CAA 向量（Fisher LDA）。

    pilot 的 paired 变体在 301 个混合组上 cos≈0.84，而 paired_nowhiten 是
    0.67–0.86。白化确实提高了稳定性。但**白化会改变方向**，所以：

        白化向量用于"能不能拿到效应"（G-C）
        未白化向量用于"路径分解的形状"（Q2）

    两者不可混用。这里默认返回两者，让调用方显式选。
    """
    a = _layer_slice(acts, layer_idx)
    X = np.concatenate([a[:, 0], a[:, 1]], axis=0).astype("float64")
    mu = X.mean(0, keepdims=True)
    Xc = X - mu
    # 协方差（用全部样本，含 within-class 结构）
    C = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
    w, V = np.linalg.eigh(C)
    w = np.clip(w, eps, None)
    W = V @ np.diag(1.0 / np.sqrt(w)) @ V.T
    delta = a[:, 0].mean(0) - a[:, 1].mean(0)
    return (W @ delta.astype("float64")).astype("float32")


def split_half_cos(
    acts: np.ndarray, layer_idx: int, n_splits: int = 10, seed: int = 0
) -> dict:
    """split-half 稳定性。contract F-04 的"入场券"，不是判决。

    pilot 的教训：设计 B 在全部 28 层 cos ≥ 0.98 却零效应。
    所以这个数字只能用来排除"向量是噪声"，不能用来证明"会有行为效应"。
    """
    n = acts.shape[0]
    rng = np.random.default_rng(seed)
    v_full = caa_vector(acts, layer_idx)
    cos_ab, cos_full = [], []
    for _ in range(n_splits):
        perm = rng.permutation(n)
        a, b = perm[: n // 2], perm[n // 2:]
        va = caa_vector(acts, layer_idx, a)
        vb = caa_vector(acts, layer_idx, b)
        cos_ab.append(_cos(va, vb))
        cos_full.append(_cos(va, v_full))
    return {
        "split_half_cos": float(np.mean(cos_ab)),
        "min_cos": float(np.min(cos_ab)),
        "cos_to_full": float(np.mean(cos_full)),
        "std_cos": float(np.std(cos_ab)),
        "n_pairs": n,
        "n_splits": n_splits,
    }


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-12 or nb < 1e-12:
        return NAN
    return float(a @ b / (na * nb))


# ----------------------------------------------------------------------
# 逐层扫描 + 最佳层（contract F-09b）
# ----------------------------------------------------------------------
def layer_sweep(acts: np.ndarray, layers: Sequence[int], seed: int = 0) -> list[dict]:
    rows = []
    for li, L in enumerate(layers):
        st = split_half_cos(acts, li, seed=seed)
        v = caa_vector(acts, li)
        rows.append({
            "layer": int(L),
            "split_half_cos": st["split_half_cos"],
            "min_cos": st["min_cos"],
            "cos_to_full": st["cos_to_full"],
            "vector_norm": float(np.linalg.norm(v)),
        })
    return rows


def pick_best_layer(
    sweep: list[dict],
    *,
    min_cos: float = 0.5,
    rule: str = "cos_then_stability",
) -> dict:
    """选最佳层。**规则必须预先注册**（contract D-4）。

    pilot 用 `z_score`（split-half 的 z）选向量，而 z 是稳定性指标。
    用稳定性选"最有效应"的层是选择偏差——稳定不等于有效。

    这里把规则写死成：先按 `split_half_cos` 过滤（< min_cos 直接淘汰），
    再在剩下的层里选 cos 最高的；如果多个层 cos 差距 < 0.02，选**中间层**
    （离输出越远越不容易退化成纯 direct）。

    **不要在这里引入"哪个层效果好"的信息**——那要 G-C 跑完才知道，
    而在 G-C 之前决定最佳层就构成了偷看。
    """
    if rule != "cos_then_stability":
        raise ValueError(f"未知规则 {rule!r}；只允许预先注册的规则")
    cand = [r for r in sweep if r["split_half_cos"] >= min_cos and np.isfinite(r["split_half_cos"])]
    if not cand:
        return {"layer": None, "reason": f"没有任何层的 split_half_cos ≥ {min_cos}"}

    top = max(r["split_half_cos"] for r in cand)
    near = [r for r in cand if top - r["split_half_cos"] < 0.02]
    near.sort(key=lambda r: r["layer"])
    chosen = near[len(near) // 2]
    return {
        "layer": int(chosen["layer"]),
        "split_half_cos": chosen["split_half_cos"],
        "n_candidates": len(cand),
        "n_near_tie": len(near),
        "rule": rule,
        "min_cos": min_cos,
    }


# ----------------------------------------------------------------------
# 保存
# ----------------------------------------------------------------------
def save_vectors(
    path: Path,
    per_layer: dict[int, np.ndarray],
    rms: dict[int, float],
    meta: dict,
) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    layers = sorted(per_layer)
    np.savez_compressed(
        path,
        vectors=np.stack([per_layer[L] for L in layers]).astype("float32"),
        layers=np.array(layers),
        rms=np.array([rms[L] for L in layers], dtype="float32"),
        meta=np.array([json.dumps(meta, ensure_ascii=False)], dtype=object),
    )


def load_vectors(path: Path) -> tuple[dict[int, np.ndarray], dict[int, float], dict]:
    import json

    z = np.load(path, allow_pickle=True)
    layers = [int(x) for x in z["layers"]]
    per_layer = {L: z["vectors"][i] for i, L in enumerate(layers)}
    rms = {L: float(z["rms"][i]) for i, L in enumerate(layers)}
    raw = z["meta"]
    meta = json.loads(str(raw[0])) if len(raw) else {}
    return per_layer, rms, meta


def save_activations(path: Path, acts: np.ndarray, layers, meta: dict | None = None) -> None:
    """把 `activations()` 的返回值落盘，供 `run.py --probe-layers` 离线探层用。

    探层（F-09b）只依赖激活张量，不依赖模型；把激活存下来就能在没有 GPU 的
    机器上复算 best_layer.json。
    """
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        acts=np.asarray(acts, dtype="float32"),
        layers=np.array(list(layers)),
        meta=np.array([json.dumps(meta or {}, ensure_ascii=False)], dtype=object),
    )


def load_activations(path: Path) -> dict:
    """读回 `save_activations` 的产物：{"acts", "layers", "meta"}。"""
    import json

    z = np.load(path, allow_pickle=True)
    key = "acts" if "acts" in z else "activations"
    raw = z["meta"] if "meta" in z else np.array([], dtype=object)
    return {
        "acts": z[key],
        "layers": [int(x) for x in z["layers"]] if "layers" in z else [],
        "meta": json.loads(str(raw[0])) if len(raw) else {},
    }


# ----------------------------------------------------------------------
# 自测
# ----------------------------------------------------------------------
def _self_test() -> int:
    ok = True
    rng = np.random.default_rng(0)

    # 构造：positive 在某个方向上有 +1 偏移
    d, n, nl = 16, 40, 3
    dirn = rng.standard_normal(d)
    dirn /= np.linalg.norm(dirn)
    acts = rng.standard_normal((n, nl, 2, d)).astype("float32") * 0.1
    acts[:, :, 0, :] += dirn[None, None, :] * 1.0

    v = caa_vector(acts, 1)
    if _cos(v, dirn) < 0.95:
        print(f"✗ CAA 方向错误: cos={_cos(v, dirn):.3f}")
        ok = False

    st = split_half_cos(acts, 1, seed=0)
    if st["split_half_cos"] < 0.9:
        print(f"✗ 有信号时 split-half 应该高，得到 {st['split_half_cos']:.3f}")
        ok = False

    # 白化后方向应仍与 dirn 正相关
    vw = whiten_vectors(acts, 1)
    if _cos(vw, dirn) < 0.8:
        print(f"⚠ 白化后方向偏离较大: cos={_cos(vw, dirn):.3f}")

    # 选层规则
    sweep = layer_sweep(acts, [0, 1, 2], seed=0)
    best = pick_best_layer(sweep)
    if best["layer"] is None:
        print(f"✗ 选不出层: {best}")
        ok = False

    # 纯噪声时选层的 min_cos 过滤应该生效
    noise = rng.standard_normal((n, nl, 2, d)).astype("float32")
    best_n = pick_best_layer(layer_sweep(noise, [0, 1, 2], seed=0), min_cos=0.9)
    if best_n["layer"] is not None:
        print(f"✗ 纯噪声在 min_cos=0.9 下不该选出层，得到 {best_n}")
        ok = False

    print("vectors self-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_self_test())
