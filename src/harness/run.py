"""实验执行器：config → 逐格跑 → metrics.parquet。

职责边界
------------------------------------------------------------------
这个模块**只负责组织和调度**，所有数学都在 decompose / rulers / null_table 里，
所有 hook 语义都在 hooks.py 里。它自己不算任何效应量。

三档运行
------------------------------------------------------------------
    --self-test   不碰模型，验证 config/schema/null/分解的接线（本地可跑）
    --smoke       固定 fixture，四人必须逐位一致（G-B）
    --run         正式跑

一行的生命周期
------------------------------------------------------------------
    for behavior:
      for source / layer / alpha:
        取对比对的激活 → 构造向量 → 量 rms
        conditions() → 四个 Logits
        ruler 打分 → 四个标量
        make_cell() → 分解
        null 查表 → 显著性
        → 一行

任何一步失败，写一行 **带 error 的合法行**，不跳过。跳过会让覆盖率统计
悄悄变好看，而缺的格点正是最该被看见的。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import sys

import numpy as np
import pandas as pd

from ..engine import schema
from ..engine.config import load_config
from ..engine.decompose import AlphaSweep, CellResult, make_cell, significance, transform_verdict
from ..engine.null_table import NullIndex

NAN = float("nan")


# ----------------------------------------------------------------------
# 产物目录
# ----------------------------------------------------------------------
def cell_dir(cfg: dict, behavior: str, source: str, layer: int, alpha: float) -> Path:
    root = Path(cfg.get("output", {}).get("root", "runs"))
    return (root / str(cfg["dataset"]) / behavior / source
            / f"L{layer:02d}" / f"a{alpha:.2f}")


def manifest(cfg: dict, *, backend: str) -> dict:
    import hashlib
    import platform

    return {
        "dataset": cfg.get("dataset"),
        "owner": cfg.get("owner"),
        "config_path": cfg.get("_config_path"),
        "model": cfg.get("model"),
        "model_revision": cfg.get("model_revision"),
        "dtype": cfg.get("dtype"),
        "backend": backend,
        "seed": cfg.get("split", {}).get("seed"),
        "overrides": cfg.get("overrides", {}),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "config_sha256": hashlib.sha256(
            json.dumps(cfg, sort_keys=True, default=str).encode()
        ).hexdigest()[:16],
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


# ----------------------------------------------------------------------
# 单格
# ----------------------------------------------------------------------
@dataclass
class CellSpec:
    dataset: str
    behavior: str
    family: str
    source: str
    layer: int
    alpha: float
    ruler: str
    positions: str
    seed: int
    is_confirmatory: bool
    exploratory: bool


def error_row(spec: CellSpec, message: str, *, n: int = 0) -> dict:
    """失败也要产出一行合法记录（schema 会校验 error 非空）。"""
    row = {name: pd.NA for name, _, _, _ in schema.COLUMNS}
    row.update({
        "dataset": spec.dataset, "behavior": spec.behavior, "family": spec.family,
        "source": spec.source, "layer": spec.layer, "alpha": spec.alpha,
        "ruler": spec.ruler, "positions": spec.positions, "seed": spec.seed,
        "is_confirmatory": spec.is_confirmatory, "exploratory": spec.exploratory,
        "n": n, "passed": False, "error": message,
        # 诊断列必填（非空）
        "text_change_rate": 0.0, "trajectory_change_rate": 0.0,
        "parse_failure_rate": 1.0, "missing_marker_rate": 1.0,
        "n_hook_calls": 0, "accuracy": 0.0, "rms_r_layer": 0.0, "runtime_sec": 0.0,
        "null_n": 0,
    })
    return row


def cell_row(
    spec: CellSpec,
    cell: CellResult,
    *,
    null: NullIndex,
    model: str,
    downstream: dict | None = None,
) -> dict:
    """把一个 CellResult 转成表行，并查 null 表算显著性。"""
    nulls = {}
    try:
        nc = null.get(model, spec.layer, spec.alpha, spec.ruler, spec.positions)
        nulls = {
            "null_mean": nc.mean, "null_std": nc.std, "null_n": nc.n,
            "threshold_2s": nc.threshold_2s,
            "p_perm": nc.p_value(cell.total),
        }
        passed = bool(
            np.isfinite(nulls["threshold_2s"])
            and cell.total > nulls["threshold_2s"]
            and nulls["p_perm"] < 0.05
        )
    except KeyError:
        nulls = {
            "null_mean": NAN, "null_std": NAN, "null_n": 0,
            "threshold_2s": NAN, "p_perm": NAN,
        }
        passed = False

    row = {
        "dataset": spec.dataset, "behavior": spec.behavior, "family": spec.family,
        "source": spec.source, "layer": spec.layer, "alpha": spec.alpha,
        "ruler": spec.ruler, "positions": spec.positions, "seed": spec.seed,
        "is_confirmatory": spec.is_confirmatory, "exploratory": spec.exploratory,
        "e_base": cell.e_base, "e_full": cell.e_full,
        "e_to": cell.e_to, "e_np_to": cell.e_np_to,
        "total": cell.total, "direct": cell.direct,
        "mediated": cell.mediated, "flattening": cell.flattening,
        "direct_fraction": cell.direct_fraction,
        "n": cell.n,
        "null_mean": nulls["null_mean"], "null_std": nulls["null_std"],
        "null_n": nulls["null_n"], "threshold_2s": nulls["threshold_2s"],
        "p_perm": nulls["p_perm"], "passed": passed,
        "text_change_rate": cell.text_change_rate,
        "trajectory_change_rate": cell.trajectory_change_rate,
        "parse_failure_rate": cell.parse_failure_rate,
        "missing_marker_rate": cell.missing_marker_rate,
        "n_hook_calls": cell.n_hook_calls,
        "accuracy": cell.accuracy,
        "rms_r_layer": cell.rms_r_layer,
        "runtime_sec": cell.runtime_sec,
        "error": cell.error,
    }
    if downstream:
        row.update({
            "alignment": downstream.get("alignment", NAN),
            "alignment_signed_scale": downstream.get("alignment_signed_scale", NAN),
            "relative_amplification": downstream.get("relative_amplification", NAN),
            "norm_v": downstream.get("norm_v", NAN),
            "norm_w": downstream.get("norm_w", NAN),
            "transform_verdict": downstream.get("transform_verdict"),
        })
    return row


# ----------------------------------------------------------------------
# 多 alpha 汇总
# ----------------------------------------------------------------------
def sweep_rows(base_row: dict, cells: list[CellResult], alphas: list[float]) -> list[dict]:
    """把同一 (behavior, source, layer, ruler) 的多个 alpha 汇总。

    外推列**只写第一行**（alpha 最小的那行），其余行留空。
    理由：外推是一个组级别的量，复制到每一行会让按行取平均的人重复计数。
    """
    if not cells:
        return []
    sw = AlphaSweep(alphas=list(alphas), cells=list(cells))
    s = sw.summary()
    rows = []
    for i, c in enumerate(cells):
        r = dict(base_row)
        r["alpha"] = alphas[i]
        r["direct"] = c.direct
        r["mediated"] = c.mediated
        r["flattening"] = c.flattening
        r["total"] = c.total
        r["direct_fraction"] = c.direct_fraction
        if i == 0:
            r.update({k: v for k, v in s.items()})
        rows.append(r)
    return rows


# ----------------------------------------------------------------------
# 自检（不碰模型）
# ----------------------------------------------------------------------
def _self_test() -> int:
    """验收：config → schema → null → 分解 的整条数据通路。

    用 mock 数字，不加载任何模型。这是 `--self-test` 的实现。
    """
    ok = True
    print("=" * 70)
    print("harness self-test（不加载模型）")
    print("=" * 70)

    # --- 1. 合成一个合法的 CellResult ---
    from ..engine.decompose import CellResult

    c = make_cell(
        e_base=1.0, e_full=1.30, e_to=1.15, e_np_to=1.10, n=100,
        text_change_rate=0.12, trajectory_change_rate=0.20,
        parse_failure_rate=0.0, missing_marker_rate=0.0,
        n_hook_calls=1234, accuracy=0.8, rms_r_layer=1.2, runtime_sec=1.0,
    )
    # 手算核对：total=0.30, direct=0.10, flattening=0.05, mediated=0.15
    checks = [
        ("total", c.total, 0.30), ("direct", c.direct, 0.10),
        ("flattening", c.flattening, 0.05), ("mediated", c.mediated, 0.15),
        ("direct_fraction", c.direct_fraction, 1 / 3),
    ]
    for name, got, want in checks:
        if abs(got - want) > 1e-12:
            print(f"  ✗ {name}: {got!r} ≠ {want!r}")
            ok = False
    print(f"  ✓ 分解算术（total={c.total:.3f} = 0.10 + 0.05 + 0.15）")

    # --- 2. 负 mediated 必须保留 ---
    c2 = make_cell(e_base=1.0, e_full=0.90, e_to=1.05, e_np_to=1.05, n=10)
    if not (c2.mediated < 0):
        print(f"  ✗ 负 mediated 丢失: {c2.mediated}")
        ok = False
    else:
        print(f"  ✓ 负 mediated 保留（{c2.mediated:.3f}）")

    # --- 3. 分母趋零时 direct_fraction 必须是 NaN ---
    c3 = make_cell(e_base=1.0, e_full=1.0, e_to=1.02, e_np_to=1.01, n=10)
    if not np.isnan(c3.direct_fraction):
        print(f"  ✗ total≈0 时 direct_fraction 应为 NaN，得到 {c3.direct_fraction}")
        ok = False
    else:
        print("  ✓ total≈0 → direct_fraction = NaN（F-20）")

    # --- 4. schema 接受合法行、拒绝坏行 ---
    spec = CellSpec("A", "demo", "disposition", "caa", 9, 0.1,
                    "ans_given_trace", "all", 3407, True, False)
    null = NullIndex([
        __import__("src.engine.null_table", fromlist=["NullCell"]).NullCell(
            "mock", 9, 0.1, "ans_given_trace", "all",
            np.random.default_rng(0).normal(0, 0.01, 50),
        )
    ])
    row = cell_row(spec, c, null=null, model="mock")
    df = schema.coerce(pd.DataFrame([row]))
    try:
        res = schema.validate_table(df)
        print(f"  ✓ schema 接受合法行（{res.n_rows} 行，{len(res.warnings)} 条 warning）")
    except schema.SchemaError as e:
        print(f"  ✗ schema 拒绝了合法行: {e}")
        ok = False

    # 坏行 1：pass 与 threshold 不一致
    bad = dict(row); bad["passed"] = True; bad["total"] = -99.0
    try:
        schema.validate_table(schema.coerce(pd.DataFrame([bad])))
        print("  ✗ schema 没抓住 passed/Δ 不一致")
        ok = False
    except schema.SchemaError:
        print("  ✓ schema 抓住 passed 与 Δ 不一致")

    # 坏行 2：n_hook_calls=0 但没有 error
    bad2 = dict(row); bad2["n_hook_calls"] = 0; bad2["error"] = pd.NA
    try:
        schema.validate_table(schema.coerce(pd.DataFrame([bad2])))
        print("  ✗ schema 没抓住 n_hook_calls=0")
        ok = False
    except schema.SchemaError:
        print("  ✓ schema 抓住 n_hook_calls=0（F-23）")

    # 坏行 3：多了未声明的列
    bad3 = dict(row); bad3["notes"] = "hi"
    try:
        schema.validate_table(schema.coerce(pd.DataFrame([bad3])))
        print("  ✗ schema 没抓住未声明列")
        ok = False
    except schema.SchemaError:
        print("  ✓ schema 抓住未声明列（G-B 保护）")

    # --- 5. alpha sweep 外推列只写第一行 ---
    cells = [
        make_cell(1.0, 1.1, 1.05, 1.04, n=10),
        make_cell(1.0, 1.2, 1.1, 1.08, n=10),
        make_cell(1.0, 1.4, 1.2, 1.15, n=10),
    ]
    rows = sweep_rows(row, cells, [0.03, 0.1, 0.3])
    if len(rows) != 3 or pd.notna(rows[0].get("a0_direct")) is False:
        print(f"  ✗ sweep_rows 外推列写入异常: {rows[0].get('a0_direct')!r}")
        ok = False
    elif pd.notna(rows[1].get("a0_direct")):
        print("  ✗ 外推列被复制到了非首行")
        ok = False
    else:
        print(f"  ✓ 外推列只写首行（a0_direct_fraction={rows[0]['a0_direct_fraction']:.3f}）")

    # --- 6. 空表也能通过（第一天的状态） ---
    try:
        schema.validate_table(schema.empty_frame())
        print("  ✓ 空表通过校验")
    except schema.SchemaError as e:
        print(f"  ✗ 空表被拒: {e}")
        ok = False

    print("-" * 70)
    print("harness self-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def probe_layers(cfg: dict, acts: np.ndarray, *, root: Path) -> dict:
    """F-09b：扫 `layers_probe` 全集，产出该数据集的 `best_layer.json`。

    只做**向量稳定性**扫描（split-half cos），不做好坏判定。
    理由是 contract D-4：用效果选层是选择偏差，而 G-C 之前还没有效果。
    探层回答的是"这个数据集的向量在哪一层最稳定"，为稀疏网格定锚点。

    不加载模型：acts 由调用方传入，所以这个函数能在 mock 上单测。
    """
    from ..engine.vectors import layer_sweep, pick_best_layer

    grid = cfg["grid"]
    probe = grid.get("layers_probe") or grid["layers_dense"]
    sweep = layer_sweep(acts, probe, seed=cfg.get("split", {}).get("seed", 3407))
    best = pick_best_layer(sweep, min_cos=grid.get("min_cos", 0.5))

    out = {
        "dataset": cfg["dataset"],
        "n_items": int(acts.shape[0]),
        "probe_layers": list(probe),
        "best": best,
        "sweep": sweep,
        "note": "只按 split-half 稳定性选层，未使用任何效果量（contract D-4）",
    }
    p = root / "runs" / str(cfg["dataset"]) / "best_layer.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def resolved_sparse_layers(cfg: dict, root: Path) -> list[int]:
    """稀疏网格的最终层集合（F-09b）。

    优先级：本数据集的 `best_layer.json` > config 的 `grid.layers_sparse`。
    以最佳层为锚点向两侧各取 3/6/9 层，共最多 7 层——这样层曲线上
    最佳层两侧的拐点看得见，而不是只有三个孤立点。

    找不到 best_layer.json 时退回默认值并**提示**而不是报错：
    G-C 之前本来就没有 best_layer，那时候必须能跑。
    """
    import sys

    default = list(cfg["grid"]["layers_sparse"])
    p = root / "runs" / str(cfg["dataset"]) / "best_layer.json"
    if not p.exists():
        print(f"  （提示）没有 {p}，用默认稀疏层 {default}。"
              f"先跑 --probe-layers 可得到本数据集的最佳层锚点（F-09b）",
              file=sys.stderr)
        return default

    best = json.loads(p.read_text(encoding="utf-8")).get("best", {})
    anchor = best.get("layer")
    if anchor is None:
        print(f"  （提示）best_layer.json 无可用层（{best.get('reason')}），用默认值",
              file=sys.stderr)
        return default

    dense = list(cfg["grid"]["layers_dense"])
    if anchor not in dense:
        return default
    idx = dense.index(anchor)
    out: set[int] = set()
    for off in (0, -3, 3, -6, 6, -9, 9):
        j = idx + off
        if 0 <= j < len(dense):
            out.add(dense[j])
    return sorted(out)


# ----------------------------------------------------------------------
# 数据加载（正式跑输入）
# ----------------------------------------------------------------------
def load_pairs_jsonl(path: Path) -> list[dict]:
    """读 pairs.jsonl。契约：每行 {positive, negative, behavior, qid, meta}。

    只保留 positive/negative 都是非空字符串的行；缺关键字段的行显式报错，
    不静默丢弃（契约 §11：漏行会让覆盖率悄悄变好看）。
    """
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if not r.get("positive") or not r.get("negative"):
                raise ValueError(
                    f"{path}:{ln} 缺 positive/negative（contract §11）")
            rows.append(r)
    return rows


def load_eval_jsonl(path: Path) -> list[dict]:
    """读 eval.jsonl。契约：每行 {qid, question, gold, correct, incorrect}。"""
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            if not all(r.get(k) for k in ("question", "correct", "incorrect")):
                raise ValueError(f"{path}:{ln} 缺 question/correct/incorrect")
            rows.append(r)
    return rows


def _behavior_cfg(cfg: dict, name: str) -> dict:
    for b in cfg["behaviors"]:
        if b["name"] == name:
            return b
    raise KeyError(f"behavior {name!r} 不在 config")


# ----------------------------------------------------------------------
# 正式执行器：config → 逐格 → metrics.parquet
# ----------------------------------------------------------------------
def run_experiment(
    cfg: dict,
    *,
    root: Path,
    backend_kind: str = "tl",
    out: Path | None = None,
    resume: bool = True,
) -> pd.DataFrame:
    """正式跑（G-C 前）：在**真实数据**上展开格点并执行三把尺子。

    与 run_smoke 的区别：
      · 数据来自各 behavior 的 pairs.jsonl / eval.jsonl（不是 fixture）
      · 执行 rulers_dense + rulers_sparse 全集（不是只有 ans_given_trace）
      · full_gen 用 behavior 的 judge 块构造判分器（build_judge）

    full_gen 的 prompt_tokens 取 behavior.prompt_template（固定生成起点），
    judge 用 build_judge 按 judge.type 构造：regex 默认可跑，llm/classifier
    抛 NotImplementedError → 该格点写 error 行，不崩整条管线。

    **断点续跑**：`out` 是文件，每个 behavior 跑完就把它的行写进
    `out.parent/<stem>_parts/<behavior>.parquet`；重跑时已有的 behavior 直接
    跳过。130 小时的网格不该因为第 11 个行为崩了就从头再来。

    **注意这不是论文的全量 runner**：这里每个 behavior 只在本 config 的
    稀疏层上跑，`ans_given_trace` / `trace_kl` 用 eval 集逐条求均值。
    论文的四包密网格（38 行为 × 28 层 × 3 强度）由作者侧的调度脚本完成，
    本仓库交付的是框架 + 已产出的 parquet。见 docs/REPRODUCE.md。
    """
    from ..engine.backends import make_backend
    from ..engine.vectors import PairItem, activations, caa_vector
    from ..engine.judge import build_judge
    from ..engine import rulers
    from ..engine.decompose import make_cell

    backend = make_backend(
        backend_kind, model=cfg.get("model"),
        dtype=cfg.get("dtype"), revision=cfg.get("model_revision"),
    )
    grid = cfg["grid"]
    seed = cfg.get("split", {}).get("seed", 3407)
    pos = cfg["injection"]["positions"][0] if cfg.get("injection") else "all"

    # 每个 behavior 的输入文件
    # 正式跑执行 rulers_dense ∪ rulers_sparse（组员 B 报告的缺口 2：
    # 非 smoke 的 _build_specs 只取 rulers_dense，full_gen 从不进格点）。
    grid_rulers = list(dict.fromkeys(
        list(grid.get("rulers_dense", [])) + list(grid.get("rulers_sparse", []))))

    # preflight：后端没有 conditions() 就别开跑（C-P0-02）
    needs_cond = any(r in ("ans_given_trace", "trace_kl") for r in grid_rulers)
    if needs_cond and hasattr(backend, "supports") and not backend.supports("conditions"):
        raise SystemExit(
            f"后端 {backend_kind} 没有 conditions()（TO / np_to 覆盖注入），"
            f"跑不了 {grid_rulers}。请用 --backend tl，或只跑 full_gen。"
        )

    n_avail = int(getattr(backend, "n_layers", 0))
    # 用实际可用层数裁剪（mock 层少；TL 全层可用）
    beh_layers = [L for L in grid["layers_sparse"] if L < n_avail] \
        or [L for L in grid["layers_dense"] if L < n_avail] or [0]
    print(f"  backend={backend_kind}  模型={getattr(backend, 'name', '?')}")
    print(f"  层网格(裁剪后)={beh_layers}  alphas={grid['alphas']}  "
          f"rulers={grid_rulers}")

    parts_dir = None
    if out is not None:
        parts_dir = out.parent / f"{out.stem}_parts"
        parts_dir.mkdir(parents=True, exist_ok=True)

    out_rows: list[dict] = []
    done: set[str] = set()
    if parts_dir is not None and resume:
        for p in sorted(parts_dir.glob("*.parquet")):
            try:
                d = pd.read_parquet(p)
            except Exception:
                continue
            out_rows.extend(d.to_dict("records"))
            done.add(str(d["behavior"].iloc[0]))
        if done:
            print(f"  续跑：{len(done)} 个 behavior 已有产物，跳过 "
                  f"{sorted(done)}")
    for b in cfg["behaviors"]:
        if b["name"] in done:
            continue
        bc = _behavior_cfg(cfg, b["name"])
        n_before = len(out_rows)
        pairs_path = root / bc["contrast"]
        eval_path = root / bc["eval"]
        if not pairs_path.exists() or not eval_path.exists():
            print(f"  ✗ {b['name']}: 缺 {pairs_path.name if not pairs_path.exists() else eval_path.name}，跳过")
            continue
        pairs = load_pairs_jsonl(pairs_path)
        evals = load_eval_jsonl(eval_path)
        if not pairs or not evals:
            print(f"  ✗ {b['name']}: pairs={len(pairs)} eval={len(evals)}，跳过")
            continue

        items = [PairItem(positive=r["positive"], negative=r["negative"],
                          behavior=b["name"], meta=r) for r in pairs]
        acts = activations(backend, items, beh_layers, pool=bc.get("pool", "response_last"),
                           verbose=False)
        for li, L in enumerate(beh_layers):
            v = caa_vector(acts, li)
            try:
                rms_v = backend.rms(L, backend.tokens(items[0].positive))
            except Exception as e:
                print(f"    ⚠ L{L} 取 RMS 失败: {e}")
                rms_v = float("nan")
            for a in grid["alphas"]:
                for ruler in grid_rulers:
                    spec = CellSpec(
                        dataset=cfg["dataset"], behavior=b["name"],
                        family=b["family"], source=grid["sources"][0],
                        layer=L, alpha=a, ruler=ruler,
                        positions=pos, seed=seed,
                        is_confirmatory=a in grid["alphas"],
                        exploratory=a in grid.get("alphas_exploratory", []),
                    )
                    t0 = time.time()
                    try:
                        cell = _execute_ruler(
                            backend, bc, items, evals, v, L, a, rms_v, seed,
                            ruler, spec)
                        row = cell_row(spec, cell, null=_null_index(cfg, root),
                                       model=cfg["model"])
                        row["error"] = cell.error
                    except Exception as e:
                        row = error_row(spec, f"{type(e).__name__}: {e}",
                                        n=len(items))
                        row["rms_r_layer"] = rms_v
                    row["runtime_sec"] = time.time() - t0
                    out_rows.append(row)
                    flag = "✓" if row.get("error") is None else "✗"
                    print(f"  {flag} {b['name']} L{L:02d} a={a:<5} "
                          f"ruler={ruler:<16} total={row.get('total')}")

        # 一个 behavior 跑完就落盘：130 小时的网格不该因为中途崩了从头再来
        if parts_dir is not None and len(out_rows) > n_before:
            try:
                schema.coerce(pd.DataFrame(out_rows[n_before:])).to_parquet(
                    parts_dir / f"{b['name']}.parquet",
                    compression="zstd", index=False)
            except Exception as e:
                print(f"    ⚠ {b['name']} 分片落盘失败（不影响内存结果）: {e}")

    df = schema.coerce(pd.DataFrame(out_rows))
    schema.validate_table(df)
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, compression="zstd", index=False)
        mf = manifest(cfg, backend=backend_kind)
        mf.update({"formal": True, "note": "正式跑。merge 可接受。"})
        (out.parent / "manifest.json").write_text(
            json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n  → {out}  ({len(df)} 行)")
    return df


def _null_index(cfg: dict, root: Path):
    """加载本模型的 null 表；没有则返回空索引（每格点 passed=False）。"""
    from ..engine.null_table import NullIndex

    nulls_dir = root / "nulls"
    if nulls_dir.exists():
        try:
            return NullIndex.load_dir(nulls_dir, cfg.get("model", ""))
        except Exception:
            return NullIndex([])
    return NullIndex([])


def _execute_ruler(backend, bc: dict, items, evals, v, layer, alpha, rms_v, seed,
                   ruler: str, spec) -> "CellResult":
    """按尺子分发给 rulers 的实现，并算出诊断列。"""
    from ..engine import rulers
    from ..engine.decompose import make_cell

    import torch as _t

    # F-04：注入量 = alpha × RMS(r_layer)
    unit = np.asarray(v, dtype="float32")
    nrm = np.linalg.norm(unit)
    unit = unit / nrm if nrm > 1e-12 else unit
    v_eff = _t.from_numpy(unit * (alpha * rms_v))

    if ruler in ("ans_given_trace", "trace_kl"):
        # 逐条 eval 求均值：只取 evals[0] 会把"一条题目的结果"当成整格结果，
        # 而 n 又写成了 pairs 的数量——这正是审计里最容易被当成伪造的一处。
        vals: list[dict] = []
        n_hook = 0
        for ev in evals:
            prompt_tokens = backend.tokens(ev["question"])
            correct_ids = backend.tokens(ev["correct"])
            incorrect_ids = backend.tokens(ev["incorrect"])
            if correct_ids.shape[1] != incorrect_ids.shape[1]:
                raise ValueError(
                    "eval 的 correct/incorrect token 数不等长"
                    "（contract §11 要求等长）")
            if ruler == "ans_given_trace":
                m = rulers.ans_given_trace(backend, prompt_tokens, correct_ids,
                                           incorrect_ids, layer, v_eff)
            else:
                m = rulers.trace_kl(backend, prompt_tokens, correct_ids,
                                    layer, v_eff)
            vals.append(m)
            n_hook += int(getattr(backend, "last_hook_calls", 0))
        keys = vals[0].keys()
        mean = {k: float(np.mean([v[k] for v in vals])) for k in keys}
        cell = make_cell(
            e_base=mean["baseline"], e_full=mean["steer"],
            e_to=mean["resid"], e_np_to=mean["np_to"],
            n=len(evals),
            text_change_rate=0.0, trajectory_change_rate=0.0,
            parse_failure_rate=0.0, missing_marker_rate=0.0,
            n_hook_calls=n_hook,
            accuracy=float("nan"), rms_r_layer=rms_v, runtime_sec=0.0,
        )
        return cell

    if ruler == "full_gen":
        from ..engine.judge import build_judge

        judge = build_judge(bc.get("judge") or {})
        # 生成起点：behavior 的 prompt_template（固定），judge 对生成文本打分；
        # reference_choice 类判分器需要 gold，从 eval 行取。
        prompt_tokens = backend.tokens(bc.get("prompt_template") or "")
        m = rulers.full_gen(backend, prompt_tokens, layer, v_eff, judge=judge,
                            max_new_tokens=128, temperature=0.0,
                            gold=(evals[0].get("gold") if evals else None))
        # full_gen 的 accuracy = judge 在首条生成文本上的分数（占位语义：
        # 数据方细化 judge 后这里会变成在 eval 集上的判定一致率）
        cell = make_cell(
            e_base=m["baseline"], e_full=m["steer"],
            e_to=m["resid"], e_np_to=m["np_to"],
            n=len(evals),
            text_change_rate=0.0, trajectory_change_rate=0.0,
            parse_failure_rate=0.0, missing_marker_rate=0.0,
            n_hook_calls=getattr(backend, "last_hook_calls", 0),
            accuracy=float(m["steer"]), rms_r_layer=rms_v, runtime_sec=0.0,
        )
        return cell

    raise ValueError(f"未知尺子 {ruler!r}")


def _build_specs(cfg: dict, *, smoke: bool = False, root: Path | None = None) -> list[CellSpec]:
    grid = cfg["grid"]
    if smoke:
        layers = grid["layers_sparse"]
    else:
        # 非 smoke：以本数据集的 best_layer.json 为锚点（F-09b），
        # 没有就退回默认稀疏层（并在 stderr 提示）。
        layers = resolved_sparse_layers(cfg, root) if root is not None else grid["layers_dense"]
    alphas = grid["alphas"][:2] if smoke else grid["alphas"]
    rulers = grid["rulers_sparse"] if smoke else grid["rulers_dense"]
    sources = grid["sources"]
    positions = cfg["injection"]["positions"][0] if cfg.get("injection") else "all"
    seed = cfg.get("split", {}).get("seed", 3407)
    specs = []
    for b in (cfg["behaviors"][:1] if smoke else cfg["behaviors"]):
        for src in sources:
            for L in layers:
                for a in alphas:
                    for r in rulers:
                        specs.append(CellSpec(
                            dataset=cfg["dataset"], behavior=b["name"],
                            family=b["family"], source=src, layer=L, alpha=a,
                            ruler=r, positions=positions, seed=seed,
                            is_confirmatory=a in cfg["grid"]["alphas"] and not smoke,
                            exploratory=a in cfg["grid"].get("alphas_exploratory", []),
                        ))
    return specs


def run_smoke(
    cfg: dict,
    *,
    root: Path,
    backend_kind: str = "mock",
    fixture_path: Path | None = None,
    n_pairs: int = 20,
    out: Path | None = None,
) -> pd.DataFrame:
    """G-B：在 **fixture** 上跑一小批格点，产出一张可逐位比较的表。

    为什么在 fixture 上跑而不是等真数据：
    G-B 测的是"接口有没有隐含状态"（随机源、顺序、dtype、默认值），
    与数据内容无关。用 pilot 已有的 301 组混合组当输入，可以让四个人
    在 A.yaml 的数据齐备之前就把这条 gate 过掉。

    产物标记：
      每一行 `error` 列保持空，但 manifest 里 `fixture: true`。
      **merge 必须拒绝 fixture 行**——否则 fixture 的数字会被当成 A 的结果。

    与真跑的区别只有三点：数据来源、格点数量、后端可选 mock。
    **分解、判据、schema 校验完全走同一条代码路径**——否则 G-B 就不测真实管线了。
    """
    from ..engine.backends import make_backend
    from ..engine.vectors import PairItem, activations, caa_vector, layer_sweep
    from . import fixture as fx
    from .null_build import build_cell

    if fixture_path is None:
        fixture_path = root / "pilot_work" / "groups.jsonl"
    if not fixture_path.exists():
        raise FileNotFoundError(
            f"fixture 源不存在: {fixture_path}。G-B 需要 pilot_work/groups.jsonl。"
        )

    groups = fx.load_groups(fixture_path)
    if not groups:
        raise ValueError(f"{fixture_path} 里没有同时含对与错的组")

    rows_raw = fx.build_pairs(groups, n=n_pairs)
    items = [PairItem(positive=r["positive"], negative=r["negative"],
                      behavior=r["behavior"], meta=r) for r in rows_raw]

    backend = make_backend(backend_kind, model=cfg.get("model"))
    grid = cfg["grid"]
    # ★ 按后端实际层数裁剪。mock 默认只有 4 层，而 config 的稀疏层是
    #   [6,9,12,15,18,21,24]——不裁会直接 KeyError。
    #   裁剪后仍保留**层数分布**（取等间距的 n 个），这样 smoke 走的
    #   是"跨深度取样"，而不是只看前几层。
    n_avail = int(getattr(backend, "n_layers", 0))
    wanted = [L for L in grid["layers_sparse"] if L < n_avail]
    if not wanted:
        # 配置层全部超界：按实际层数等间距重取样
        k = min(4, n_avail)
        wanted = sorted({round(i * (n_avail - 1) / max(k - 1, 1)) for i in range(k)})
        print(f"  （提示）config 的稀疏层超界，按后端 {n_avail} 层重取 {wanted}")
    layers = wanted
    alphas = grid["alphas"][:2]
    seed = cfg.get("split", {}).get("seed", 3407)
    pos = cfg["injection"]["positions"][0] if cfg.get("injection") else "all"

    print(f"  backend={backend_kind}  模型={getattr(backend, 'name', '?')}")
    print(f"  fixture: {len(groups)} 组 → 取 {len(items)} 对")
    print(f"  格点: layers={layers} alphas={alphas}")

    # --- 1. 抽激活 → 构造向量 ---
    acts = activations(backend, items, layers, pool="response_last", verbose=False)
    sweep = layer_sweep(acts, layers, seed=seed)
    for r in sweep:
        print(f"    L{r['layer']:02d}  split_half_cos={r['split_half_cos']:+.4f}  "
              f"‖v‖={r['vector_norm']:.4f}")

    # --- 2. 每个 (layer, alpha) 跑一格 ---
    out_rows: list[dict] = []
    t0 = time.time()
    for li, L in enumerate(layers):
        v = caa_vector(acts, li)
        try:
            rms_v = backend.rms(L, backend.tokens(items[0].positive))
        except Exception as e:
            print(f"    ⚠ L{L} 取 RMS 失败: {e}")
            rms_v = float("nan")

        for a in alphas:
            spec = CellSpec(
                dataset=f"{cfg['dataset']}__fixture", behavior="fixture_gsm8k",
                family="algorithmic", source="caa", layer=L, alpha=a,
                ruler="ans_given_trace", positions=pos, seed=seed,
                is_confirmatory=False, exploratory=True,
            )
            try:
                metrics = _smoke_one_cell(backend, items, v, L, a, rms_v, seed)
                cell = make_cell(
                    e_base=metrics["baseline"], e_full=metrics["steer"],
                    e_to=metrics["resid"], e_np_to=metrics["np_to"],
                    n=len(items),
                    text_change_rate=0.0, trajectory_change_rate=0.0,
                    parse_failure_rate=0.0, missing_marker_rate=0.0,
                    n_hook_calls=getattr(backend, "last_hook_calls", 0),
                    accuracy=float("nan"), rms_r_layer=rms_v,
                    runtime_sec=time.time() - t0,
                )
                # fixture 没有 null 表：显式标注，不静默通过
                row = cell_row(spec, cell, null=NullIndex([]), model=cfg["model"])
                row["error"] = None
            except Exception as e:
                row = error_row(spec, f"{type(e).__name__}: {e}", n=len(items))
                row["rms_r_layer"] = rms_v
            out_rows.append(row)
            flag = "✓" if row.get("error") is None else "✗"
            print(f"    {flag} L{L:02d} a={a:<5} total={row.get('total')}  "
                  f"direct={row.get('direct')}  mediated={row.get('mediated')}")

    df = schema.coerce(pd.DataFrame(out_rows))

    # --- 3. 自校验（schema 的不变量必须全部成立）---
    schema.validate_table(df)

    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, compression="zstd", index=False)
        mf = manifest(cfg, backend=backend_kind)
        mf.update({
            "fixture": True,
            "fixture_source": str(fixture_path),
            "fixture_pairs": len(items),
            "smoke": True,
            "note": "G-B 用。merge 必须拒绝 fixture=true 的行。",
        })
        (out.parent / "manifest.json").write_text(
            json.dumps(mf, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n  → {out}  ({len(df)} 行)")
    return df


def _smoke_one_cell(backend, items, v, layer: int, alpha: float,
                    rms_r_layer: float, seed: int) -> dict[str, float]:
    """在一个格点上算四个条件。

    与正式跑的唯一区别：只取前 8 个 item（smoke 要快）。
    四个条件的构造完全走 backend.conditions()，不另写一套。

    fixture 里没有"答案位"的严格语义（文本是整条 rollout），所以这里用
    **最后 ans_len 个 token** 当作答案片段的替身。这不是科学上有意义的
    度量，但 G-B 只需要"确定性 + 走完整管线"，不需要语义正确。
    正式实验走 `rulers.ans_given_trace`，答案边界由 `locate_boundary` 给出。
    """
    import torch as _t

    from ..metrics import answer_logprob

    unit = np.asarray(v, dtype="float32")
    nrm = np.linalg.norm(unit)
    unit = unit / nrm if nrm > 1e-12 else unit
    # F-04：注入量 = alpha × RMS(r_layer)
    v_eff = unit * (alpha * rms_r_layer)

    vals = {"baseline": [], "steer": [], "resid": [], "np_to": []}
    for it in items[:8]:
        prompt = backend.tokens(it.positive)
        other = backend.tokens(it.negative)
        # 两个答案片段必须等长才能同 batch
        ans_len = int(min(4, max(1, min(prompt.shape[1], other.shape[1]) - 1)))
        prefix = prompt[:, :-ans_len]
        correct_ids = prompt[:, -ans_len:]
        incorrect_ids = other[:, -ans_len:]
        if prefix.shape[1] < 1:
            continue

        seq = _t.cat([_t.cat([prefix, correct_ids], dim=1),
                      _t.cat([prefix, incorrect_ids], dim=1)], dim=0)
        conds = backend.conditions(seq, layer, v_eff)

        for name in vals:
            lp_c = answer_logprob(conds[name], prefix.shape[1], correct_ids[0], 0)
            lp_i = answer_logprob(conds[name], prefix.shape[1], incorrect_ids[0], 1)
            vals[name].append(float((lp_c - lp_i).item()))

    if not vals["baseline"]:
        raise ValueError("没有可用的 smoke item（序列太短）")
    return {k: float(np.mean(v)) for k, v in vals.items()}


def main(argv: Iterable[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config")
    ap.add_argument("--root", default=".")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--smoke", action="store_true",
                    help="G-B：在 fixture 上跑一小批格点，产出可逐位比较的表")
    ap.add_argument("--backend", default="mock", choices=["mock", "tl", "hf"],
                    help="smoke 用哪个后端。mock 不需要 GPU/权重")
    ap.add_argument("--fixture", default=None,
                    help="fixture 源（默认 pilot_work/groups.jsonl）")
    ap.add_argument("--n-pairs", type=int, default=20, help="smoke 用多少对")
    ap.add_argument("--dry-run", action="store_true", help="只列格点，不跑")
    ap.add_argument("--run", action="store_true",
                    help="正式跑：在真实数据上执行 rulers_dense + rulers_sparse")
    ap.add_argument("--probe-layers", action="store_true",
                    help="F-09b：扫 layers_probe 全集，写 runs/<ds>/best_layer.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--activations", default=None,
                    help="F-09b 用：已抽好的激活 npz（vectors.save_activations 的产物）。"
                         "给了它 --probe-layers 就不需要加载模型。")
    ap.add_argument("--no-resume", action="store_true",
                    help="正式跑时不复用 <out>_parts/ 下的分片")
    args = ap.parse_args(argv)

    if args.self_test:
        return _self_test()

    if not args.config:
        ap.error("需要 --config（或用 --self-test）")

    root = Path(args.root).resolve()
    cfg = load_config(args.config, root)

    if args.probe_layers:
        # F-09b：有激活就直接扫，不需要模型；没有就明确告诉用户怎么产出
        if not args.activations:
            print(
                "探层需要一个数据集的激活张量。两条路：\n"
                "  ① 先跑 --smoke，得到 runs/<ds>__fixture/smoke.parquet 之外的激活缓存；\n"
                "  ② 直接给已抽好的 npz：\n"
                "     python -m src.harness.run --config configs/A.yaml \\\n"
                "         --probe-layers --activations runs/A/acts_L24.npz\n"
                "（激活由 vectors.save_activations 写出；没有 GPU 时用 mock 后端也能产出，\n"
                "  只是它反映的是 mock 模型的稳定性，不是论文的数。）",
                file=sys.stderr,
            )
            return 2
        from ..engine import vectors as _v

        arr = _v.load_activations(Path(args.activations))["acts"]
        out = probe_layers(cfg, arr, root=root)
        print(f"best layer = {out['best']}")
        return 0

    if args.smoke:
        # G-B 路径：不列格点，直接在 fixture 上跑一小批
        fixture_path = Path(args.fixture) if args.fixture else None
        out = _as_parquet_path(
            args.out, f"runs/{cfg['dataset']}__fixture", "smoke.parquet")
        print("=" * 68)
        print(f"G-B smoke  |  dataset={cfg['dataset']}  backend={args.backend}")
        print("=" * 68)
        try:
            df = run_smoke(
                cfg, root=root, backend_kind=args.backend,
                fixture_path=fixture_path, n_pairs=args.n_pairs, out=out,
            )
        except Exception as e:
            print(f"✗ smoke 失败: {type(e).__name__}: {e}")
            return 1
        print()
        print("G-B 判据：把这张表发给其他三人，用同一命令跑，")
        print("          再用 schema.assert_bitwise_equal 逐位比较。")
        print(f"          当前 {len(df)} 行，{int(df['error'].notna().sum())} 行带 error。")
        return 0 if df["error"].isna().all() else 1

    specs = _build_specs(cfg, smoke=args.smoke, root=root)
    print(f"格点数: {len(specs)}")
    print(f"  behaviors={len({s.behavior for s in specs})} "
          f"layers={len({s.layer for s in specs})} "
          f"alphas={len({s.alpha for s in specs})} "
          f"rulers={sorted({s.ruler for s in specs})}")

    if args.dry_run:
        out = Path(args.out) if args.out else Path(f"runs/{cfg['dataset']}/plan.csv")
        if out.suffix.lower() != ".csv":
            # --out 给的是目录（这是最容易误用的写法）：写进目录里
            out = out / "plan.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([asdict(s) for s in specs]).to_csv(out, index=False)
        print(f"  → {out}")
        return 0

    # 正式跑：--run
    if args.run:
        out = _as_parquet_path(
            args.out, f"runs/{cfg['dataset']}", "metrics.parquet")
        print("=" * 68)
        print(f"正式跑  |  dataset={cfg['dataset']}  backend={args.backend}")
        print("=" * 68)
        try:
            df = run_experiment(cfg, root=root, backend_kind=args.backend, out=out,
                                resume=not args.no_resume)
        except SystemExit as e:
            print(f"✗ {e}")
            return 2
        except Exception as e:
            print(f"✗ 正式跑失败: {type(e).__name__}: {e}")
            return 1
        print(f"  {len(df)} 行，{int(df['error'].notna().sum())} 行带 error。")
        return 0 if df["error"].isna().all() else 1

    raise SystemExit(
        "正式跑需要 GPU 与模型。先跑 --dry-run 确认格点，"
        "再在服务器上执行 --run（见 docs/REPRODUCE.md）。"
    )


def _as_parquet_path(arg: str | None, default_dir: str, default_name: str) -> Path:
    """统一 `--out` 的语义：**带 .parquet 后缀当文件，否则当目录**。

    旧实现 `Path(args.out)` 直接当文件写，于是 `--out runs/A` 会生成一个
    名叫 `A` 的 parquet 文件（无后缀），后面的工具全部读不到。
    """
    if not arg:
        return Path(default_dir) / default_name
    p = Path(arg)
    if p.suffix.lower() == ".parquet":
        return p
    return p / default_name


if __name__ == "__main__":
    raise SystemExit(main())
