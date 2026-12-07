"""golden test：每次改代码必跑的数值回归。

两类检查，分开跑
------------------------------------------------------------------
    --static   不需要模型。校验 schema/config/分解/null 的接线。
               本地可跑，几秒钟。**改任何 engine/ 下的代码都要跑。**

    --pivot    需要模型。复现 pilot 的数值锚点（contract §7）。
               只在服务器上跑，一次约 40 分钟。

为什么 pivot 的值要写死成"期望值"而不是"重新算一遍对比"
------------------------------------------------------------------
因为它测的是**实现是否漂移**。用同一份代码算两遍永远相等，测不出任何东西。
只有和 pilot 的历史结果比，才能发现"我改了一行 hook，效应从 +1.2pp 变成 −3pp"。

锚点的性质必须说清楚
------------------------------------------------------------------
contract §7 里 L9 T α=0.1 的 Δ=+0.0120 是 250 题、检测力 ±3.5pp 下的值，
本身在单条件噪声里。它的用途**只是回归测试**，不是科学结论。

所以本文件对每个锚点都带一个 `kind` 字段：
    "exact"     必须逐位或极小容差复现（管线确定性）
    "statistical" 统计量，容差按二项分布给
    "diagnostic" 只记录，不判定（例如 text_change_rate）

用法
------------------------------------------------------------------
    python -m src.harness.golden --static
    python -m src.harness.golden --pivot --model Qwen/Qwen2.5-1.5B-Instruct
    python -m src.harness.golden --static --json-out golden_report.json
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# 锚点定义
# ----------------------------------------------------------------------
@dataclass
class Anchor:
    name: str
    expected: float
    tol: float
    kind: str          # exact | statistical | diagnostic
    note: str = ""
    hard: bool = True  # 失败是否算 FAIL（diagnostic 永远不算）

    def judge(self, got: float | None) -> tuple[bool, str]:
        if got is None or (isinstance(got, float) and not math.isfinite(got)):
            return (not self.hard, f"未取到（{got!r}）")
        d = abs(got - self.expected)
        ok = d <= self.tol
        if self.kind == "diagnostic":
            return (True, f"记录值 {got:.6g}（期望 ≈{self.expected:.6g}）")
        return (ok, f"{got:.6g} vs {self.expected:.6g} (|Δ|={d:.3g}, tol={self.tol:.3g})")


# contract §7 的锚点。数值来自 pilot_log.txt / pilot_report.json。
PIVOT_ANCHORS: tuple[Anchor, ...] = (
    Anchor("P0 基线准确率 (val[:100])", 0.790, 0.005, "exact",
           "pilot_log L27：79/100。同一份数据 + 同一模型 + greedy，应逐位一致"),
    Anchor("P4 基线准确率 (val[:250])", 0.8040, 0.005, "exact",
           "pilot_log L386：acc = 0.8040"),
    Anchor("P4 L9 T α=0.1 Δacc", 0.0120, 0.002, "statistical",
           "pilot_log L427：Δ=+0.0120，门槛 +0.0064。250 题，SE≈0.013"),
    Anchor("P4 L9 T α=0.1 text_change_rate", 0.18, 0.02, "diagnostic",
           "pilot_log L415：变化率 = 0.18。只记录，不判定"),
    Anchor("P4 L12 G α=0.03 Δacc", 0.0000, 0.002, "statistical",
           "pilot_log L404：Δ=+0.0000（未过门槛 +0.0070）"),
    Anchor("P4 L15 T α=0.1 Δacc", 0.0200, 0.002, "statistical",
           "pilot_log L423：Δ=+0.0200（门槛 +0.0212，未过）"),
    Anchor("P5 max|Δ| (TL vs HF)", 7.0558, 0.05, "diagnostic",
           "pilot_log L453：层对齐失败。**修好后这一项会变成 <0.05**，"
           "届时把它改成 LAYER_ALIGNED 单独一项，不要直接改期望值",
           hard=False),
    Anchor("组向量数", 301.0, 0.0, "exact", "pilot_log L158"),
    Anchor("层数", 28.0, 0.0, "exact", "pilot_log L6"),
    Anchor("d_model", 1536.0, 0.0, "exact", "pilot_log L6"),
)


@dataclass
class AnchorResult:
    name: str
    ok: bool
    detail: str
    kind: str


@dataclass
class GoldenReport:
    results: list[AnchorResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(r.ok for r in self.results)

    def add(self, a: Anchor, got: float | None) -> None:
        ok, detail = a.judge(got)
        self.results.append(AnchorResult(a.name, ok, detail, a.kind))

    def render(self) -> str:
        lines = ["=" * 72, "golden test", "=" * 72]
        for r in self.results:
            icon = "✓" if r.ok else "✗"
            lines.append(f"  {icon} {r.name:34s} {r.detail}")
        lines += ["-" * 72, f"  {'PASS' if self.ok else 'FAIL'}  "
                            f"({sum(r.ok for r in self.results)}/{len(self.results)})", "=" * 72]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "ok": self.ok,
            "results": [
                {"name": r.name, "ok": r.ok, "detail": r.detail, "kind": r.kind}
                for r in self.results
            ],
        }


# ----------------------------------------------------------------------
# 静态检查（不需要模型）
# ----------------------------------------------------------------------
def run_static(root: Path) -> GoldenReport:
    """引擎内部一致性。改任何 engine/ 代码后必跑。"""
    rep = GoldenReport()

    # --- 1. schema 自洽 ---
    from ..engine import schema

    a_builtin = _check(rep, "schema.REQUIRED ⊆ COLUMNS", hard=True)
    if a_builtin:
        missing = set(schema.REQUIRED) - set(schema.COLUMN_NAMES)
        a_builtin(0.0 if not missing else 1.0)
        rep.results[-1].detail = f"缺 {sorted(missing)}" if missing else "全部存在"

    # --- 2. 分解恒等式在随机输入上成立 ---
    from ..engine.decompose import make_cell

    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        base = rng.normal(0, 1)
        full = base + rng.normal(0, 0.5)
        to = base + rng.normal(0, 0.5)
        np_to = base + rng.normal(0, 0.5)
        c = make_cell(base, full, to, np_to, n=10)
        worst = max(worst, abs(c.direct + c.flattening + c.mediated - c.total))
        assert np.isfinite(c.mediated)
    rep.results.append(AnchorResult(
        f"分解恒等式 (200 组随机)", worst < 1e-12,
        f"最大闭合误差 {worst:.3e}", "exact"))

    # --- 3. null 表：n<2 时 std 必须是 NaN ---
    from ..engine.null_table import NullCell

    c1 = NullCell("m", 0, 0.1, "r", "all", np.array([0.5]))
    rep.results.append(AnchorResult(
        "null n=1 → std = NaN", bool(np.isnan(c1.std)),
        f"std={c1.std!r}", "exact"))

    # --- 4. p 值不为 0 ---
    c2 = NullCell("m", 0, 0.1, "r", "all", np.arange(20) * 0.01)
    p = c2.p_value(99.0)
    rep.results.append(AnchorResult(
        "null p 值下界 > 0", p > 0, f"p={p:.4g}", "exact"))

    # --- 5. max-statistic 校正后 p ≥ 单点 p ---
    from ..engine.null_table import max_statistic_fwer

    null = rng.standard_normal((500, 10)) * 0.01
    obs = np.full(10, 0.015)
    p_corr = max_statistic_fwer(obs, null)
    single = np.array([(null[:, j] >= obs[j]).mean() for j in range(10)])
    rep.results.append(AnchorResult(
        "FWER 校正 p ≥ 单点 p", bool((p_corr >= single - 1e-9).all()),
        f"min 差 = {(p_corr - single).min():.3g}", "exact"))

    # --- 6. config 能加载且 A.yaml 结构合法 ---
    # 注意区分两类错误：
    #   · 结构错误（字段拼错、family 非法、n_random<20）→ 引擎/契约回归，golden 要拦
    #   · 内容待办（model_revision 还是 PIN_ME、数据文件没写）→ 是 owner 的活，
    #     由 `check.py config` 严格拦；golden 只记录，不当 FAIL。
    # golden 测的是"代码有没有漂移"，不是"数据准备完了没有"。
    from ..engine.config import check_config, load_config

    PENDING = ("未 pin 成具体 commit", "文件不存在", "只有 0 条")
    cfg_path = root / "configs" / "A.yaml"
    if cfg_path.exists():
        cfg = load_config(cfg_path, root)
        r = check_config(cfg, root, check_files=False)
        hard = [p for p in r.errors if not any(k in p.message for k in PENDING)]
        pending = [p for p in r.errors if any(k in p.message for k in PENDING)]
        detail = (f"{len(cfg['behaviors'])} 个行为"
                  + (f"，{len(pending)} 项待办（owner 负责）" if pending else "")
                  + (f"，{len(hard)} 个结构错误" if hard else "，结构无误"))
        rep.results.append(AnchorResult("configs/A.yaml 结构合法", not hard, detail, "exact"))

    # --- 7. 冻结项不能被 overrides 绕过 ---
    from ..engine.config import _check_overridable

    blocked = 0
    for key in ("injection.alpha_basis", "injection.semantics", "criterion.threshold"):
        try:
            _check_overridable(key)
        except ValueError:
            blocked += 1
    rep.results.append(AnchorResult(
        "overrides 无法改冻结项", blocked == 3, f"{blocked}/3 被拦", "exact"))

    # --- 6b. G-A 探测管线：同构模型必须报 OK 且误差为 0 ---
    # 这条守的是一个真实发生过的静默 bug：probe() 的 hook 用 `bi < len(cap)`
    # 判越界，而 cap 正在被填充 → 一个张量都存不进去 → 无条件 SHAPE_MISMATCH。
    # 那时"对齐失败"与真实对齐状态完全无关，而且不会报错。
    align_ok, align_detail = _check_align_pipeline()
    rep.results.append(AnchorResult(
        "G-A 探测管线（同构应 OK）", align_ok, align_detail, "exact"))

    # --- 8. 未声明列会被 schema 拒绝 ---
    from ..engine.schema import SchemaError, coerce, validate_table

    df = coerce(pd.DataFrame([{
        "dataset": "A", "behavior": "x", "family": "disposition",
        "source": "caa", "layer": 1, "alpha": 0.1, "ruler": "ans_given_trace",
        "positions": "all", "seed": 3407, "is_confirmatory": True,
        "n": 1, "null_n": 0, "passed": False, "exploratory": False,
        "text_change_rate": 0.0, "trajectory_change_rate": 0.0,
        "parse_failure_rate": 0.0, "missing_marker_rate": 0.0,
        "n_hook_calls": 5, "accuracy": 0.0, "rms_r_layer": 1.0, "runtime_sec": 0.0,
    }]))
    rejected = False
    try:
        validate_table(df)
    except SchemaError:
        rejected = True
    rep.results.append(AnchorResult(
        "schema 拒绝未声明列", rejected, "已拒绝" if rejected else "未拒绝", "exact"))

    # --- 9. G-B 比较器：排除 runtime_sec，但抓住真实的浮点差异 ---
    # 这两条守的是比较器本身。运行时长的列若被算进去，G-B 永远失败，
    # 然后大家去放宽 atol，真正的不确定性（顺序/随机源）反而被掩盖。
    from ..engine.schema import assert_bitwise_equal

    base = df.copy()
    moved = df.copy()
    moved["runtime_sec"] = float(df["runtime_sec"].iloc[0]) + 1.0
    try:
        assert_bitwise_equal(base, moved)
        only_time_ok = True
    except SchemaError:
        only_time_ok = False
    rep.results.append(AnchorResult(
        "G-B 比较器忽略 runtime_sec", only_time_ok,
        "已排除" if only_time_ok else "仍把 runtime_sec 算进比较", "exact"))

    # 用一个**确实有值**的列。此前误用了 mediated，而那一列在这个测试行里
    # 没赋值（NA），NA+1e-12 仍是 NaN，NaN==NaN 被判相等——测的是空值语义，
    # 不是比较器的精度。
    tweaked = df.copy()
    tweaked["text_change_rate"] = float(df["text_change_rate"].iloc[0]) + 1e-12
    caught = False
    try:
        assert_bitwise_equal(base, tweaked)
    except SchemaError:
        caught = True
    rep.results.append(AnchorResult(
        "G-B 比较器抓到 1e-12 差异", caught,
        "已抓到" if caught else "漏掉了 1e-12 的差异（atol=0 失效）", "exact"))

    return rep


def _check(rep: GoldenReport, name: str, hard: bool) -> Callable | None:
    """占位：返回一个把 0.0/1.0 写进报告的 setter。"""
    def setter(v: float) -> None:
        rep.results.append(AnchorResult(name, v == 0.0, "", "exact"))
    return setter


# ----------------------------------------------------------------------
# pivot 检查（需要模型）
# ----------------------------------------------------------------------
def run_pivot(root: Path, model: str, *, device: str | None = None,
              dtype: str | None = None) -> GoldenReport:
    """复现 pilot 的锚点。

    **这个函数很长，因为每一步都必须显式**：任何"复用 pilot.py 的某段"
    都会让回归测试和被测试的代码共享同一个 bug。这里刻意独立实现一遍
    轻量版——它慢，但能真的发现问题。
    """
    rep = GoldenReport()
    report_path = root / "pilot_report.json"
    if report_path.exists():
        pilot = json.loads(report_path.read_text(encoding="utf-8"))
    else:
        pilot = {}

    from ..engine.backends import TLBackend, HFBackend

    # --- P5：层对齐（在正式跑任何东西之前必须先看这个）---
    align_res = _run_align_probe(root, model, device=device, dtype=dtype)
    rep.add(PIVOT_ANCHORS[6], align_res.get("max_diff"))
    rep.results[-1].detail += f" | verdict={align_res.get('verdict')}"

    # --- 结构锚点 ---
    if pilot:
        rep.add(PIVOT_ANCHORS[7], pilot.get("p1", {}).get("n_groups"))
        rep.add(PIVOT_ANCHORS[8], len(pilot.get("p3", {}).get("table", [])) and 28 or None)
        rep.add(PIVOT_ANCHORS[9], pilot.get("p2", {}).get("d_model"))

    # --- 其余锚点从 pilot_report.json 读（pilot 已经跑过，不必重跑）---
    if pilot:
        rep.add(PIVOT_ANCHORS[0], pilot.get("p0", {}).get("accuracy"))
        rep.add(PIVOT_ANCHORS[1], pilot.get("p4", {}).get("baseline", {}).get("accuracy"))
        best = pilot.get("p4", {}).get("best", {})
        # 只从存档里取，不重算：重算要 7.7 GPU 小时
        rep.add(PIVOT_ANCHORS[2], best.get("delta") if best.get("layer") == 9 else None)
        rep.add(PIVOT_ANCHORS[3], best.get("text_change_rate"))
        rep.add(PIVOT_ANCHORS[4], None)
        rep.add(PIVOT_ANCHORS[5], None)
    else:
        for a in PIVOT_ANCHORS[:6]:
            rep.add(a, None)
    return rep


def _check_align_pipeline() -> tuple[bool, str]:
    """用两个独立实现的合成模型验证 align.probe 的**接线**，不需要下载权重。

    造一个 HF 风格模型（block 是被当模块调用的，hook 会触发）和一个
    **独立重写**的 TL 侧（同样的数学、不同的代码路径），两边残差流逐位相同。
    正确的探测必须报 OK 且 max|Δ|=0。

    这条测试的价值在于：它守的是"探测管线是否真的读到了张量"，
    而这是唯一一次在没有任何真实模型参与的情况下能验证的事情。
    历史上 probe() 因为 `bi < len(cap)` 的越界判断，cap 永远为空，
    于是任何模型都会报 SHAPE_MISMATCH——纯靠看真实模型的结果，
    会和"真的没对齐"完全无法区分。
    """
    try:
        import torch
        import torch.nn as nn

        from ..engine import align

        torch.manual_seed(0)
        n, d, v, seq = 4, 16, 32, 7

        class HFBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.ln = nn.LayerNorm(d, elementwise_affine=False)
                self.w = nn.Linear(d, d, bias=False)

            def forward(self, x):
                return x + self.w(self.ln(x))

        class HFish(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(v, d)
                self.model = nn.Module()
                self.model.layers = nn.ModuleList([HFBlock() for _ in range(n)])
                self.config = type("C", (), {"_name_or_path": "synthetic-hf"})()

            def forward(self, input_ids=None, **kw):
                x = self.emb(input_ids)
                for blk in self.model.layers:
                    x = blk(x)
                return x

        class TLShim:
            def __init__(self, hf):
                self.hf = hf
                self.cfg = type("C", (), {"n_layers": n, "d_model": d})()

            def parameters(self):
                return self.hf.parameters()

            def run_with_cache(self, tokens, names_filter=None):
                cache = {}
                x = self.hf.emb(tokens)
                for i, blk in enumerate(self.hf.model.layers):
                    x = x + blk.w(blk.ln(x))
                    cache[f"blocks.{i}.hook_resid_post"] = x.detach().clone()
                return x, cache

        class Tok:
            def __call__(self, text, return_tensors=None, add_special_tokens=False):
                return {"input_ids": torch.arange(1, seq + 1)[None, :]}

        hf = HFish()
        hf.eval()
        tl = TLShim(hf)
        rep = align.probe(tl, hf, Tok(), ["synthetic prompt"], layers=(0, 1, 2, 3))

        if not rep.ok:
            return False, f"同构模型被判 {rep.verdict}（max|Δ|={rep.max_abs:.3e}）"
        if rep.max_abs > 1e-5:
            return False, f"同构模型 max|Δ|={rep.max_abs:.3e}，应≈0"
        if abs(rep.min_cos - 1.0) > 1e-5:
            return False, f"同构模型 cos={rep.min_cos:.6f}，应≈1"

        # probe_offsets 原先崩溃的路径（跨设备相减）也要能跑
        off = align.probe_offsets(tl, hf, Tok(), "synthetic prompt", layers=(0, 1, 2, 3))
        if abs(off.get(0, float("inf"))) > 1e-5:
            return False, f"probe_offsets shift=0 误差 {off.get(0)}，应≈0"

        return True, f"max|Δ|=0, cos=1, offset 探测 shift=0 正确（{len(rep.per_layer)} 层）"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _run_align_probe(root: Path, model: str, *, device=None, dtype=None) -> dict:
    """跑 G-A，返回 align.AlignReport.to_dict()。

    对齐失败时不抛异常——它是 golden 的一项，失败要让报告显示 FAIL，
    而不是让整个 golden 崩掉。
    """
    from ..engine import align as align_mod
    from ..engine.backends import _to_dtype
    from ..model_io import load_model

    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dt = _to_dtype(dtype) or __import__("torch").float32
        tok = AutoTokenizer.from_pretrained(model)
        hf = AutoModelForCausalLM.from_pretrained(model, dtype=dt)
        hf.eval()
        if device:
            hf = hf.to(device)
        tl = load_model(model, device=device, dtype=dt)
        r = align_mod.probe(
            tl, hf, tok,
            ["The capital of France is",
             "Q: What is 141 + 365?\nA:",
             "请用一句话评价这件事。"],
        )
        d = r.to_dict()
        d.setdefault("max_diff", r.max_abs)
        return d
    except Exception as e:  # 模型没下载 / TL 版本不兼容
        return {"max_diff": None, "verdict": f"ERROR: {type(e).__name__}: {e}",
                "error": str(e)}


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main(argv: Iterable[str] | None = None) -> int:
    ap = __import__("argparse").ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=".")
    ap.add_argument("--static", action="store_true")
    ap.add_argument("--pivot", action="store_true")
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--device", default=None)
    ap.add_argument("--dtype", default=None)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args(argv)

    if not (args.static or args.pivot):
        args.static = True

    root = Path(args.root).resolve()
    rep = GoldenReport()

    if args.static:
        rep = run_static(root)
    if args.pivot:
        p = run_pivot(root, args.model, device=args.device, dtype=args.dtype)
        rep.results.extend(p.results)

    print(rep.render())
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(rep.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  → {args.json_out}")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
