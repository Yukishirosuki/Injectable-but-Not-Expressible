"""config 读取、继承合并与校验。

设计约束
------------------------------------------------------------------
1. **不碰模型。** 这个模块必须能在只有 numpy 的机器上跑，这样 G-B（smoke
   一致性）出错时能先把"是不是 config 读错了"排除掉。
2. **校验给出可执行的清单，不是一句 "invalid config"。** 各 owner 拿到的是
   "缺哪个文件、差几条数据、哪个字段拼错了"。
3. **合并是浅 + 白名单的。** 只允许子 config 覆盖 `overrides` 里列出的路径，
   防止某个人悄悄改掉 `alpha_basis` 把全组口径改坏。

用法
------------------------------------------------------------------
    python -m src.engine.config --config configs/A.yaml            # 打印合并结果
    python -m src.engine.config --config configs/A.yaml --check    # 只做文件/形状校验
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml

# 允许被 overrides 覆盖的路径。**冻结项不在其中**——想改必须先改 contract。
OVERRIDABLE = {
    "grid.alphas",
    "grid.layers_sparse",
    "grid.layers_dense",
    "grid.sources",
    "grid.rulers_dense",
    "grid.rulers_sparse",
    "grid.positions",
    "null_control.n_random",
    "ruler.fullgen.max_new_tokens",
    "ruler.fullgen.temperature",
    "ruler.fullgen.batch_size",
    "injection.positions",
}

# 冻结项：出现在 overrides 里就直接报错，不是警告。
FROZEN_PREFIXES = (
    "injection.alpha_basis",
    "injection.semantics",
    "model",
    "model_revision",
    "dtype",
    "ruler.kl_direction",
    "criterion",
    "split",
    "constraints",
    "output",
)

FAMILIES = ("lexical", "disposition", "knowledge", "format", "algorithmic")
POOLS = ("prompt_last", "response_last", "cot_last", "cot_mean")
RULERS = ("ans_given_trace", "trace_kl", "full_gen")
JUDGE_TYPES = ("llm", "regex", "classifier")


# ----------------------------------------------------------------------
# 错误收集
# ----------------------------------------------------------------------
@dataclass
class Problem:
    where: str
    message: str
    severity: str = "error"  # error | warn

    def __str__(self) -> str:
        mark = "✗" if self.severity == "error" else "⚠"
        return f"  {mark} [{self.where}] {self.message}"


@dataclass
class CheckReport:
    problems: list[Problem] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def error(self, where: str, msg: str) -> None:
        self.problems.append(Problem(where, msg, "error"))

    def warn(self, where: str, msg: str) -> None:
        self.problems.append(Problem(where, msg, "warn"))

    @property
    def errors(self) -> list[Problem]:
        return [p for p in self.problems if p.severity == "error"]

    @property
    def ok(self) -> bool:
        return not self.errors

    def render(self) -> str:
        if not self.problems:
            return "  ✓ 全部检查通过"
        return "\n".join(str(p) for p in self.problems)


# ----------------------------------------------------------------------
# 读取
# ----------------------------------------------------------------------
def _deep_set(d: dict, path: str, value: Any) -> None:
    keys = path.split(".")
    cur = d
    for k in keys[:-1]:
        if k not in cur or not isinstance(cur[k], dict):
            cur[k] = {}
        cur = cur[k]
    cur[keys[-1]] = value


def _deep_get(d: dict, path: str) -> Any:
    cur: Any = d
    for k in path.split("."):
        if not isinstance(cur, dict) or k not in cur:
            raise KeyError(path)
        cur = cur[k]
    return cur


def _merge(base: dict, extra: dict) -> dict:
    """递归合并；extra 优先。列表整体替换而不是拼接——拼接会让 alphas 意外变长。"""
    out = dict(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path, root: Path | None = None) -> dict:
    """读一个 config 并沿 `defaults:` 链向上继承。

    路径解析：`defaults` 与 `contrast`/`eval` 这类相对路径都相对于**项目根**，
    而不是 config 文件所在目录。这样 `python -m ...` 在哪儿跑都一样。
    """
    p = Path(path)
    root = root or Path.cwd()
    cfg = yaml.safe_load(p.read_text(encoding="utf-8")) or {}

    inherited = cfg.pop("defaults", None)
    if inherited:
        base_path = (p.parent / inherited) if (p.parent / inherited).exists() else (root / inherited)
        if not base_path.exists():
            raise FileNotFoundError(f"defaults 文件不存在: {base_path}")
        base = load_config(base_path, root)
        cfg = _merge(base, cfg)

    overrides = cfg.get("overrides") or {}
    # 允许两种写法：
    #   overrides:
    #     grid.layers_sparse: [1,2,3]        # 扁平
    #     grid:                              # 嵌套
    #       layers_sparse: [1,2,3]
    # 嵌套写法更自然，但白名单是按叶子路径定义的，所以先展开再逐条校验。
    for key, value in _flatten(overrides):
        _check_overridable(key)
        _deep_set(cfg, key, value)
    cfg["overrides"] = overrides
    cfg["_config_path"] = str(p)
    return cfg


def _flatten(d: dict, prefix: str = "") -> list[tuple[str, Any]]:
    """把嵌套 dict 展开成 [(点路径, 叶子值)]。非 dict 视为叶子。"""
    out: list[tuple[str, Any]] = []
    for k, v in d.items():
        path = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            out.extend(_flatten(v, path))
        else:
            out.append((path, v))
    return out


def _check_overridable(key: str) -> None:
    for pref in FROZEN_PREFIXES:
        if key == pref or key.startswith(pref + "."):
            raise ValueError(
                f"overrides 里出现冻结项 {key!r}。冻结项只能通过 contract.md §9 的"
                f"变更流程修改，不是在 config 里覆盖。"
            )
    if key not in OVERRIDABLE:
        raise ValueError(
            f"overrides 里的 {key!r} 不在白名单中。允许覆盖的路径：\n    "
            + "\n    ".join(sorted(OVERRIDABLE))
        )


# ----------------------------------------------------------------------
# 校验
# ----------------------------------------------------------------------
def check_config(cfg: dict, root: Path | None = None, *, check_files: bool = True) -> CheckReport:
    """校验结构 + 文件存在 + 数据量下限。不碰模型。"""
    root = root or Path.cwd()
    rep = CheckReport()

    # --- 顶层 ---
    for key in ("dataset", "owner", "model", "model_revision", "behaviors"):
        if key not in cfg:
            rep.error("top", f"缺少必填字段 {key!r}")
    if cfg.get("model_revision") in (None, "", "PIN_ME"):
        rep.error(
            "model_revision",
            "未 pin 成具体 commit hash（contract F-02）。`main` 会让两次实验用的权重可能不同",
        )

    # --- 冻结口径的形状检查 ---
    inj = cfg.get("injection", {})
    if inj.get("semantics") != "add":
        rep.error(
            "injection.semantics",
            f"必须是 'add'，收到 {inj.get('semantics')!r}。'replace' 会让下游不响应，mediated 恒为 0",
        )
    if inj.get("alpha_basis") != "layer_rms":
        rep.error(
            "injection.alpha_basis",
            f"必须是 'layer_rms'（contract F-04），收到 {inj.get('alpha_basis')!r}",
        )
    ru = cfg.get("ruler", {})
    if ru.get("kl_direction") != "base_steered":
        rep.error("ruler.kl_direction", "必须是 'base_steered'（contract F-18）")

    # --- grid ---
    grid = cfg.get("grid", {})
    alphas = grid.get("alphas") or []
    if not alphas:
        rep.error("grid.alphas", "为空")
    elif any(a <= 0 for a in alphas):
        rep.error("grid.alphas", f"必须全为正数，收到 {alphas}")
    elif alphas != sorted(alphas):
        rep.warn("grid.alphas", "未升序，alpha 曲线拟合会按此顺序，建议排序")

    dense = grid.get("layers_dense") or []
    sparse = grid.get("layers_sparse") or []
    if not dense:
        rep.error("grid.layers_dense", "为空")
    if not sparse:
        rep.error("grid.layers_sparse", "为空")
    if sparse and dense and not set(sparse).issubset(set(dense)):
        rep.error("grid.layers_sparse", f"含 dense 网格里没有的层: {sorted(set(sparse) - set(dense))}")
    if len(sparse) < 5:
        rep.warn("grid.layers_sparse", f"只有 {len(sparse)} 层，层曲线画不出来")

    for key in ("rulers_dense", "rulers_sparse"):
        bad = [r for r in (grid.get(key) or []) if r not in RULERS]
        if bad:
            rep.error(f"grid.{key}", f"未知尺子 {bad}，合法值 {list(RULERS)}")
    if "full_gen" in (grid.get("rulers_dense") or []):
        rep.warn(
            "grid.rulers_dense",
            "稠密网格里放了 full_gen。28 层 × 4 个数据集的全网格自由生成约 264 GPU·h，"
            "确认这是有意的",
        )

    # --- null ---
    nc = cfg.get("null_control", {})
    n_rand = nc.get("n_random", 0)
    if n_rand < 20:
        rep.error(
            "null_control.n_random",
            f"必须 ≥20（contract F-10），收到 {n_rand}。n=5 的 σ 估计不稳，pilot 已踩过",
        )

    # --- behaviors ---
    behaviors = cfg.get("behaviors") or []
    if not behaviors:
        rep.error("behaviors", "为空")
    names: set[str] = set()
    fam_count: dict[str, int] = {}
    for i, b in enumerate(behaviors):
        where = f"behaviors[{i}]"
        name = b.get("name")
        if not name:
            rep.error(where, "缺少 name")
            continue
        if name in names:
            rep.error(where, f"name 重复: {name!r}")
        names.add(name)
        if not name.replace("_", "").isalnum() or name != name.lower():
            rep.error(where, f"name 必须是 ascii 小写下划线: {name!r}")

        fam = b.get("family")
        if fam not in FAMILIES:
            rep.error(where, f"family={fam!r} 不合法，合法值 {list(FAMILIES)}")
        else:
            fam_count[fam] = fam_count.get(fam, 0) + 1

        pool = b.get("pool")
        if pool not in POOLS:
            rep.error(where, f"pool={pool!r} 不合法，合法值 {list(POOLS)}")
        if pool == "cot_last":
            rep.warn(
                where,
                "用了 cot_last。pilot 实测缺 'Final Answer:' 标记率 88%，"
                "该位置可能不可靠（contract D-2）。先用 G-C2 验边界",
            )

        judge = b.get("judge") or {}
        if judge.get("type") not in JUDGE_TYPES:
            rep.error(where, f"judge.type={judge.get('type')!r} 不合法")
        if not judge.get("rubric"):
            rep.error(where, "judge.rubric 为空")
        if not judge.get("labels"):
            rep.error(where, "judge.labels 为空")

        # full_gen 判分器语义（contract §11）。judge 是行为定义的一部分，
        # 数据方在 config 里声明怎么判；引擎只负责按类型构造判分器。
        jtype = judge.get("type")
        jmode = (judge.get("mode") or "").lower()
        if jtype == "regex" and jmode == "reference_choice":
            # C 包的判分语义是"终答是否等于 gold"，与词表无关：
            # 它需要 reference_field（去 eval 行里取哪个字段当 gold），不需要 rules。
            if not judge.get("reference_field"):
                rep.error(
                    where,
                    "regex + mode=reference_choice 需要 reference_field"
                    "（指 eval.jsonl 里哪个字段是 gold，例如 \"gold\"）",
                )
        elif jtype == "regex":
            rules = judge.get("rules") or {}
            has_word = rules.get("positive") or rules.get("negative")
            has_len = rules.get("min_length") is not None or rules.get("max_length") is not None
            if not (has_word or has_len):
                rep.error(
                    where,
                    "regex judge 需要 rules（positive/negative 词表，或 min_length/"
                    "max_length 长度阈值，至少一项），否则判分器对任何文本都返回"
                    "中性，full_gen 无法区分条件。例：rules: {positive: [\"！\"]}",
                )
        elif jtype == "llm":
            if not judge.get("model"):
                rep.warn(
                    where,
                    "llm judge 未指定 model。当前阶段 llm judge 尚未实现，"
                    "full_gen 会用 regex 占位跑通管线；数据方细化时需提供判分模型。",
                )
        elif jtype == "classifier":
            rep.warn(where, "classifier judge 尚未实现（数据方提供分类器后再接入）。")

        if len(b.get("placebo_templates") or []) < 2:
            rep.error(where, "placebo_templates 少于 2 条（contract §3）")

        if not check_files:
            continue
        for key, min_n in (("contrast", 50), ("eval", 100), ("judge.calibration", 50)):
            rel = judge.get("calibration") if key == "judge.calibration" else b.get(key)
            if not rel:
                rep.error(where, f"缺少 {key}")
                continue
            p = (root / rel).resolve()
            if not p.exists():
                rep.error(where, f"{key} 文件不存在: {rel}")
                continue
            n = _count_jsonl(p)
            if n is None:
                rep.error(where, f"{key} 不是合法的 jsonl: {rel}")
            elif n < min_n:
                rep.error(where, f"{key} 只有 {n} 条，下限 {min_n}: {rel}")

    # --- 数据集级下限 ---
    c = cfg.get("constraints", {})
    min_b = c.get("min_behaviors_per_dataset", 10)
    if behaviors and len(behaviors) < min_b:
        rep.error("behaviors", f"只定义了 {len(behaviors)} 个行为，下限 {min_b}")

    rep.stats = {
        "dataset": cfg.get("dataset"),
        "n_behaviors": len(behaviors),
        "families": fam_count,
        "n_layers_dense": len(dense),
        "n_layers_sparse": len(sparse),
        "n_alphas": len(alphas),
        "n_random": n_rand,
        "cells_dense": len(dense) * len(alphas) * len(grid.get("sources") or []),
        "cells_sparse_freegen": (
            len(sparse) * len(alphas) * len(grid.get("sources") or [])
            if "full_gen" in (grid.get("rulers_sparse") or [])
            else 0
        ),
    }
    return rep


def _count_jsonl(p: Path) -> int | None:
    n = 0
    bad = 0
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                json.loads(line)
            except json.JSONDecodeError:
                bad += 1
            n += 1
    if bad:
        return None
    return n


# ----------------------------------------------------------------------
# 有效维度（contract F-30 的输入之一）
# ----------------------------------------------------------------------
def effective_dim(cfg: dict) -> dict[str, float]:
    """行为的有效维度：用 family 的 one-hot 相关矩阵估参与率。

    真正的有效维度应在**行为层面的向量上**估（需要跑完全部行为）。
    这里给的是**设计层面**的上界——用来在开跑前就知道"40 个行为不等于
    40 个独立样本"。正式结果出来后用实际行为效应向量重算。
    """
    import numpy as np

    fams = [b.get("family") for b in cfg.get("behaviors") or []]
    if not fams:
        return {"n_behaviors": 0, "effective_dim": 0.0}
    cats = sorted(set(fams))
    X = np.zeros((len(fams), len(cats)))
    for i, f in enumerate(fams):
        X[i, cats.index(f)] = 1.0
    C = X.T @ X
    ev = np.linalg.eigvalsh(C)
    ev = ev[ev > 1e-12]
    participation = (ev.sum() ** 2) / (ev**2).sum()
    return {
        "n_behaviors": len(fams),
        "n_families": len(cats),
        "effective_dim": float(participation),
    }


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main(argv: Iterable[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--root", default=".")
    ap.add_argument("--check", action="store_true", help="只做校验，不打印完整 config")
    ap.add_argument("--no-files", action="store_true", help="跳过文件存在性检查")
    args = ap.parse_args(argv)

    root = Path(args.root).resolve()
    cfg = load_config(args.config, root)
    rep = check_config(cfg, root, check_files=not args.no_files)

    print("=" * 70)
    print(f"config: {args.config}")
    print("=" * 70)
    print(rep.render())
    print()
    for k, v in rep.stats.items():
        print(f"  {k:24s} {v}")
    ed = effective_dim(cfg)
    print(f"  {'effective_dim(设计上界)':24s} {ed['effective_dim']:.2f}"
          f"  (n_behaviors={ed['n_behaviors']}, n_families={ed.get('n_families')})")
    print()
    if not args.check:
        print("-" * 70)
        print(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
