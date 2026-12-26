"""metrics.parquet 的列定义、不变量与校验。

为什么要有这个东西
------------------------------------------------------------------
G-B 要求四个人在同一份数据上跑出**逐位相等**的表。逐位相等的前提是
**列集合、列顺序、列类型都固定**。一旦有人多写了一列 `notes`、有人把
`passed` 存成 1/0 有人存成 True/False，G-B 就会假失败，然后大家开始
怀疑引擎，而不是怀疑自己的 config。

第二个作用是不变量。有几种错误不会抛异常、只会产生一个"看起来正常"的表：

    · direct + flattening + mediated ≠ total   （分解公式写错，比如漏了 flattening）
    · |total| ≈ 0 却报了一个 direct_fraction  （分母趋零，比值爆炸）
    · mediated 是 NaN 但 passed=True          （P3 出现过的 NaN 传播）
    · passed=True 但 n_hook_calls=0           （hook 没挂上，pilot 的经典坑）

这些全部在这里挡掉。

用法
------------------------------------------------------------------
    from src.engine.schema import validate_table, COLUMNS
    validate_table(df)          # 抛 SchemaError 或返回 warnings
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# 列定义
# ----------------------------------------------------------------------
# (列名, dtype, required, nullable)
# required=False 的列只在外推阶段出现（需要多个 alpha 才有意义）。
COLUMNS: tuple[tuple[str, str, bool, bool], ...] = (
    # --- 标识（主键，非空） ---
    ("dataset", "string", True, False),
    ("behavior", "string", True, False),
    ("family", "string", True, False),
    ("source", "string", True, False),
    ("layer", "int64", True, False),
    ("alpha", "float64", True, False),
    ("ruler", "string", True, False),
    ("positions", "string", True, False),
    ("is_confirmatory", "bool", True, False),
    ("seed", "int64", True, False),
    # --- 效应（可空：某条件失败时整行为空，但必须显式记 error） ---
    ("e_base", "float64", True, True),
    ("e_full", "float64", True, True),
    ("e_to", "float64", True, True),
    ("e_np_to", "float64", True, True),
    ("total", "float64", True, True),
    ("direct", "float64", True, True),
    ("mediated", "float64", True, True),
    ("flattening", "float64", True, True),
    ("direct_fraction", "float64", True, True),
    ("n", "int64", True, False),
    # --- alpha→0 外推（只有 multi-alpha 阶段填） ---
    ("a0_direct", "float64", False, True),
    ("a0_mediated", "float64", False, True),
    ("a0_direct_fraction", "float64", False, True),
    ("linear_r2", "float64", False, True),
    ("in_linear_regime", "bool", False, True),
    ("n_alphas_used", "int64", False, True),
    # --- 下游变换 ---
    ("alignment", "float64", False, True),
    ("alignment_signed_scale", "float64", False, True),
    ("relative_amplification", "float64", False, True),
    ("norm_v", "float64", False, True),
    ("norm_w", "float64", False, True),
    ("transform_verdict", "string", False, True),
    # --- null 与显著性 ---
    ("null_mean", "float64", True, True),
    ("null_std", "float64", True, True),
    ("null_n", "int64", True, False),
    ("threshold_2s", "float64", True, True),
    ("p_perm", "float64", True, True),
    ("passed", "bool", True, False),
    ("exploratory", "bool", True, False),
    # --- 族级校正（可选列：只有做过 FWER 的包才有） ---
    # 这几列在 D 的交付表里存在，之前没在 schema 里声明，于是 `check table`
    # 把它判成"未声明的列"。声明在这里，注释里写清每列的口径：
    #   p_fwer                      该格点在本包所采用的族定义下校正后的 p
    #   fwer_family                 族标识（D 用的是 "D/L{layer}/a{alpha}"）
    #   fwer_family_size            该族里被合并的检验数
    #   passed_fwer                 校正后是否通过
    #   p_fwer_layer_alpha_ruler / passed_fwer_layer_alpha_ruler
    #                               换一种族定义（layer×alpha×ruler 而非
    #                               layer×alpha）重算的结果，用来检验结论对
    #                               族定义的敏感性，不作为主判据
    ("p_fwer", "float64", False, True),
    ("fwer_family", "string", False, True),
    ("fwer_family_size", "int64", False, True),
    ("passed_fwer", "bool", False, True),
    ("p_fwer_layer_alpha_ruler", "float64", False, True),
    ("passed_fwer_layer_alpha_ruler", "bool", False, True),
    # --- 诊断（必填；空值必须有一条 status 说明，见下面的专门检查） ---
    ("text_change_rate", "float64", True, False),
    # trajectory_change_rate：A 包没有保留 hidden trajectory，因此整列为空，
    # 由 trajectory_change_status 逐行写明原因。允许空，但"空且无 status"是硬错误。
    ("trajectory_change_rate", "float64", True, True),
    # parse_failure_rate / missing_marker_rate 只在解析型读数（答案位）上有定义；
    # 纯 log-prob 读数没有"解析失败"这回事，此时为空是正常的。
    ("parse_failure_rate", "float64", True, True),
    ("missing_marker_rate", "float64", True, True),
    ("n_hook_calls", "int64", True, False),
    # accuracy 只在 full_gen 下有定义；ans_given_trace / trace_kl 报的是
    # log-prob 差与 KL，不存在"准确率"。所以它可空，但空时必须能被解释。
    ("accuracy", "float64", True, True),
    ("rms_r_layer", "float64", True, False),
    ("runtime_sec", "float64", True, False),
    # --- 错误（D-7：NaN 必须伴随一条可读原因） ---
    ("error", "string", True, True),
    # --- 口径标注（可选列：A 包的导出带这些，用来标明"这个数是怎么来的"） ---
    # n_samples        这一格实际用了多少样本（与 n 的口径不同时可区分）
    # *_status         accuracy / text_change / trajectory_change / parse_failure /
    #                  missing_marker 这几列的取值口径（measured / not_applicable / …）
    # *_scope          runtime_sec 与 text_change_rate 的统计范围（cell / run）
    ("n_samples", "int64", False, True),
    ("accuracy_status", "string", False, True),
    ("text_change_scope", "string", False, True),
    ("trajectory_change_status", "string", False, True),
    ("parse_failure_status", "string", False, True),
    ("missing_marker_status", "string", False, True),
    ("runtime_scope", "string", False, True),
)

COLUMN_NAMES: tuple[str, ...] = tuple(c[0] for c in COLUMNS)
DTYPES: dict[str, str] = {c[0]: c[1] for c in COLUMNS}
REQUIRED: tuple[str, ...] = tuple(c[0] for c in COLUMNS if c[2])

# 主键：一行 = 一个条件。合并行会让 G-B 无法比较。
PRIMARY_KEY: tuple[str, ...] = (
    "dataset", "behavior", "source", "layer", "alpha", "ruler", "positions",
)

# 允许出现 NaN 的列（效应列在条件失败时可以为空，但必须有 error）
ALLOW_NAN: frozenset[str] = frozenset(
    name for name, _, _, nullable in COLUMNS if nullable
)


class SchemaError(AssertionError):
    """表结构或数值不变量被破坏。这是硬错误，不能降级成 warning。"""


@dataclass
class ValidationResult:
    warnings: list[str]
    n_rows: int

    def ok(self) -> bool:
        return True


# ----------------------------------------------------------------------
# 构造空表 / 对齐
# ----------------------------------------------------------------------
def empty_frame() -> pd.DataFrame:
    return pd.DataFrame({name: pd.Series(dtype=dt) for name, dt, _, _ in COLUMNS})


def coerce(df: pd.DataFrame, *, allow_extra: bool = False) -> pd.DataFrame:
    """按 COLUMNS 重排列、补缺列、转 dtype。

    **未声明的列默认直接报错，不静默丢弃。** 这一点很关键：coerce 是
    "写表"和"校验"的共同入口，如果它顺手把多出来的列删掉，那么校验器
    永远看不到它们，G-B 的逐位比较就会在两个列集合不同的表之间假通过。

    `allow_extra=True` 只给一种场景用：读取**别人产出的**、可能比当前
    schema 新的表来做只读分析。写表路径永远不要打开它。
    """
    if not allow_extra:
        extra = [c for c in df.columns if c not in DTYPES and not c.startswith("_")]
        if extra:
            raise SchemaError(
                f"出现了未声明的列 {extra}。加列必须改 contract §4 与 "
                f"schema.COLUMNS，否则 G-B 的逐位比较会假失败。"
            )
    out = pd.DataFrame(index=df.index)
    for name, dtype, _, nullable in COLUMNS:
        if name in df.columns:
            s = df[name]
        else:
            s = pd.Series([pd.NA] * len(df), index=df.index)
        out[name] = _cast(s, dtype)
    return out.reset_index(drop=True)


def _cast(s: pd.Series, dtype: str) -> pd.Series:
    if dtype == "string":
        return s.astype("string")
    if dtype == "bool":
        # 三态：True / False / NA。不要用 .astype(bool)，NA 会变成 False。
        return s.astype("boolean")
    if dtype.startswith("int"):
        return pd.to_numeric(s, errors="coerce").astype("Int64")
    return pd.to_numeric(s, errors="coerce").astype("float64")


def _status_filled(df: pd.DataFrame, col: str) -> pd.Series:
    """该行的 status 列有没有写东西（用来给"空值"做有原因的豁免）。"""
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    s = df[col].fillna("").astype(str).str.strip()
    return s.str.len() > 0


# ----------------------------------------------------------------------
# 校验
# ----------------------------------------------------------------------
def validate_table(    df: pd.DataFrame,
    *,
    expect_rulers: Sequence[str] | None = None,
    tolerance: float = 1e-9,
    allow_missing: Sequence[str] = (),
) -> ValidationResult:
    """校验列、类型、主键唯一性、分解不变量、NaN 纪律。

    不满足硬条件 → 抛 SchemaError（消息里点名是哪一行哪个条件）。
    软问题 → 进 warnings。
    """
    warnings: list[str] = []

    missing = [c for c in REQUIRED if c not in df.columns]
    # 允许点名豁免（`allow_missing`），但必须留下 warning：
    # A 包的交付表就是这种情况——它是早期导出的，没带四条件分解列。
    # 豁免是为了让"已知缺口"能被记录而不是让校验器报错到没人看；
    # 它不会被静默放过，每次校验都会把缺的列打印出来。
    waived = [c for c in missing if c in allow_missing]
    missing = [c for c in missing if c not in allow_missing]
    if missing:
        raise SchemaError(f"缺少必需的列: {missing}")
    if waived:
        warnings.append(
            f"按 allow_missing 豁免了缺列 {waived}；"
            f"这些列在该表里不存在，相关口径不可从本表复算。"
        )

    extra = [c for c in df.columns if c not in DTYPES and not c.startswith("_")]
    if extra:
        raise SchemaError(
            f"出现了未声明的列 {extra}。加列必须改 contract §4 与 schema.COLUMNS，"
            f"否则 G-B 的逐位比较会假失败。"
        )

    df = coerce(df)

    # --- 主键唯一 ---
    if len(df):
        dup = df.duplicated(subset=list(PRIMARY_KEY), keep=False)
        if dup.any():
            sample = df.loc[dup, list(PRIMARY_KEY)].head(3).to_dict("records")
            raise SchemaError(f"主键重复（{int(dup.sum())} 行）。示例: {sample}")

    # --- 标识列非空 ---
    for col in PRIMARY_KEY:
        if col in ("alpha", "layer"):
            continue
        if df[col].isna().any():
            raise SchemaError(f"{col} 有 {int(df[col].isna().sum())} 行为空")

    # --- 诊断列：hook 没生效 ---
    dead = (df["n_hook_calls"] == 0) & (df["error"].isna())
    if dead.any():
        idx = df.index[dead][:3].tolist()
        raise SchemaError(
            f"{int(dead.sum())} 行 n_hook_calls=0 却没有 error（contract F-23）。"
            f"hook 没挂上时 text_change_rate 必然是 0，这种情况不能当零结果。行: {idx}"
        )

    # --- NaN 纪律 ---
    for col in REQUIRED:
        if col in ALLOW_NAN:
            continue
        if df[col].isna().any():
            raise SchemaError(f"必填列 {col} 有 NaN")

    # 只看**表里本来就有**的效应列。被 allow_missing 豁免的列是 coerce 补出来的，
    # 它们的 NaN 不说明任何运行失败，拿它去触发 D-7 只会制造假报警。
    eff_cols = [c for c in ("e_base", "e_full", "e_to", "e_np_to") if c in df.columns]
    nan_effects = df[eff_cols].isna().any(axis=1) if eff_cols else pd.Series(False, index=df.index)
    err_documented = "error" not in waived
    if err_documented and (nan_effects & df["error"].isna()).any():
        idx = df.index[nan_effects & df["error"].isna()][:3].tolist()
        raise SchemaError(f"效应列为 NaN 但 error 为空（contract D-7）。行: {idx}")

    live = df[~nan_effects & (df["error"].isna() if "error" in df.columns else True)]

    # --- full_gen 必须有 accuracy ---
    # accuracy 对 ans_given_trace / trace_kl 没有定义（它们报 log-prob 差与 KL），
    # 所以整列可空；但 full_gen 的语义就是"自由生成 + 判定"，没有准确率
    # 说明 judge 没跑或返回了空。这条把"可空"收窄成"按尺子可空"，
    # 否则一个 full_gen 行的 accuracy 缺失会静默通过。
    if len(live):
        fg = live["ruler"] == "full_gen"
        documented = _status_filled(live, "accuracy_status")
        if (fg & live["accuracy"].isna() & ~documented).any():
            idx = live.index[fg & live["accuracy"].isna() & ~documented][:3].tolist()
            raise SchemaError(
                f"full_gen 行缺少 accuracy，且 accuracy_status 没有说明原因。行: {idx}"
            )

    # --- 诊断列为空时必须写清原因 ---
    # A 包没有保留 hidden trajectory：trajectory_change_rate 整列为空。
    # 这不是"允许缺数"，而是"缺数必须带一句可读的解释"——
    # 否则读者无法区分"没测"和"测了但为 0"。
    if len(df):
        for col, status_col in (
            ("trajectory_change_rate", "trajectory_change_status"),
            ("parse_failure_rate", "parse_failure_status"),
            ("missing_marker_rate", "missing_marker_status"),
        ):
            if col not in df.columns:
                continue
            nan = df[col].isna()
            if not nan.any():
                continue
            documented = _status_filled(df, status_col)
            if (nan & ~documented).any():
                idx = df.index[nan & ~documented][:3].tolist()
                raise SchemaError(
                    f"{col} 有 {int((nan & ~documented).sum())} 行为 NaN 且 "
                    f"{status_col} 为空：空值必须写明原因。行: {idx}"
                )
            warnings.append(
                f"{col} 有 {int(nan.sum())} 行为 NaN（原因见 {status_col}）"
            )

    # --- 分解不变量 ---
    if len(live):
        recon = live["direct"] + live["flattening"] + live["mediated"]
        diff = (recon - live["total"]).abs()
        bad = diff > tolerance * (1.0 + live["total"].abs())
        if bad.any():
            row = live.loc[bad].iloc[0]
            raise SchemaError(
                f"{int(bad.sum())} 行违反 direct + flattening + mediated = total。"
                f"示例 behavior={row['behavior']!r} L{row['layer']} a={row['alpha']}: "
                f"direct={row['direct']:.6g} + flat={row['flattening']:.6g} + "
                f"med={row['mediated']:.6g} ≠ total={row['total']:.6g}"
            )
        t_bad = ((live["total"] - (live["e_full"] - live["e_base"])).abs()
                 > tolerance * (1.0 + live["total"].abs()))
        if t_bad.any():
            raise SchemaError(f"{int(t_bad.sum())} 行 total ≠ e_full − e_base")

        # --- direct_fraction 只在分母够大时定义（F-20）---
        small = live["total"].abs() < 1e-9
        if (small & live["direct_fraction"].notna()).any():
            idx = live.index[small & live["direct_fraction"].notna()][:3].tolist()
            raise SchemaError(
                f"|total| < 1e-9 却给了 direct_fraction（contract F-20）。"
                f"比值会爆炸，应写 NaN。行: {idx}"
            )
        if (live["direct_fraction"].isna() & ~small).any():
            warnings.append(
                f"{int((live['direct_fraction'].isna() & ~small).sum())} 行 "
                f"direct_fraction 为空但分母不小——确认是有意为之"
            )

        # --- F-25：大扰动但零效应，必须报 trace_kl ---
        big_change = live["text_change_rate"] >= 0.05
        if big_change.any():
            has_kl = (live.loc[big_change, "ruler"] == "trace_kl").any()
            if not has_kl:
                warnings.append(
                    f"{int(big_change.sum())} 行 text_change_rate ≥ 5% 但没有 trace_kl 行。"
                    f"contract F-25 要求同时报 KL，否则无法区分'改了格式'与'改了推理'"
                )

    # --- passed 与 threshold 一致 ---
    has_thr = live["threshold_2s"].notna() & live["p_perm"].notna()
    if has_thr.any():
        sub = live[has_thr]
        expect = (sub["total"] > sub["threshold_2s"]) & (sub["p_perm"] < 0.05)
        mism = expect != sub["passed"].fillna(False)
        if mism.any():
            row = sub[mism].iloc[0]
            raise SchemaError(
                f"{int(mism.sum())} 行的 passed 与 (Δ > π + 2σ) ∧ (p < .05) 不一致。"
                f"示例 L{row['layer']} a={row['alpha']}: total={row['total']:.6g}, "
                f"thr={row['threshold_2s']:.6g}, p={row['p_perm']:.4g}, passed={row['passed']}"
            )

    # --- exploratory / confirmatory 互斥 ---
    if (df["exploratory"] & df["is_confirmatory"]).any():
        raise SchemaError("exploratory 与 is_confirmatory 不能同时为 True")

    # --- 尺子覆盖 ---
    if expect_rulers:
        got = set(df["ruler"].dropna().unique())
        miss = set(expect_rulers) - got
        if miss:
            warnings.append(f"缺少这些尺子的行: {sorted(miss)}")

    # --- 负 mediated 不得被裁剪（F-26）---
    if len(live) and (live["mediated"] < 0).any():
        pass  # 合法，且是要报的发现。这里只是显式说明我们没在别处裁它。

    return ValidationResult(warnings=warnings, n_rows=len(df))


# ----------------------------------------------------------------------
# 逐位比较（G-B 用）
# ----------------------------------------------------------------------
# 逐位比较时**必须排除**的列。这些列天然不确定，与"接口有没有隐含状态"无关：
#   runtime_sec  墙钟时间
# 比较器若把它们算进去，G-B 会永远失败，然后大家开始调 atol，
# 从而漏掉真正的不确定性（顺序、随机源、dtype）。
NONDETERMINISTIC: frozenset[str] = frozenset({"runtime_sec"})


def assert_bitwise_equal(a: pd.DataFrame, b: pd.DataFrame, *, atol: float = 0.0) -> None:
    """G-B：两张表在公共列上必须完全一致。

    **默认 atol=0。** 同一份 config、同一份数据、同一个 seed，
    浮点结果应当逐位相等；不相等说明有隐藏状态（顺序、dtype、随机源）。
    宁可在这里炸，也不要在合并时才发现两批数字对不上。

    例外：`NONDETERMINISTIC` 里的列（目前只有 runtime_sec）跳过——
    它们是墙钟时间，天然每次都不同。把它们算进去会让 G-B 永远失败，
    然后大家去放宽 atol，真正的不确定性反而被掩盖。
    """
    if list(a.columns) != list(b.columns):
        raise SchemaError(f"列不一致:\n  A={list(a.columns)}\n  B={list(b.columns)}")
    if len(a) != len(b):
        raise SchemaError(f"行数不一致: {len(a)} vs {len(b)}")

    a = a.sort_values(list(PRIMARY_KEY)).reset_index(drop=True)
    b = b.sort_values(list(PRIMARY_KEY)).reset_index(drop=True)
    key_a = a[list(PRIMARY_KEY)].astype(str).agg("|".join, axis=1)
    key_b = b[list(PRIMARY_KEY)].astype(str).agg("|".join, axis=1)
    if not key_a.equals(key_b):
        diff = sorted(set(key_a) ^ set(key_b))[:5]
        raise SchemaError(f"主键集合不一致，示例: {diff}")

    for col in a.columns:
        if col in PRIMARY_KEY or col in NONDETERMINISTIC:
            continue
        sa, sb = a[col], b[col]
        if pd.api.types.is_numeric_dtype(sa) and pd.api.types.is_numeric_dtype(sb):
            fa, fb = sa.astype("float64"), sb.astype("float64")
            same_nan = fa.isna() == fb.isna()
            if not same_nan.all():
                raise SchemaError(f"列 {col} 的 NaN 位置不一致")
            both = fa.notna() & fb.notna()
            if atol == 0:
                bad = both & (fa != fb)
            else:
                bad = both & ((fa - fb).abs() > atol)
            if bad.any():
                i = int(np.flatnonzero(bad.to_numpy())[0])
                raise SchemaError(
                    f"列 {col} 在第 {i} 行不一致: {fa.iloc[i]!r} vs {fb.iloc[i]!r}"
                )
        else:
            na, nb = sa.astype("string"), sb.astype("string")
            if not na.fillna("<NA>").equals(nb.fillna("<NA>")):
                raise SchemaError(f"列 {col} 不一致")


def main(argv: Iterable[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="校验一个 metrics.parquet")
    ap.add_argument("path")
    ap.add_argument("--atol", type=float, default=1e-9)
    args = ap.parse_args(argv)

    df = pd.read_parquet(args.path)
    try:
        res = validate_table(df, tolerance=args.atol)
    except SchemaError as e:
        print(f"✗ {e}")
        return 1
    print(f"✓ {res.n_rows} 行通过")
    for w in res.warnings:
        print(f"  ⚠ {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
