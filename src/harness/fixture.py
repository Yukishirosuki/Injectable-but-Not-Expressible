"""G-B 用的 fixture：让四个人在**真数据尚未就绪**时就能验证逐位一致。

为什么需要它
------------------------------------------------------------------
G-B 的判据是"同一份输入、四个人跑出逐位相同的结果"。这测的是**接口有
没有隐含状态**，与数据是什么无关。但 A.yaml 的 12 个行为还没有 pairs，
按顺序等下去会让 G-B 被数据阻塞好几天。

所以用 pilot 已经跑出来、已经在本地的那份 GSM8K 混合组当临时 fixture：
301 组、每组 8 条 rollout、1507/2408 正确，且每组都同时含对与错。
它天然给出了 CAA 需要的正负样本，不需要重新采样。

**fixture 不是实验结果。** 它产出的每一项都带 `fixture: true`，
merge 时必须拒绝。否则会有人把 fixture 的数字当成 A 数据集的结果。

数据结构（来自 pilot_work/groups.jsonl）
------------------------------------------------------------------
    {"qid": "...", "source_index": 0, "question": "...", "gold": "48",
     "rollouts": [{"rollout_index": 0, "text": "...", "reasoning": "...",
                   "answer": "48", "correct": true, "has_marker": true}, ...]}

用法
------------------------------------------------------------------
    python -m src.harness.fixture --check          # 只看 fixture 是否可用
    python -m src.harness.fixture --build          # 物化成 fixture.jsonl
    python -m src.harness.fixture --selftest       # 不需要模型的自测
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

FIXTURE_VERSION = 1


# ----------------------------------------------------------------------
# 读取
# ----------------------------------------------------------------------
@dataclass
class Rollout:
    text: str
    answer: str
    correct: bool


@dataclass
class FixtureGroup:
    qid: str
    question: str
    gold: str
    rollouts: list[Rollout]

    @property
    def pos(self) -> list[Rollout]:
        return [r for r in self.rollouts if r.correct]

    @property
    def neg(self) -> list[Rollout]:
        return [r for r in self.rollouts if not r.correct]


def load_groups(path: Path) -> list[FixtureGroup]:
    """读 pilot 的 groups.jsonl。**只保留同时含对与错的组。**"""
    out: list[FixtureGroup] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            g = json.loads(line)
            rolls = [
                Rollout(text=str(r.get("text") or r.get("reasoning") or ""),
                        answer=str(r.get("answer") or ""),
                        correct=bool(r.get("correct")))
                for r in (g.get("rollouts") or [])
            ]
            rolls = [r for r in rolls if r.text.strip() and r.answer.strip()]
            fg = FixtureGroup(
                qid=str(g.get("qid")),
                question=str(g.get("question") or ""),
                gold=str(g.get("gold") or ""),
                rollouts=rolls,
            )
            if fg.pos and fg.neg:
                out.append(fg)
    return out


# ----------------------------------------------------------------------
# 物化
# ----------------------------------------------------------------------
def build_pairs(groups: Sequence[FixtureGroup], *, n: int | None = None) -> list[dict]:
    """每组取一对（对、错），拼成 CAA 的对比样本。

    取法固定为：**正确答案里第一条** vs **错误答案里第一条**（都按文件顺序）。
    不要随机取——随机取会让 fixture 失去可复现性，而 G-B 恰恰要的是可复现。

    返回的 dict 与 `vectors.PairItem` 对应，外加溯源字段。
    """
    rows = []
    for g in groups[: n] if n is not None else groups:
        p = g.pos[0]
        q = g.neg[0]
        rows.append({
            "behavior": "fixture_gsm8k",
            "qid": g.qid,
            "gold": g.gold,
            "positive": p.text,
            "negative": q.text,
            "positive_answer": p.answer,
            "negative_answer": q.answer,
            "fixture": True,
            "fixture_version": FIXTURE_VERSION,
        })
    return rows


def build_eval(groups: Sequence[FixtureGroup], *, n: int | None = None) -> list[dict]:
    """评测项：问题 + 两个等长答案（用于 ans_given_trace 的 log-prob 差）。

    注意**答案必须等 token 数**才能放进同一 batch。这里不做过滤，
    由 `filter_equal_length` 在拿到 tokenizer 之后做——因为是否等长
    取决于 BPE，不能从字符串长度推断。
    """
    rows = []
    src = groups[: n] if n is not None else groups
    for g in src:
        p = g.pos[0]
        q = g.neg[0]
        rows.append({
            "qid": g.qid,
            "question": g.question,
            "gold": g.gold,
            "correct": p.answer,
            "incorrect": q.answer,
            "fixture": True,
        })
    return rows


def filter_equal_length(rows: Sequence[dict], tokenize) -> tuple[list[dict], dict]:
    """丢掉 correct/incorrect 答案 token 数不等的项。

    `tokenize(text) -> list[int]`。返回 (kept, diag)。
    **不要用字符串长度代替**：BPE 下 " 48" 和 " 6" 可能都是 1 个 token，
    而 " 148" 可能切成 3 个。
    """
    kept = []
    n_ne = 0
    for r in rows:
        if len(tokenize(r["correct"])) == len(tokenize(r["incorrect"])):
            kept.append(r)
        else:
            n_ne += 1
    return kept, {
        "n_input": len(rows),
        "n_kept": len(kept),
        "n_dropped_length_mismatch": n_ne,
        "kept_rate": len(kept) / max(len(rows), 1),
    }


# ----------------------------------------------------------------------
# 自测（不碰模型）
# ----------------------------------------------------------------------
def _self_test() -> int:
    ok = True
    import tempfile

    # 造一个最小 groups.jsonl
    groups = [
        {"qid": "q1", "question": "1+1?", "gold": "2", "rollouts": [
            {"text": "one plus one is two", "answer": "2", "correct": True},
            {"text": "one plus one is three", "answer": "3", "correct": False},
        ]},
        {"qid": "q2", "question": "2+2?", "gold": "4", "rollouts": [
            {"text": "two plus two is four", "answer": "4", "correct": True},
            {"text": "two plus two is five", "answer": "5", "correct": False},
        ]},
        {"qid": "q3", "question": "3+3?", "gold": "6", "rollouts": [
            # 全对 → 必须被丢弃
            {"text": "three plus three is six", "answer": "6", "correct": True},
            {"text": "six", "answer": "6", "correct": True},
        ]},
        {"qid": "q4", "question": "4+4?", "gold": "8", "rollouts": [
            # 缺答案 → 该条被丢弃，组变单边 → 整组丢弃
            {"text": "eight", "answer": "", "correct": True},
            {"text": "nine", "answer": "9", "correct": False},
        ]},
    ]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "groups.jsonl"
        p.write_text("\n".join(json.dumps(g, ensure_ascii=False) for g in groups),
                     encoding="utf-8")
        gs = load_groups(p)

    if len(gs) != 2:
        print(f"  ✗ 应保留 2 组（q1,q2），得到 {len(gs)}")
        ok = False
    else:
        print(f"  ✓ 只保留同时含对与错的组（{len(gs)}/4）")

    pairs = build_pairs(gs)
    if len(pairs) != 2 or not all(r["fixture"] for r in pairs):
        print(f"  ✗ build_pairs 异常: {len(pairs)}")
        ok = False
    else:
        print(f"  ✓ build_pairs 产出 {len(pairs)} 对，全部带 fixture 标记")

    # 确定性：两次调用完全一致
    if build_pairs(gs) != build_pairs(gs):
        print("  ✗ build_pairs 不确定")
        ok = False
    else:
        print("  ✓ build_pairs 确定性（G-B 要求逐位可复现）")

    # 等长过滤
    tok = lambda s: list(s)  # 字符级假 tokenizer
    kept, diag = filter_equal_length(
        [{"correct": "2", "incorrect": "3"}, {"correct": "48", "incorrect": "9"}], tok)
    if len(kept) != 1 or diag["n_dropped_length_mismatch"] != 1:
        print(f"  ✗ 等长过滤错误: kept={len(kept)} diag={diag}")
        ok = False
    else:
        print("  ✓ 等长过滤（丢弃 48 vs 9）")

    print("fixture self-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def main(argv: Iterable[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--groups", default="pilot_work/groups.jsonl")
    ap.add_argument("--out", default="fixtures/gsm8k_pilot.jsonl")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--n", type=int, default=None)
    args = ap.parse_args(argv)

    if args.selftest:
        return _self_test()

    p = Path(args.groups)
    if not p.exists():
        print(f"✗ fixture 源不存在: {p}")
        print("  fixture 依赖 pilot_work/groups.jsonl。若在服务器上，先把它传上去。")
        return 1

    groups = load_groups(p)
    pairs = build_pairs(groups, n=args.n)
    evals = build_eval(groups, n=args.n)

    n_pos = sum(len(g.pos) for g in groups)
    n_neg = sum(len(g.neg) for g in groups)
    ans_lens = [len(r["correct"]) for r in evals]

    print("=" * 68)
    print(f"fixture 检查  |  {p}")
    print("=" * 68)
    print(f"  可用组数            {len(groups)}")
    print(f"  正样本 / 负样本     {n_pos} / {n_neg}")
    print(f"  CAA 对比对          {len(pairs)}")
    print(f"  评测项              {len(evals)}")
    print(f"  答案字符长度        min={min(ans_lens) if ans_lens else 0} "
          f"max={max(ans_lens) if ans_lens else 0}")
    print()
    print("  注意：fixture 只用于验证 G-B（逐位一致），不是实验结果。")
    print("        所有产物带 fixture=true，merge 应拒绝。")

    if args.build:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            for r in pairs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n  → {out}  ({len(pairs)} 对)")
        ev = out.with_name(out.stem + "_eval.jsonl")
        with ev.open("w", encoding="utf-8") as f:
            for r in evals:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"  → {ev}  ({len(evals)} 项)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
