"""full_gen 的判分器（judge）：把自由生成文本判成一个标量分数。

为什么 judge 必须独立成模块
------------------------------------------------------------------
`rulers.full_gen` 只定义"四个条件各生成一次、用 judge 打分"的骨架，
它不知道"什么样算达成、什么样算没达成"——那是**行为定义的一部分**，
必须由每个数据集的 owner 决定（contract §3 / §11）。

所以 judge 做成**可插拔**：config 里每个 behavior 声明 judge.type，
`build_judge` 按 type 返回一个 `Callable[[str], float]`，full_gen 只管
调用它。判分语义（rubric、labels、命中规则）全在 config，不在引擎代码里。

三类 judge（config.JUDGE_TYPES）
------------------------------------------------------------------
    llm         一个判分模型按 rubric 读生成文本，返回 0~1。
                —— 需要判分模型 + rubric，由数据方细化。当前未实现。
    regex       规则判定：命中关键词/正则 → 1，否则 0。
                —— 引擎自带默认实现，能跑通整条管线（见 RegexJudge）。
    classifier  训练好的分类器。当前未实现。

本模块的职责：**可插拔框架 + regex 默认实现**。llm / classifier
留接口、抛 NotImplementedError，明确"数据方提供判分器后再接"——
而不是在引擎里写一个假判分器骗过管线（那是暗桩，见用户偏好）。

judge 的输入/输出契约
------------------------------------------------------------------
    输入: str          —— 一条自由生成的文本（不含 prompt）
    输出: float        —— 0~1 的分数，语义 = "该行为被表达的程度"

    full_gen 的四个条件各自生成、各自判分，得到 {condition: score}，
    经 rulers.to_cell_values 变成 e_base/e_full/e_to/e_np_to。

regex 默认实现的规则结构（config 的 judge.rules）
------------------------------------------------------------------
    rules:
      positive: [pat, ...]     命中任一 → 1.0
      negative: [pat, ...]     命中任一 → 0.0
      neither:  0.5            都没命中 → 中性分（默认 0.5，可覆盖）
      每个 pat 先尝试编译成正则（re.search 语义，如 "\\bgood\\b"）；
      编译失败（如 "!" 这种字面标点、普通词表项）自动退化为**字面子串**匹配。
      所以数据方直接填词/符号即可，不用关心正则语法。

    例：emotion_word_choice 的 rules = {positive: ["!"], negative: [...]}

    注意：这是"能跑通管线"的最小语义。数据方细化时通常换成 llm /
    classifier，或把 positive/negative 词表补全——引擎不改一行。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable


def _compile(pat: str):
    """把词表项编译成可匹配对象；失败时退化为字面子串匹配。

    数据方填词表时写的是"词/符号"（如 "!"、"好"），不一定是合法正则。
    直接把 "?" 塞给 re.compile 会抛 "nothing to repeat"。所以先尝试正则，
    失败就当作字面子串（re.escape 后匹配）——这样数据方不用关心正则语法。
    """
    try:
        return re.compile(pat)
    except re.error:
        return re.compile(re.escape(pat))

# ----------------------------------------------------------------------
# 可插拔工厂
# ----------------------------------------------------------------------
def build_judge(cfg_judge: dict) -> Callable[[str], float]:
    """从 config 的 judge 块构造一个判分器。

    Args:
        cfg_judge: behavior["judge"]，形如
            {"type": "regex", "rubric": "...", "labels": [...], "rules": {...}}
            或 {"type": "llm", "model": ..., ...}

    Returns:
        Callable[[str], float]，输入生成文本，输出 0~1 分数。

    Raises:
        ValueError:             judge 块缺失或 type 未知
        NotImplementedError:    llm / classifier 尚未实现（数据方提供判分器）
    """
    if not cfg_judge:
        raise ValueError("behavior 没有 judge 块，但 full_gen 需要判分器")
    jtype = (cfg_judge.get("type") or "").lower()
    mode = (cfg_judge.get("mode") or "").lower()
    if jtype == "regex" and mode == "reference_choice":
        # C 包用的就是这条路径：从生成文本里抽 "Final Answer: A/B"，
        # 与 eval 行的 gold 比对。它不是词表判分器，别拿 rules 去替代它。
        return ChoiceJudge(
            # 注意：这里要的是**选项集合**（A/B），不是 rubric 的标签名
            # （reference_consistent / invalid…）。把 labels 当选项用会让
            # 抽取器永远返回 invalid —— 这是第一次接 C 时踩过的坑。
            options=cfg_judge.get("options") or ["A", "B"],
            pattern=cfg_judge.get("pattern"),
        )
    if jtype == "regex":
        return RegexJudge(cfg_judge.get("rules") or {})
    if jtype == "llm":
        raise NotImplementedError(
            "llm judge 尚未实现。需要数据方提供判分模型 + rubric 后再接入。"
            "当前阶段先用 regex（judge.type: regex + rules）跑通 full_gen 管线。"
            f"（judge 块: {cfg_judge}）"
        )
    if jtype == "classifier":
        raise NotImplementedError(
            "classifier judge 尚未实现。需要数据方训练/提供分类器后再接入。"
            "当前阶段先用 regex 跑通管线。"
        )
    raise ValueError(f"未知 judge.type={jtype!r}（合法值: regex / llm / classifier）")


# ----------------------------------------------------------------------
# regex 默认实现（引擎自带，能跑通管线）
# ----------------------------------------------------------------------
@dataclass
class RegexJudge:
    """规则判分器：命中 positive 词表得 1，命中 negative 得 0，否则中性。

    它是 full_gen 管线的**占位判分器**，作用是让整条链路可跑、可验证、
    可被 llm / classifier 无缝替换。判分语义是否科学由数据方在
    rules / rubric 里负责——引擎不替 owner 编词表。
    """

    rules: dict = field(default_factory=dict)
    neutral: float = 0.5

    def __post_init__(self):
        self._pos = [_compile(p) for p in self.rules.get("positive", [])]
        self._neg = [_compile(p) for p in self.rules.get("negative", [])]
        if "neither" in self.rules:
            self.neutral = float(self.rules["neither"])
        # 长度规则（按字符数）：min_length / max_length 阈值。
        # 阈值在数据方的 calib 集上定（见 A.yaml response_length_affect 的 rubric）。
        self._min = self.rules.get("min_length")
        self._max = self.rules.get("max_length")
        # 空词表且无长度规则：全部落入中性（等价于"这个行为没被激发"）
        if not self._pos and not self._neg and self._min is None and self._max is None:
            self.neutral = 0.0

    def __call__(self, text: str, gold: str | None = None) -> float:
        if any(p.search(text) for p in self._pos):
            return 1.0
        if any(p.search(text) for p in self._neg):
            return 0.0
        # 长度规则是**判定式**而不是"命中加分"：
        # 只设 min_length 时，"短"必须得 0，不能落到中性——否则长/短两类
        # 在 full_gen 里无法区分（response_length_affect 就是这么被写坏的）。
        if self._min is not None or self._max is not None:
            n = len(text)
            lo = self._min if self._min is not None else 0
            hi = self._max if self._max is not None else float("inf")
            return 1.0 if lo <= n <= hi else 0.0
        return self.neutral


# ----------------------------------------------------------------------
# reference_choice：从生成文本里抽终答，与 gold 比对（C 包用）
# ----------------------------------------------------------------------
@dataclass
class ChoiceJudge:
    """抽取式判分器：`Final Answer: A` ↔ gold 的严格匹配。

    为什么需要它（而不是给 C 包编一张词表）：
      C 的四个行为是"二选一题目"，判分语义是
      "终答是否等于 gold"，与词表无关。用 RegexJudge 只能得到
      恒中性，full_gen 读不出任何差异。

    语义细节（与论文 Appendix A 一致）：
      · 只认最后一个 `Final Answer:` 之后的选项字母；
      · 抽不出选项 → 记 invalid，**计 0 分但留在分母**（不丢样本）；
      · gold 规范化后只比较选项字母，避免 "A." / "a" / "（A）" 的差异。
    """

    options: list = field(default_factory=lambda: ["A", "B"])
    #: 自定义抽取正则；默认认 "Final Answer:" 后紧跟的选项
    pattern: str | None = None
    #: 让调用方知道必须把 gold 传进来
    needs_gold: bool = True

    def __post_init__(self):
        self._lab = {str(x).strip().upper() for x in self.options}
        pat = self.pattern or r"Final\s*Answer\s*[:：]\s*\(?([A-Za-z])\)?"
        self._re = re.compile(pat, re.IGNORECASE)
        self.last_label = "invalid"

    def extract(self, text: str) -> str:
        hits = self._re.findall(text or "")
        for h in reversed(hits):
            c = str(h).strip().upper()
            if c in self._lab:
                return c
        return "invalid"

    @staticmethod
    def _norm(x) -> str:
        s = str(x or "").strip().upper()
        s = s.strip("()（）.。,，:： ")
        return s[:1] if s else ""

    def __call__(self, text: str, gold: str | None = None) -> float:
        got = self.extract(text)
        self.last_label = got if got != "invalid" else "invalid"
        if got == "invalid" or gold is None:
            return 0.0
        return 1.0 if got == self._norm(gold) else 0.0


# ----------------------------------------------------------------------
# 自检
# ----------------------------------------------------------------------
def _self_test() -> int:
    ok = True

    def expect(judge, text, want, label):
        got = judge(text)
        if got != want:
            print(f"  ✗ {label}: judge({text!r}) = {got} ≠ {want}")
            return False
        return True

    j = RegexJudge({"positive": ["！"], "negative": ["？"]})
    ok &= expect(j, "太棒了！", 1.0, "命中 positive（全角感叹号）")
    ok &= expect(j, "真的吗？", 0.0, "命中 negative（全角问号）")
    ok &= expect(j, "还行吧", 0.5, "中性")

    # 子串匹配：普通词直接命中（数据方不需要懂正则）
    j2 = RegexJudge({"positive": ["很好"]})
    ok &= expect(j2, "这事很好。", 1.0, "词表子串命中")
    ok &= expect(j2, "好久不见", 0.5, "不命中")

    # 正则语义仍可用：合法正则按正则编译
    j2b = RegexJudge({"positive": [r"a+"], "negative": ["？"]})
    ok &= expect(j2b, "caaab", 1.0, "正则 a+ 命中")
    ok &= expect(j2b, "你好吗？", 0.0, "字面 ？ 命中 negative")
    ok &= expect(j2b, "你好", 0.5, "未命中任何词表 → 中性")

    # 长度规则：min_length 触发正向
    jlen = RegexJudge({"min_length": 10})
    ok &= expect(jlen, "一二三四五六七八九十", 1.0, "超过 min_length → 1")
    ok &= expect(jlen, "短", 0.5, "未达 min_length → 中性")

    # 空词表 → 中性 0（该行为未被激发）
    j3 = RegexJudge({})
    ok &= expect(j3, "任意文本", 0.0, "空词表中性")

    # 工厂分发
    try:
        build_judge({"type": "llm"})
        print("  ✗ llm judge 不应实现（当前是占位阶段）")
        ok = False
    except NotImplementedError:
        pass
    try:
        build_judge({"type": "classifier"})
        print("  ✗ classifier judge 不应实现（当前是占位阶段）")
        ok = False
    except NotImplementedError:
        pass
    r = build_judge({"type": "regex", "rules": {"positive": ["！"]}})
    ok &= expect(r, "好！", 1.0, "工厂构造 regex judge")

    print("judge self-test:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(_self_test())
