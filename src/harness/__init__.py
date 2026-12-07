"""执行器与验收工具。

    run.py         跑实验 / 列格点 / 自检 / 探层（F-09b）
    check.py       校验 config、产物表、覆盖率
    golden.py      回归测试（static 不需模型；pivot 需模型）
    null_build.py  随机方向 null 表构建（需模型，但可在 mock 上自测）
"""

__all__ = ["run", "check", "golden", "null_build"]
