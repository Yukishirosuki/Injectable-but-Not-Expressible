"""正式实验引擎。

分层原则
------------------------------------------------------------------
    engine/config.py      纯数据：读 yaml、合并、校验。不碰模型。
    engine/schema.py      纯数据：parquet 列定义与校验。不碰模型。
    engine/null_table.py  纯数据 + 一次抽样：随机方向 null 的建表与查询。
    engine/backends.py    唯一接触模型的层。TL / HF / Mock 三种实现同一接口。
    engine/decompose.py   纯计算：给定各条件的 logits → 路径分解。
    engine/align.py       G-A：TL 与 HF 的层对齐探测。
    engine/vectors.py     从对比对的激活缓存构造 CAA 向量。

**除 backends.py 与 align.py 外，其余模块都可在没有模型的情况下单测。**
这是有意的：本项目最容易出错的是口径（alpha、分母、NaN、列名），
而不是数值，而口径错误不需要 GPU 就能测出来。
"""

__all__ = [
    "config",
    "schema",
    "null_table",
    "decompose",
    "backends",
    "align",
    "vectors",
]
