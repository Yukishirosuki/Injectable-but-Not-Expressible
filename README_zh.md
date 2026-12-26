# 可注入而不可表达（中文说明）

本仓库是论文 **"Injectable but Not Expressible: Where Activation Steering Takes Effect and Where It Does Not"** 的配套代码与数据。完整的英文说明见 [`README.md`](README.md)（其中多一节"仓库数据与命令行的已知差异"），这里只放中文读者最常用的信息。

仓库地址：<https://github.com/Yukishirosuki/Injectable-but-Not-Expressible>

## 一句话结论

激活引导能稳定改变注入位置的下一 token 分布，但同样的干预常常改变不了自由生成的整段输出；这两件事是两个不同的性质，不能互相推出。

## 三个读数在 7 个比较层上的通过率

| 包 | 行为数 | `kl` 位移 | `ans` 方向 | `fg` 表达 |
|---|---|---|---|---|
| A（情绪/人格，中文） | 12 | 180/252 (.714) | 156/252 (.619) | 37/252 (.147) |
| B（词汇/文体，英文） | 12 | 194/252 (.770) | 227/252 (.901) | 68/252 (.270) |
| C（美德选择题，VirtueBench V2） | 4 | n.e. | n.e. | n.e. |
| D（知识/算法） | 10 | 82/210 (.390) | 12/210 (.057) | 7/210 (.033) |

`n.e.` = 未评估：C 包没有为逐格建零分布，没有任何格点有判定，既不等于 0 也不等于失败。

## 复现全部表格（不需要 GPU）

```bash
pip install numpy pandas pyarrow pyyaml
python -m src.harness.run --self-test      # 应输出 harness self-test: PASS
python -m src.harness.golden --static      # 应输出 PASS (11/11)
python -m src.analysis.make_tables         # 生成 results/tables/*.csv 共 10 张
```

表与论文编号的对照见 [`README.md`](README.md) 的表格清单，图和论文图号的对照见 [`figures/README.md`](figures/README.md)（文件名早于图号，两者并不一致）。想检查判分器实际一致率：`python -m src.analysis.judge_calib_check --pack A C`。

## 重跑实验（需要 GPU）

```bash
# 三个读数都要在残差流上挂钩子，所以用 TransformerLens 后端
python -m src.harness.run --config configs/A.yaml --backend tl --run --out runs/A

# 不占 GPU 先检查配置
python -m src.harness.run --config configs/B.yaml --smoke --backend mock --n-pairs 4 --out runs/_smoke
```

模型为 `Qwen/Qwen2.5-1.5B-Instruct`，revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`，bf16，seed 3407。

两个后端不能互换：`tl` 支持 `hidden / rms / generate` 和钩子条件，三个读数都能跑；`hf` 只有 `hidden / rms / generate`，要求它跑 `ans`/`kl` 会在预检阶段退出并说明原因。

**仓库没有包含什么**：产出交付网格的分片调度器（38 行为 × 28 层 × 3 个强度 × 3 个读数，每格 40 个零方向）。引擎、尺子、判分器、零分布构建、schema 校验都在，`src/harness/run.py` 是单进程入口，适合小规模抽查；端到端复现全部 4,788 格需要自己重新分片，或在一张卡上跑很久。

## 目录

```
src/engine/     引导引擎：方向抽取、注入、三把尺子、判分器
src/harness/    运行调度、格点、零假设构建、schema 校验
src/analysis/   make_tables.py 与 judge_calib_check.py
configs/        四个包的 YAML 配置
data/           四个包的行为级数据（pairs / eval / judge_calib）
results/        聚合指标、C 包几何、D 包相图、生成的表格
figures/        论文用的五张图（映射见 figures/README.md）
docs/           复现指南、数据说明、主张与文件的对应表
pilot_work/     B 包 harness 需要的 pair 分组清单
```

## 已知差异（与论文口径不一致的地方，全部如实保留）

1. B 包的 `ans_given_trace` 与 `trace_kl` 在同一 (layer, α) 下 12 个行为共享同一个零分布；`full_gen` 才是逐行为的。
2. B 包的 `full_gen` 发布过两次：`B_metrics.parquet` 里是旧的（1 个通过），交付版本是 `B_full_gen_final.parquet`（68/252），仓库所有表都用后者。
3. B 包 `full_gen` 有 27 个退化零分布（`null_std = 0`），此时 z 判据无法触发、`passed` 为 False；判据一致率 251/252。
4. 族系校正的"族"在四个包里不是同一个定义（A：层×尺子；D：层×α，族大小 10/30；B：只有 `full_gen`；C：没有）。`table5_fwer.csv` 按各自文件如实报告并加 `note` 列。
5. D 包 `trace_kl` 与 `full_gen` 共用一次前向，却各记了一遍 `n_hook_calls`；去重后总计 52,517,392 次（论文 60,445,924），总时长约 128.5 h（论文 130.4 h）。
6. C 包每个 α 的 168 行不是 168 个生成格：112 行 `ans` + 28 行 `kl` + 28 行 `full_gen`。

## 已知限制

A 包每格只有 8 道题；C 包没有逐格零假设，一律记作 n.e.；B 包零分布口径不统一，z 只在行为内可比；判分器校准并不完美，`judge_calib.jsonl` 就是为了让误差可以被重新估计。这些限制论文 Limitations 一节同样写明。

## 数据来源与许可

代码 MIT；数据 CC BY 4.0。C 包来自 VirtueBench V2（commit `2f34d19`），D 包事实类题目来自 GeoNames `countryInfo.txt`，两者沿用上游条款，详见 [`docs/DATA_CARD.md`](docs/DATA_CARD.md) 与 [`DATA_LICENSE.md`](DATA_LICENSE.md)。

## 引用

见 [`CITATION.cff`](CITATION.cff)。匿名评审期间作者信息留空，接收后补齐。
