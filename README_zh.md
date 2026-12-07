# 可注入而不可表达（中文说明）

本仓库是论文 **"Injectable but Not Expressible: Where Activation Steering Takes Effect and Where It Does Not"** 的配套代码与数据（NeurIPS 2026 workshop 投稿）。完整的英文 README 见 [`README.md`](README.md)，这里只放中文读者最常用的信息。

仓库地址：<https://github.com/Yukishirosuki/Injectable-but-Not-Expressible>

## 一句话结论

激活引导能稳定改变注入位置的下一 token 分布，但同样的干预常常改变不了自由生成的整段输出；这两件事是两个不同的性质，不能互相推出。

## 复现全部表格（不需要 GPU）

```bash
pip install numpy pandas pyarrow
python -m src.harness.run --self-test      # 引擎自检，应输出 harness self-test: PASS
python -m src.analysis.make_tables         # 生成 results/tables/*.csv
```

生成的九张表与论文表 1、条件通过率、中位 z、起点、族级显著数、D 包稀疏度、C 包几何完全一致。详细对照见 [`docs/REPRODUCE.md`](docs/REPRODUCE.md)。

## 重跑实验（需要 GPU）

```bash
python -m src.harness.run --config configs/A.yaml --backend hf --run --out runs/A
```

模型为 `Qwen/Qwen2.5-1.5B-Instruct`，revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`，bf16，seed 3407。想先不占 GPU 检查配置，可以跑 `--smoke --backend mock`。

## 目录

```
src/engine/     引导引擎：方向抽取、注入、三把尺子
src/harness/    运行调度、格点、零假设、schema 校验
src/analysis/   make_tables.py，论文所有表格由它重算
configs/        四个包的 YAML 配置
data/           四个包的行为级数据（pairs / eval / judge_calib）
results/        聚合指标、C 包几何、D 包相图、生成的表格
figures/        论文用的五张图
docs/           复现指南、数据说明、主张与文件的对应表
pilot_work/     B 包 harness 需要的 pair 分组清单
```

## 数据来源与许可

代码 MIT；数据 CC BY 4.0。C 包来自 VirtueBench V2（commit `2f34d19`），D 包事实类题目来自 GeoNames `countryInfo.txt`，两者沿用上游条款，详见 [`docs/DATA_CARD.md`](docs/DATA_CARD.md) 与 [`DATA_LICENSE.md`](DATA_LICENSE.md)。

## 已知限制

A 包每格只有 8 道题；C 包没有逐格零假设，一律记作 n.e.（既非 0 也非失败）；B 包零假设口径按行为不同，z 只在行为内可比；判官校准并不完美，`judge_calib.jsonl` 就是为了让误差可以被重新估计。这些限制在论文的 Limitations 一节中同样写明。

## 引用

见 [`CITATION.cff`](CITATION.cff)。匿名评审期间作者信息留空，接收后补齐。
