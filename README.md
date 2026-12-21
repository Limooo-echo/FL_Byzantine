# 异质联邦学习中的拜占庭鲁棒聚合

[结果与六张图](results/final/README.md) · [实验均值](results/final/tables/summary.csv) · [配对比较](results/final/tables/paired.csv)

客户端提交更新 $V_t$。服务器执行 $w_{t+1}=w_t+\eta_s\mathcal A(\mathcal P(V_t))$，其中 $\mathcal P=\mathcal B\circ\mathcal N$。攻击在客户端上传时发生。服务端没有恶意身份标签。

| 维度 | 实现 | 选项 |
|---|---|---|
| 上传 | [attacks.py](src/attacks.py) | 无攻击、Sign Flip、Copy Norm、ALIE、Min-Max |
| 步数归一化 | [preprocessing.py](src/preprocessing.py) | Raw、Standard、Capped |
| 随机分桶 | [preprocessing.py](src/preprocessing.py) | 不分桶或每轮随机两人一桶，仅对 Median、Krum 测试 |
| 聚合 | [aggregators.py](src/aggregators.py) | Mean、Median、Krum、Bulyan、Norm Clipping、Centered Clipping |
| 全局更新 | [server.py](src/server.py) | 服务器步长 1，中心裁剪跨轮保留中心 |

## 快速开始

GitHub 仓库提供训练代码、测试、结果表和六张 PNG 图。查看[实验报告](results/final/README.md)或运行测试无需下载数据，也不需要 GPU。以下命令在仓库根目录运行，使用 Python 3.10 或更高版本。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
```

### 单次复跑

下面的命令下载并校验 Fashion-MNIST，然后按验证组参数训练 100 轮。示例使用 CPU，有可用的 CUDA 环境时可改为 `--device cuda`。每次复跑请指定新的 JSON 文件名。

```bash
python -m scripts.prepare_data --data-dir data
python run_experiments.py --normalization standard --bucket-size 1 --aggregator centered_clipping --attack min_max --seed 45 --data-dir data --device cpu --out experiments/replay.json
```

### 从三批原始记录重建报告

这一步需要另备本地离线包，包含三批共 1,367 次训练的逐轮记录和数据集。它们不随 Git 分发。绘图还需要中文字体，如微软雅黑或 Noto Sans CJK SC。假设离线包与仓库同级，运行

```bash
python -m reporting --root ../FL_Byzantine_Offline/archive
```

离线包内从 `code/` 运行时改用 `python -m reporting --root ../archive`。传入 `--out` 可写到独立目录。命令先核验三批记录的清单、文件校验值、数据与训练历史，再核对跨批配对和预定配置覆盖，最后重建 CSV 及 PNG、PDF。无需 GPU。说明文字针对本次归档，替换数据后需重新解释。

## 代码与复现

- [design.py](reporting/design.py) 定义研究范围与对照组合，离线索引共用筛选条件。
- [analysis.py](reporting/analysis.py) 从 JSON 计算逐种子测量、同种子差值和区间。
- [figures.py](reporting/figures.py) 使用 Matplotlib 生成静态图。
- [fl_trainer.py](src/fl_trainer.py) 管理客户端训练与逐轮评估。[diagnostics.py](src/diagnostics.py) 只在聚合后使用真实身份统计入选等指标。

[实验配置](src/config.py) 保留历史字段。三个历史批次的清单构建程序为 `scripts/build_manifest.py`、`scripts/build_followup.py` 和 `scripts/build_strong_attacks.py`。它们按原设计保留历史对照。中期阶段的命令迁至 `python -m scripts.legacy.midterm`，原两批分析仅供复现。严格复核历史训练代码请用离线包的 `deployed/` 快照。

`scripts/sync_archive.py` 要求通过 `--remote` 指定服务器上的批次目录，远端解释器默认使用 `python3`。原始记录、密钥、主机配置、复跑输出和绘图用 PDF 均留在本地。
