# WN18RR 三学习率九组实验

固定使用 WN18RR、OPEN 调度、种子 42、V5 图语义划分、256 维 TransE、L1 距离、客户端 Adam、逐行出现次数加权 FedAvg、每轮本地训练 3 个 epoch 和 150 轮通信。批量大小 1024、256 个负样本、损失函数、验证选模及优化器状态重置策略全部沿用原实验。

唯一训练变量是客户端学习率，`learning_rate` 和 `lr` 同步修改。按照 `2e-4`、`1e-4`、`5e-5` 顺序，每档依次运行 HFLSnF、HFLnoSnF、FLnoSnF，共九组独立训练。原始 `5e-4` 配置和前次 `2.5e-4` 配置均保留，不纳入本批次。

## 同步与运行

同步新增的 `run_open_wn18rr_lr_sweep.py`、本配置目录全部九份 YAML，以及需要复现本地检查时使用的 `tests/test_open_wn18rr_lr_sweep.py`。其余依赖复用服务器现有 V5 工程；原始 `configs/multi_topology_dataset/open_wn18rr_*_seed42.yaml` 也必须保留，用于逐字段校验训练配方。

服务器需已有 `data/wn18rr/` 下的训练、验证、测试文件，以及 `artifacts/topologies/open_varalpha0p1_reconstructed.mat`。这些数据和拓扑文件可能被版本控制忽略，不能只靠拉取代码补全；预检会核对其实际内容。若服务器尚未准备 OPEN 参与调度，沿用原入口及源 MAT 执行：

```bash
python -m HFLSnF_KG_v5.run_multi_topology_dataset prepare
```

在仓库根目录、原有 CUDA 与 FedML 环境中执行：

```bash
python -m HFLSnF_KG_v5.run_open_wn18rr_lr_sweep validate
python -m HFLSnF_KG_v5.run_open_wn18rr_lr_sweep formal9
```

预检逐档复算真实分区，检查九组固定顺序、配方差异、跨学习率的数据、初始化、分区及各方案调度身份。正式入口会自动再次预检，无 CUDA 时立即拒绝训练，禁止回退到 CPU。各组从共同随机初始化开始，不继承上一组检查点。训练依次启动独立子进程，日志保存在批次目录中。

## 结果与中断恢复

结果位于 `HFLSnF_KG_v5/results/open_wn18rr_lr_sweep_seed42/`，每组名称带学习率，批次清单位于 `batch_时间戳/batch_summary.json`。预检摘要独立保存在 `artifacts/open_wn18rr_lr_sweep/validation.json`，不覆盖历史预检。

发生失败或中断后，用实际清单路径恢复：

```bash
python -m HFLSnF_KG_v5.run_open_wn18rr_lr_sweep formal9 --resume HFLSnF_KG_v5/results/open_wn18rr_lr_sweep_seed42/batch_实际时间戳/batch_summary.json
```

恢复前核对配置、数据、分区、调度和初始化绑定；已通过组重新验收并检查检查点哈希后跳过，失败或中断组从头重跑。这里是批次恢复，不是从中断训练轮次续训。损失或验证指标出现非有限值时停止并保存失败状态。

全部完成后自动生成 `学习率对照.md` 和 `学习率对照.csv`。也可对尚未全部完成的批次单独生成报告：

```bash
python -m HFLSnF_KG_v5.run_open_wn18rr_lr_sweep report --batch HFLSnF_KG_v5/results/open_wn18rr_lr_sweep_seed42/batch_实际时间戳/batch_summary.json
```

报告包含最佳验证 MRR、峰值轮次、第 150 轮 MRR、最后 30 轮均值和峰值至末轮下降量；未完成组指标留空。各组仍只按验证集选模，不在训练期间执行完整测试。

在同一调度方案内比较学习率，避免把不同方案的训练数据量差异混入学习率结论。较低学习率可能推迟峰值，但不保证提高最佳 MRR；末轮为最佳也不等于已经收敛。本地预检及模拟测试均不代表服务器 GPU 训练结果。
