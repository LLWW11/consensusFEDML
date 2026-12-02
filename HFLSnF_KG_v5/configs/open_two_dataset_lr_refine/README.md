# 双数据集学习率细分十八组实验

## 实验矩阵

固定使用 seed42，按照以下顺序运行十八组独立实验：先 WN18RR，再 FB15k-237；每个数据集依次使用 `4e-4`、`3e-4`、`2.5e-4`；每档学习率依次运行 HFLSnF、HFLnoSnF、FLnoSnF。文件名中的 `2p5e-4` 表示 `2.5e-4`，配置数值为 `0.00025`。

沿用各数据集原有 OPEN 基线配置，只修改客户端 `learning_rate`、`lr` 和运行名称、结果目录。仍为 256 维 TransE、L1 距离、V5 图语义划分、客户端 Adam、逐行出现次数加权 FedAvg、每轮本地训练 3 个 epoch、150 轮通信、批量大小 1024、256 个负样本及原验证选模策略。原始配置、旧九组入口及其结果保留，不复用旧结果冒充本批次训练。

两个数据集沿用同一 OPEN 参与序列；WN18RR 使用关系名称定义语义域，FB15k-237 使用 Freebase 顶级语义域。分别复算分区，在同数据集内核对跨学习率的分区、全局编号所对应的数据文件、模型初始化和调度身份；不要求两个数据集的实体表、分区或初始化哈希相同。

## 同步服务器

同步以下内容，保持目录结构：

- 新入口：`HFLSnF_KG_v5/run_open_two_dataset_lr_refine.py`。
- 更新后的公共预检：`HFLSnF_KG_v5/multi_experiment.py`。新增显式按学习率分组的校验选项，旧入口默认行为保持不变。
- 本配置目录全部十八份 YAML。
- 可选同步新增测试：`HFLSnF_KG_v5/tests/test_open_two_dataset_lr_refine.py`。

复用现有 `run_multi_topology_dataset.py`、`selection.py`、训练代码及 `configs/multi_topology_dataset/` 中两数据集的原始六份配置。原始配置用于逐字段检验新实验是否只改变学习率及输出身份。

服务器需已有 `HFLSnF_KG_v5/data/wn18rr/` 和 `HFLSnF_KG_v5/data/FB15k-237/` 各自的 `train.txt`、`valid.txt`、`test.txt`，以及 `HFLSnF_KG_v5/artifacts/topologies/open_varalpha0p1_reconstructed.mat`。数据及 MAT 可能被版本控制忽略，需单独保留。若还没有重建 OPEN 调度，沿用原源 MAT 和入口执行：

```bash
python -m HFLSnF_KG_v5.run_multi_topology_dataset prepare
```

## 运行与恢复

在仓库根目录、原有 CUDA 与 FedML 环境中执行：

```bash
python -m HFLSnF_KG_v5.run_open_two_dataset_lr_refine validate
python -m HFLSnF_KG_v5.run_open_two_dataset_lr_refine formal18
```

预检仅计算两个数据集各一次分区，核对十八组配方及共同输入；摘要保存到 `HFLSnF_KG_v5/artifacts/open_two_dataset_lr_refine/validation.json`。正式入口再次预检，并检查 CUDA，禁止 CPU 回退。每组从 seed42 对应的共同初始化独立训练，不继承上一组模型。

结果统一保存在 `HFLSnF_KG_v5/results/open_two_dataset_lr_refine_seed42/`，每组名称区分数据集、方案和学习率；批次清单位于 `batch_时间戳/batch_summary.json`。各组在独立子进程中顺序运行，损失或验证指标非有限时停止并保存失败状态。

失败或中断后，使用实际批次路径恢复：

```bash
python -m HFLSnF_KG_v5.run_open_two_dataset_lr_refine formal18 --resume HFLSnF_KG_v5/results/open_two_dataset_lr_refine_seed42/batch_实际时间戳/batch_summary.json
```

恢复时重新核对配置、数据、分区、初始化、调度和已完成检查点。验收通过的组跳过；失败或中断的组从头重跑，不是从中断轮次续训。两数据集均仅使用 seed42，不自动扩展其他种子。

## 报告口径

十八组完成后自动在批次目录生成 `双数据集学习率对照.md` 与 `双数据集学习率对照.csv`。可随时对部分完成的批次生成报告，未完成项留空：

```bash
python -m HFLSnF_KG_v5.run_open_two_dataset_lr_refine report --batch HFLSnF_KG_v5/results/open_two_dataset_lr_refine_seed42/batch_实际时间戳/batch_summary.json
```

报告按数据集分别列出最佳验证 MRR、最佳轮次、第 150 轮 MRR、最后 30 轮均值和峰值至末轮下降量。仍按验证集选模，训练期间不执行完整测试。不跨数据集合并 MRR，不将单一种子结果解释为跨种子稳定性；同一方案内比较学习率，不将不同方案的累计训练数据量差异归因于学习率。OPEN 调度仍为统计人数重建的合成参与序列，不作为实际网络物理可行性证据。
