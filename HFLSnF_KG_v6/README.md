# 第六版联邦 RotatE 首批实验

把本目录整体同步到服务器，在其父目录运行。工程包含两套冻结数据、两份拓扑调度及所需代码。使用服务器现有的 CUDA 版 PyTorch 环境，并确保安装 NumPy、SciPy 和 PyYAML。预检可以在 CPU 上运行，正式训练和独立测试使用指定的 CUDA 设备。

| 场景 | 拓扑与数据 | 客户端数 | 边缘槽位 | 通信轮数 |
| --- | --- | ---: | ---: | ---: |
| `metro-fb15k237` | Metro、FB15k-237、HFLSnF | 37 | 6 | 150 |
| `open-wn18rr` | OPEN、WN18RR、HFLSnF | 18 | 4 | 150 |

两组使用种子 42、128 复数维 RotatE、逐行加权 FedAvg 和拓扑利用率 0.6 的冻结调度。本地每轮训练 3 个周期，批量大小 1024，每个正例抽取 256 个负例。Adam 每次客户端参与时初始化，学习率 `5e-4`，自对抗温度 `1.0`，边际参数 `9.0`。每轮验证，优先保存验证 MRR 最高的轮次，并列时保留较早的一轮。OPEN 的参与及分组来自第五版的受控人数重建，沿用原文件中的物理可行性标记。

本批配置集中在 `configs/rotate_hflsnf_seed42_150round/`，包含两份场景配置和一份共享训练配置 `training.yaml`。后续实验可在 `configs/` 下按批次另建子目录。

## 服务器运行

```bash
python -m HFLSnF_KG_v6.run_rotate validate
python -u -m HFLSnF_KG_v6.run_rotate train
```

预检逐组重新计算划分和 150 轮调度哈希，核对与第五版的冻结结果一致。训练依次运行 Metro 和 OPEN，开头打印场景的审计信息和结果目录。若只需单跑一组，使用对应的命令。

```bash
python -u -m HFLSnF_KG_v6.run_rotate train --case metro-fb15k237
python -u -m HFLSnF_KG_v6.run_rotate train --case open-wn18rr
```

`train` 和 `evaluate` 默认使用 PyTorch 可见的第 0 张显卡，可用 `--gpu-id 1` 等指定设备。每次训练创建新的时间戳目录。训练中断后，用单组命令重跑需要完成的场景。

两组训练完成后，对各自训练命令打印的结果目录执行一次独立测试。

```bash
python -u -m HFLSnF_KG_v6.run_rotate evaluate --result-dir "<单组结果目录>"
```

## 数据和模型口径

- 实体和关系沿用第五版全局编号。训练阶段只读取冻结编号、训练集和验证集。训练负采样使用训练真事实过滤，验证用训练与验证真事实过滤，独立测试才读取测试事实，并用三份已知事实过滤。
- FB15k-237 使用 14,541 个候选实体，全量测试共 20,466 条三元组、40,932 个头尾查询。WN18RR 使用 40,943 个候选实体，全量测试共 3,134 条三元组、6,268 个头尾查询。结果采用乐观并列规则。
- RotatE 实体用 FP32 实部及虚部表示，关系按连续参数保存，打分时投射为单位模旋转。边缘端按本地正事实行计数累加，云端统一除权重。没有贡献的行保留轮初值。[作者实现的初始化](https://github.com/DeepGraphLearning/KnowledgeGraphEmbedding/blob/master/codes/model.py#L19-L54) · [作者实现的距离函数](https://github.com/DeepGraphLearning/KnowledgeGraphEmbedding/blob/master/codes/model.py#L191-L217)
- 第五版历史成绩可以作为背景参考。若要把 MRR 的变化归因于模型，需要在相同的事实过滤协议下重跑 TransE。

## 结果文件

- `metrics.csv` 包含每轮参与者数量、训练损失、验证指标和用时。`dynamic_topology_schedule.jsonl` 记录活跃客户端、边缘组和有贡献的参数行。
- `config_snapshot.json`、`input_contract.json`、`client_partition_summary.json` 和 `topology_metadata.json` 保存训练配方、数据、分区和调度的审计信息。
- `model_best.pt` 保存最佳验证轮的模型参数、模型结构及固定编号。`summary.json` 保存完成状态、最佳轮次、验证结果和检查点哈希。
- 独立测试写入 `full_official_evaluation`，其中 `official_evaluation_summary.json` 汇总 MRR 和 Hits@1/3/10，`relation_metrics.csv` 与 `query_ranks.csv` 提供逐关系和逐查询结果。

本地可运行 `python -m HFLSnF_KG_v6.tests.test_rotate`，检查复数打分、跨相位边界聚合、过滤排名以及训练与测试隔离。
