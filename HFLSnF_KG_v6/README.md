# 第六版联邦 RotatE 实验

把本目录整体同步到服务器，在其父目录运行。工程包含各批次所需的冻结数据、拓扑调度及代码。使用服务器现有的 CUDA 版 PyTorch 环境，并确保安装 NumPy、SciPy 和 PyYAML。预检可以在 CPU 上运行，正式训练和独立测试使用指定的 CUDA 设备。

| 场景 | 拓扑与数据 | 客户端数 | 边缘槽位 | 通信轮数 |
| --- | --- | ---: | ---: | ---: |
| `metro-fb15k237` | Metro、FB15k-237、HFLSnF | 37 | 6 | 150 |
| `open-wn18rr` | OPEN、WN18RR、HFLSnF | 18 | 4 | 150 |

两组使用种子 42、128 复数维 RotatE、逐行加权 FedAvg 和拓扑利用率 0.6 的冻结调度。本地每轮训练 3 个周期，批量大小 1024，每个正例抽取 256 个负例。Adam 每次客户端参与时初始化，学习率 `5e-4`，自对抗温度 `1.0`，边际参数 `9.0`。每轮验证，优先保存验证 MRR 最高的轮次，并列时保留较早的一轮。OPEN 的参与及分组来自第五版的受控人数重建，沿用原文件中的物理可行性标记。

本批配置集中在 `configs/rotate_hflsnf_seed42_150round/`，包含两份场景配置和一份共享训练配置 `training.yaml`。后续实验可在 `configs/` 下按批次另建子目录。

## 256 复数维六组实验

配置在 `configs/rotate_dim256_neg256_seed42_150round/`。Metro + FB15k-237 和 OPEN + WN18RR 各运行 HFLSnF、HFLnoSnF、FLnoSnF，先跑 Metro，再跑 OPEN。每个场景均沿用第五版对应方法的 150 轮调度和数据划分。两种分层方法按边缘分组累加，FLnoSnF 在云端直接合并。两组的三个方法各自共享同一划分。

共享训练配方从 128 改为 256 复数维，继续使用种子 42、每个正例 256 个负例、150 个通信轮、每轮 3 个本地周期及原学习率和过滤协议。下列命令均从工程父目录执行。

```bash
python -m HFLSnF_KG_v6.run_rotate validate --suite dim256_neg256
python -u -m HFLSnF_KG_v6.run_rotate train --suite dim256_neg256
```

终端会打印批次目录，路径形如 `HFLSnF_KG_v6/results/dim256_neg256/batch_YYYYMMDD_HHMMSS_ffffff/`。中断后把该目录传给恢复命令。

```bash
python -u -m HFLSnF_KG_v6.run_rotate train --resume "<批次目录>"
```

恢复时会核对原批次清单，跳过已完成且检查点完整的场景。每完成一轮，`model_latest.pt` 原子保存最近的全局模型、最佳验证模型和逐轮记录。恢复从下一未提交轮开始，重建指标与调度日志。全部轮次完成后生成 `model_best.pt` 和 `summary.json`。同一批次允许一个写入进程。

全部训练完成后，可对批次内每组最佳模型执行独立全量测试。

```bash
python -u -m HFLSnF_KG_v6.run_rotate evaluate --batch-dir "<批次目录>"
```

## Metro 与 WN18RR 三方法对照

`metro_wn18rr` 批次依次运行 HFLSnF、HFLnoSnF 和 FLnoSnF，每组 150 轮。沿用 256 复数维 RotatE、`gamma=9`、种子 42、每个正例 256 个自对抗负例和其余训练配方。三组分别回放原 Metro 调度，共用按关系名和头实体划分的 37 个 WN18RR 客户端分区。

```bash
python -u -m HFLSnF_KG_v6.run_rotate train --suite metro_wn18rr
```

结果写入 `results/metro_wn18rr/`。使用终端打印的批次目录执行 `train --resume` 或 `evaluate --batch-dir`。

### Metro + WN18RR 的 METIS 对照

`metro_wn18rr_metis` 与原 `metro_wn18rr` 使用相同的 150 轮 RotatE 配方和三份 Metro 调度，运行顺序为 HFLSnF、HFLnoSnF、FLnoSnF。三组读取同一份冻结分区 `assets/partitions/metro_wn18rr_metis_seed42.json`。同步 `HFLSnF_KG_v6` 代码、新批次配置及该文件后，可直接使用原 V6 CUDA 环境。PyMetis 仅在重新生成分区时使用。

已部署原 V6 时，按原相对路径同步 `experiment.py`、`metro_metis.py`、`metro_wn18rr_metis.py`、`tasks/kge/` 下的 `federated_data.py`、`graph_semantic_partition.py` 与 `metis_partition.py`，以及整个 `configs/rotate_metro_wn18rr_metis_seed42_150round/` 和文件 `assets/partitions/metro_wn18rr_metis_seed42.json`。

从包含 `HFLSnF_KG_v6` 的仓库根目录运行：

```bash
python -m HFLSnF_KG_v6.run_rotate validate --suite metro_wn18rr_metis
python -u -m HFLSnF_KG_v6.run_rotate train --suite metro_wn18rr_metis
python -u -m HFLSnF_KG_v6.run_rotate evaluate --batch-dir "<训练打印的批次目录>"
```

训练输出写入 `results/metro_wn18rr_metis/`，中断后可用 `train --resume "<批次目录>"` 继续。正式测试使用独立入口输出 filtered MRR、Hits@K 和分关系指标。可复用原 Metro + WN18RR 批次的最佳检查点做同口径测试，然后比较各方法的结果，以及两种分区各自的 HFLSnF 与 HFLnoSnF 差值。

METIS 只使用冻结训练集建无向实体图，训练阶段仍使用原始三元组。种子固定为 42，跨块三元组各归一个端点块，各客户端实际包含 2,282 至 2,365 条三元组。以下命令可在 CPU 上重建离线对照，逐轮列出调度客户端的实体、关系和每个本地周期的正样本覆盖。

```bash
python -m HFLSnF_KG_v6.metro_wn18rr_metis compare --output HFLSnF_KG_v6/results/metro_wn18rr_metis/offline_comparison.json
```

需复验分区生成过程时，在带 PyMetis 2025.2.2 的环境中运行 `python -m HFLSnF_KG_v6.metro_wn18rr_metis freeze --output <新文件.json>`，再核对生成文件与随代码分发的分区的 SHA-256。

### Metro + FB15k-237 和 YAGO3-10 的 METIS 对照

两个批次各运行 HFLSnF、HFLnoSnF、FLnoSnF。这三组共用对应数据集的 37 客户端冻结分区，逐组沿用原 Metro 调度。两批均为种子 42、150 轮、256 复数维 RotatE。FB15k-237 使用 `gamma=9`，对照 `dim256_neg256` 的 Metro 三组。YAGO3-10 使用 `gamma=24`，对照已有的 `metro_yago3_10_gamma24_150round` 三组。

已部署 WN18RR METIS 首版时，同步 `experiment.py`、`metro_metis.py`、`metro_wn18rr_metis.py`、`tasks/kge/metis_partition.py`、`tasks/kge/graph_semantic_partition.py` 和以下配置、资产。CUDA 服务器直接读取冻结分区。

| 批次 | 配置目录 | 冻结分区 |
| --- | --- | --- |
| `metro_fb15k237_metis` | `configs/rotate_metro_fb15k237_metis_seed42_150round/` | `assets/partitions/metro_fb15k237_metis_seed42.json` |
| `metro_yago3_10_metis` | `configs/rotate_metro_yago3_10_metis_seed42_150round/` | `assets/partitions/metro_yago3_10_metis_seed42.json` |

FB15k-237 每客户端有 7,010 至 7,366 条训练三元组。YAGO3-10 的 METIS 初始划分存在一个训练行不足的块，按首版的迁移优先级修复了 27,452 条三元组，最终每客户端有 27,706 至 29,204 条。两批的最终训练行分配均满足 5% 负载偏差上限。

从包含 `HFLSnF_KG_v6` 的仓库根目录运行：

```bash
python -m HFLSnF_KG_v6.run_rotate validate --suite metro_fb15k237_metis
python -u -m HFLSnF_KG_v6.run_rotate train --suite metro_fb15k237_metis
python -m HFLSnF_KG_v6.run_rotate validate --suite metro_yago3_10_metis
python -u -m HFLSnF_KG_v6.run_rotate train --suite metro_yago3_10_metis
```

结果写入 `results/<批次名>/`。用终端打印的批次目录执行 `train --resume "<批次目录>"` 或 `evaluate --batch-dir "<批次目录>"`。可运行 `python -m HFLSnF_KG_v6.metro_metis compare --suite <批次名> --output <对照.json>` 生成原分区与 METIS 的逐轮离线对照。

## Metro 与 YAGO3-10 三方法对照

`metro_yago3_10_100round` 批次按 FLnoSnF、HFLnoSnF、HFLSnF 的顺序各运行 100 轮。三组沿用 256 复数维训练配方，分别回放原 Metro 冻结调度的前 100 轮，每种方法均覆盖全部 37 个客户端。训练集使用 V5 图语义方法，以关系名为语义域，同一关系和头实体的训练三元组作为不可拆分的数据包。三组共用同一个划分，使用种子 42、8 次重启，最大负载相对偏差控制在 5% 以内。

数据随 V6 同步，位于 `data/YAGO3-10/`。该批保留工作区原始版本的分割、三元组顺序和编号，共 123,183 个候选实体、37 个关系和 1,079,040 条训练事实。与 RotatE 作者发布的词典相比，本地版本多 1 个实体。[RotatE 作者发布的实体词典](https://raw.githubusercontent.com/DeepGraphLearning/KnowledgeGraphEmbedding/master/data/YAGO3-10/entities.dict)

从工程父目录启动三组训练。训练入口会自动预检，也可先单独在 CPU 上执行 `validate --suite metro_yago3_10_100round`。

```bash
python -u -m HFLSnF_KG_v6.run_rotate train --suite metro_yago3_10_100round
```

终端打印的新批次目录位于 `HFLSnF_KG_v6/results/metro_yago3_10_100round/`。原 `metro_yago3_10` 的 150 轮批次仍可传入原目录续训，新批次从第 1 轮开始。每轮从 5,000 条验证事实中用相同的固定样本验证 4,096 条，各组按验证 MRR 选择最佳轮次。训练后对每组最佳检查点执行 5,000 条测试事实的全量过滤排名，每组共 10,000 个头尾查询。

```bash
python -u -m HFLSnF_KG_v6.run_rotate train --resume "<批次目录>"
python -u -m HFLSnF_KG_v6.run_rotate evaluate --batch-dir "<批次目录>"
```

`metrics.csv` 的 `train_and_aggregate_seconds` 和 `validation_seconds` 分别记录本地训练及聚合、全实体验证的耗时，可用于定位这批实验的主要耗时。

单独的 `metro_yago3_10_hflsnf_gamma24` 批次从头训练 HFLSnF 100 轮。相对上面的 100 轮 HFLSnF 场景，唯一训练参数变化是 `gamma` 从 9 改为 24。结果保存在 `results/metro_yago3_10_hflsnf_gamma24/`，续训和独立评测使用该批次自己的目录。

```bash
python -u -m HFLSnF_KG_v6.run_rotate train --suite metro_yago3_10_hflsnf_gamma24
```

`metro_yago3_10_gamma24_150round` 批次依次从头训练 HFLSnF、HFLnoSnF 和 FLnoSnF，各 150 轮。相对原 150 轮 `metro_yago3_10` 批次，唯一训练参数变化是 `gamma` 从 9 改为 24。三组继续使用 256 复数维、每个正例 256 个自对抗负例，以及原数据划分和各自的 150 轮调度。

```bash
python -u -m HFLSnF_KG_v6.run_rotate train --suite metro_yago3_10_gamma24_150round
```

结果写入 `results/metro_yago3_10_gamma24_150round/`。使用终端打印的新批次目录执行 `--resume` 或 `evaluate --batch-dir`。

## OPEN 与 WN18RR 的两批对照

| 批次参数 | 配置目录 | 场景 |
| --- | --- | --- |
| `open_local_epoch1` | `configs/rotate_open_local_epoch1_seed42_150round/` | HFLSnF、HFLnoSnF、FLnoSnF。沿用三种原有 OPEN MAT 调度，本地周期从 3 改为 1。 |
| `open_random_clients` | `configs/rotate_open_random_clients_seed42_150round/` | 每轮固定随机抽取 3、6、9、12、15、18 个客户端，共六个场景，每轮本地训练 3 个周期。 |

两批沿用 WN18RR 的 18 个语义分区、256 复数维 RotatE、每正例 256 个负例、种子 42、150 个通信轮及分阶段过滤。第二批每轮生成一份新的 18 人随机排列，各场景取对应长度的前缀，无放回抽取。同一轮的小人数名单是大人数名单的子集。六档均直接在云端执行逐行加权 FedAvg，独立于物理边缘分组和 MAT 调度。

在工程父目录预检并启动各批。

```bash
python -m HFLSnF_KG_v6.run_rotate validate --suite open_local_epoch1
python -m HFLSnF_KG_v6.run_rotate validate --suite open_random_clients
python -u -m HFLSnF_KG_v6.run_rotate train --suite open_local_epoch1
python -u -m HFLSnF_KG_v6.run_rotate train --suite open_random_clients
```

结果写入 `results/open_local_epoch1/` 和 `results/open_random_clients/` 下各自的时间戳批次目录。使用原 `train --resume "<批次目录>"` 和 `evaluate --batch-dir "<批次目录>"` 命令继续训练或批量测试。可用 `--suite open_random_clients --case open-wn18rr-random-k9` 单跑 9 人档。

比较人数对照时，用各场景的 `summary.json` 读取最佳验证 MRR，并用 `metrics.csv` 核对逐轮参与人数和累计处理的本地正例数。在相同 150 轮预算下，人数更多的场景处理的正例也更多。

## 128 复数维两组实验

```bash
python -m HFLSnF_KG_v6.run_rotate validate
python -u -m HFLSnF_KG_v6.run_rotate train
```

预检逐组重新计算划分和 150 轮调度哈希，核对与第五版的冻结结果一致。训练依次运行 Metro 和 OPEN，开头打印场景的审计信息和结果目录。若只需单跑一组，使用对应的命令。

```bash
python -u -m HFLSnF_KG_v6.run_rotate train --case metro-fb15k237
python -u -m HFLSnF_KG_v6.run_rotate train --case open-wn18rr
```

`train` 和 `evaluate` 默认使用 PyTorch 可见的第 0 张显卡，可用 `--gpu-id 1` 等指定设备。128 复数维训练每次创建新的时间戳目录。中断后用单组命令重跑需要完成的场景。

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

本地可运行 `python -m HFLSnF_KG_v6.tests.test_rotate` 和 `python -m HFLSnF_KG_v6.tests.test_batch`，检查打分、聚合、事实隔离及批次恢复。
