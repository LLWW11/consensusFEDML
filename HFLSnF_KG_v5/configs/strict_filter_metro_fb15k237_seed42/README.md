# 第五版都会网络严格过滤对照

本目录提供 Metro 与 FB15k-237 的 HFLSnF、HFLnoSnF 和 FLnoSnF 对照。三组均使用 256 实数维 TransE、每正例 256 个负例、种子 42、37 个客户端和 150 个通信轮。每轮本地训练 3 个周期，批量大小为 1024，客户端 Adam 学习率为 0.0005，云端沿用逐行计数加权的 FedAvg。

三组共享冻结编号、语义分区和同一份 Metro 调度文件，并分别读取文件中对应方法的参与序列。HFLSnF 与 HFLnoSnF 保留 6 个边缘槽位，FLnoSnF 将活跃客户端直接归入云端聚合组。

| 阶段 | 处理方式 | 过滤事实 |
| --- | --- | --- |
| 训练 | 从冻结编号表的实体中采样头或尾负例 | 训练集 |
| 验证 | 对固定的 4096 条关系分层验证三元组执行 8192 个头尾全实体排名，并按验证 MRR 选择最佳轮次 | 训练集与验证集 |
| 独立测试 | 加载最佳检查点，对完整测试集执行头尾排名 | 训练集、验证集与测试集 |

训练只读取 `train.txt`、`valid.txt` 和随配置提供的 `id_mapping.json`。冻结编号表保留基准的候选实体和关系编号。训练阶段可以缺少 `test.txt`。完整测试读取 `test.txt`，预计评估 20,466 条三元组并输出 40,932 个头尾排名。

## 服务器运行

同步更新后的配置目录。确认服务器有工程内的 `data/FB15k-237/` 和 `matlab/result-U-6fixedge_epoch200_hard_varAlpha_0p1_trainable.mat`。在工程父目录、已有的 CUDA 和 FedML 环境中运行新增两组，可直接沿用已经完成的 HFLSnF 结果。

```bash
python -u -m HFLSnF_KG_v5.run_federated_transe --cf HFLSnF_KG_v5/configs/strict_filter_metro_fb15k237_seed42/metro_fb15k237_hflnosnf_dim256_neg256.yaml
python -u -m HFLSnF_KG_v5.run_federated_transe --cf HFLSnF_KG_v5/configs/strict_filter_metro_fb15k237_seed42/metro_fb15k237_flnosnf_dim256_neg256.yaml
```

需要重跑 HFLSnF 时使用原配置。

```bash
python -u -m HFLSnF_KG_v5.run_federated_transe --cf HFLSnF_KG_v5/configs/strict_filter_metro_fb15k237_seed42/metro_fb15k237_hflsnf_dim256_neg256.yaml
```

结果保存于 `HFLSnF_KG_v5/results/strict_filter_metro_fb15k237_seed42/` 下新建的带时间戳目录。训练结束后，将该次运行目录的绝对路径传给独立测试入口。

```bash
python -u -m HFLSnF_KG_v5.run_best_checkpoint_official_evaluation --dataset fb15k-237 --result-dir "<该次结果目录的绝对路径>" --using-gpu --require-cuda
```

测试产物保存于该次运行目录的 `full_official_evaluation/`。其中 `official_evaluation_summary.json` 给出整体和头尾指标，`relation_metrics.csv` 和 `query_ranks.csv` 分别给出逐关系指标和逐查询排名。
