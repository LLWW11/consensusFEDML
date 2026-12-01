# 第五版都会网络严格过滤对照

本目录提供一组 Metro、FB15k-237 和 HFLSnF 实验。模型为 256 实数维 TransE，每个正例生成 256 个负例。固定种子 42、37 个客户端、6 个边缘槽位和原有的 150 轮参与序列。每轮本地训练 3 个周期，批量大小为 1024，客户端 Adam 学习率为 0.0005，云端沿用逐行计数加权的 FedAvg。

| 阶段 | 处理方式 | 过滤事实 |
| --- | --- | --- |
| 训练 | 从冻结编号表的实体中采样头或尾负例 | 训练集 |
| 验证 | 对固定的 4096 条关系分层验证查询执行全实体过滤排名，并按验证 MRR 选择最佳轮次 | 训练集与验证集 |
| 独立测试 | 加载最佳检查点，对完整测试集执行头尾排名 | 训练集、验证集与测试集 |

训练只读取 `train.txt`、`valid.txt` 和随配置提供的 `id_mapping.json`。冻结编号表保留基准的候选实体和关系编号。训练阶段可以缺少 `test.txt`。完整测试读取 `test.txt`，预计评估 20,466 条三元组并输出 40,932 个头尾排名。

## 服务器运行

同步更新后的 `HFLSnF_KG_v5`。确认服务器有工程内的 `data/FB15k-237/` 和 `matlab/result-U-6fixedge_epoch200_hard_varAlpha_0p1_trainable.mat`。在工程父目录、已有的 CUDA 和 FedML 环境中运行训练。

```bash
python -u -m HFLSnF_KG_v5.run_federated_transe --cf HFLSnF_KG_v5/configs/strict_filter_metro_fb15k237_seed42/metro_fb15k237_hflsnf_dim256_neg256.yaml
```

结果保存于 `HFLSnF_KG_v5/results/strict_filter_metro_fb15k237_seed42/` 下新建的带时间戳目录。训练结束后，将该次运行目录的绝对路径传给独立测试入口。

```bash
python -u -m HFLSnF_KG_v5.run_best_checkpoint_official_evaluation --dataset fb15k-237 --result-dir "<该次结果目录的绝对路径>" --using-gpu --require-cuda
```

测试产物保存于该次运行目录的 `full_official_evaluation/`。其中 `official_evaluation_summary.json` 给出整体和头尾指标，`relation_metrics.csv` 和 `query_ranks.csv` 分别给出逐关系指标和逐查询排名。
