# V5 OPEN＋WN18RR 嵌入维度和负例数量实验

四种配置分别是 `256/256`、`126/256`、`256/64`、`126/64`。每种配置按 HFLSnF、HFLnoSnF、FLnoSnF 的顺序执行，共 12 个实验。各实验独立初始化，使用种子 42 和客户端 Adam 学习率 `5e-4`，执行 200 个全局通信轮，每轮 3 个本地训练周期。

实验沿用 18 客户端的图语义划分、利用率 0.6 的 OPEN 重建调度、一范数 TransE、双向自对抗损失和按正三元组行出现次数加权的联邦平均。每轮评估验证集并保留验证 MRR 最好的检查点。训练结束后可按需单独运行完整测试。

## 服务器运行

同步本目录和 `HFLSnF_KG_v5/run_open_wn18rr_dim_neg.py`，然后在服务器项目根目录执行。

```text
python -u -m HFLSnF_KG_v5.run_open_wn18rr_dim_neg
```

入口自动预检 12 份配置，按上面的顺序逐组运行。任一实验失败时停止。结果、逐轮指标和全批次的 `batch_summary.json` 保存在 `HFLSnF_KG_v5/results/open_wn18rr_dim_neg_seed42_200round/`。

服务器需要 CUDA、FedML、V5 的 WN18RR 数据以及 OPEN 重建调度 `HFLSnF_KG_v5/artifacts/topologies/open_varalpha0p1_reconstructed.mat`。恢复中断批次时，在同一条命令后加上 `--resume "<batch_summary.json 的路径>"`，已通过校验的实验会跳过。
