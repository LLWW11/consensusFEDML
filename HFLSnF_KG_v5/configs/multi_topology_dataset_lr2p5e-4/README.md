# WN18RR 学习率减半对照

保留 OPEN 拓扑、V5 数据划分、种子 42、256 维 TransE、客户端 Adam、逐行加权 FedAvg、每轮本地训练 3 个 epoch 和 150 轮预算。三种方案均将 `learning_rate` 与 `lr` 从 `0.0005` 改为 `0.00025`。原配置保留，新增配置使用独立运行名称及结果目录。

降低学习率通常会减小局部更新幅度，可能推迟验证 MRR 峰值，但不保证提升最佳 MRR 或消除后期回落。比较最佳验证 MRR、最佳轮次和第 150 轮 MRR；若峰值仍在末轮，只能说明当前预算内尚未观察到峰后下降，不能据此断言已经收敛。各方案保持相同学习率，以便比较调度效果。

在仓库根目录、已配置好的 CUDA 环境中运行以下 PowerShell 命令：

```powershell
$taskConfigs = @(
  'HFLSnF_KG_v5/configs/multi_topology_dataset_lr2p5e-4/open_wn18rr_hflsnf_seed42_lr2p5e-4.yaml'
  'HFLSnF_KG_v5/configs/multi_topology_dataset_lr2p5e-4/open_wn18rr_hflnosnf_seed42_lr2p5e-4.yaml'
  'HFLSnF_KG_v5/configs/multi_topology_dataset_lr2p5e-4/open_wn18rr_flnosnf_seed42_lr2p5e-4.yaml'
)
python -m HFLSnF_KG_v5.run_multi_topology_dataset formal3 --configs $taskConfigs
```

必须通过 `--configs` 指定新配置；仅使用 `--dataset wn18rr` 仍会选中原学习率配置。新结果写入 `HFLSnF_KG_v5/results/multi_topology_dataset_lr2p5e-4/open_wn18rr_seed42/`。正式入口要求 CUDA，三组依次运行，本次仅准备配置和预检，不启动训练。
