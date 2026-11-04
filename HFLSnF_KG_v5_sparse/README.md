# Metro 联邦知识图谱稀疏通信实验

本工程从 V5 的动态 TransE 训练与官方评测入口整理而来。包内包括 FB15k-237 的三个数据划分和 Metro 调度文件，可单独同步。实验沿用 37 个 WA、6 个 MA、util 0.6、种子 42、FedAvg 与 150 轮训练，保留原 V5 的分区哈希和拓扑日程哈希校验。

## 服务器运行

将整个 `HFLSnF_KG_v5_sparse` 目录同步到服务器。从该目录的**父目录**执行以下命令。使用现有 V5 的 FedML、PyTorch CUDA、NumPy、SciPy 和 PyYAML 环境。配置要求 CUDA，默认使用第 0 张 GPU。

```bash
python -m HFLSnF_KG_v5_sparse.run_metro_experiments
```

批量入口依次训练双向稠密、稀疏上传配稠密下发、双向稀疏三组。任一组失败时立即停止，并返回失败退出码。训练按验证集选择最佳检查点。终端会打印每次运行的结果目录，对三个目录分别运行完整官方测试。命令中的路径请替换为实际的绝对路径。

```bash
python -m HFLSnF_KG_v5_sparse.run_best_checkpoint_official_evaluation --dataset fb15k-237 --result-dir /实际路径/结果目录 --using-gpu --gpu-id 0 --require-cuda
```

官方测试结果位于结果目录的 `full_official_evaluation/official_evaluation_summary.json`。可用以下命令独立运行合成小图验收。

```bash
python -m unittest discover -s HFLSnF_KG_v5_sparse/tests -v
```

## 通信量与训练结果

结果按模式分放在包内的 `results/<模式>/<运行名与时间戳>/`。每轮指标写入 `metrics.csv`，两级链路分别使用 `communication_wa_ma_` 和 `communication_ma_ga_` 前缀。

- `upload_bytes` 是向上发送的更新包长度，`download_bytes` 是向下发送的模型响应长度，`request_bytes` 是向上发送的请求长度。总通信量为三者在两条链路上的总和。整表回退的请求头计入 `request_bytes`。
- `requested_coverage` 是所需行占可用行的比例，`downloaded_coverage` 是实际下发的比例。WA 需求来自预扫描，MA 需求来自收到的 WA 请求并集。覆盖率按该链路各次请求的行数求和后计算。`fallback_rate` 的分母是该链路的下发次数。整表推送模式的需求覆盖率按 1 记录。
- `communication_prescan_seconds` 单列稀疏下发的预扫描时间。`round_seconds` 沿用 V5 的本机逐轮运行计时。通信字节来自单进程仿真中实际编码和解码的包长，网络时延需要另行测量。

WA 只上传在本地正训练三元组中计数大于零的行。MA 上传组内加权分子、分母和行贡献者计数，GA 沿用 V5 的逐行聚合。下发会预扫描实际正负样本并重放相同的采样序列。MA 按组请求并集，稀疏编码成本达到整表成本时回退。现有配置每个正样本采 256 个全局负样本，建议同时查看下发覆盖率和整表回退比例，再解读字节收益。
