# V7 Metro 与 FB15k-237 的 HFLSnF 超图聚合

第七版仅执行一组实验。固定 Metro 存储转发调度和第五版冻结划分，用超图神经网络按客户端与实体的关联调整各客户端的实体行聚合权重。关系聚合继续使用正训练事实中的出现次数。

## 同步与运行

将整个 `HFLSnF_KG_v7` 目录同步到服务器工程父目录。在父目录中使用 V6 的 PyTorch、NumPy、SciPy 和 PyYAML 环境运行。超图网络使用 PyTorch 自带操作。正式训练与独立测试需要 CUDA，默认设备是可见的第 0 张显卡，也可用 `--gpu-id` 选择。

```bash
python -m HFLSnF_KG_v7.run_rotate validate
python -u -m HFLSnF_KG_v7.run_rotate train
```

预检校验冻结数据、划分和前 150 轮调度的指纹。训练会打印结果路径，形如 `HFLSnF_KG_v7/results/metro_fb15k237_hflsnf_hgnn/batch_YYYYMMDD_HHMMSS_ffffff`。将该批次目录用于恢复或测试。

```bash
python -u -m HFLSnF_KG_v7.run_rotate train --resume "<批次目录>"
python -u -m HFLSnF_KG_v7.run_rotate evaluate --batch-dir "<批次目录>"
```

每轮完成后一起原子保存 RotatE、HGNN、HGNN 的 Adam 状态和日志历史。恢复从最后一个完整提交之后继续，已完成且通过校验的批次会跳过。

## 配方与对照

- 联邦配方与 V6 的 `dim256_neg256` 中的 Metro HFLSnF 一致。使用种子 42、150 轮、37 个客户端、6 个边缘槽位、256 复数维、每正例 256 个负例、3 个本地周期、批大小 1024、学习率 0.0005、gamma 9 和拓扑利用率 0.6。
- 在原训练事实内固定抽取 4,096 条辅助事实，每轮使用 256 条正例和每条 8 个训练真值过滤后的负例校准权重。辅助事实照常参加本地训练。首轮的实体系数均为 1，此后每轮使用前一轮提交的 HGNN。辅助学习在处理器上运行，使用独立随机流。验证与测试事实仅用于各自的评估。
- V6 已有的 `dim256_neg256`、`metro-fb15k237-hflsnf` 计数加权对照最佳验证 MRR 为 0.292433，对应第 126 轮。可使用原 V6 的 `evaluate --result-dir "<原场景目录>"` 对已有最佳检查点补做全量测试，再与 V7 比较。

## 输出和本地验证

`metrics.csv` 包含各轮的参与人数、本地正例数、验证 MRR、辅助损失、实体权重系数均值与标准差及 HGNN 耗时。独立测试在 `full_official_evaluation` 中输出全量过滤 MRR 与 Hits@1/3/10，并另外统计目标实体出现在至少三个训练客户端的头尾查询。评估使用现有的冻结实体编号和真值过滤口径。

```bash
python -m unittest HFLSnF_KG_v7.tests.test_rotate HFLSnF_KG_v7.tests.test_hgnn
```
