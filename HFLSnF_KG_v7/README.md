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

## 判断门控是否值得继续

本节是独立诊断入口。默认的 `run_rotate train` 仍然只运行一个 V7 场景。门控网络在每轮开始时先读取该轮实际参与集合，用当轮活动度数和消息重新计算系数。跨轮沿用网络参数，未传入本轮的局部更新、损失或方向。

### 一条命令完成配对实验

将 `HFLSnF_KG_v6` 与 `HFLSnF_KG_v7` 放在同一父目录。配对入口直接调用两版各自的训练函数，只运行 Metro、FB15k-237、HFLSnF。在父目录执行下列命令，中断后重复同一命令即可续训。

```bash
python -u -m HFLSnF_KG_v7.paired_seeds
```

默认训练种子是 42、43、44。使用 `--seeds 42 43` 可以只运行两对。使用 `--validate` 仅做处理器预检。分区固定为种子 42 的原分区，150 轮调度和训练配方保持一致。每对共享初始化种子、客户端批次和负采样种子，沿用原规则按训练种子加 17 抽取选优验证集，因此不同种子的验证子集会变化。最终比较使用完全相同的全量过滤测试查询。

脚本会核验下列两个原目录的训练配置、数据合同和最佳检查点哈希。存在且通过校验的训练会直接复用，缺失的训练将从头执行。只需保留对应场景的 `summary.json`、`config_snapshot.json` 和 `model_best.pt` 即可复用。原目录只读。加 `--fresh` 可跳过两份原归档，改用诊断目录中的训练进度，从而为种子 42 也采集一次完整末轮。

- `HFLSnF_KG_v6/results/dim256_neg256/batch_20261201_153811_358136/metro-fb15k237-hflsnf`
- `HFLSnF_KG_v7/results/metro_fb15k237_hflsnf_hgnn/batch_20261204_164749_960130/metro-fb15k237-hflsnf-hgnn`

结果位于 `HFLSnF_KG_v7/results/gate_audit/paired/`。每完成一对就更新 `paired_summary.json`，报告两版与配对差值的均值和样本标准差，只有一对时标准差为 `null`。主要看验证选优后的测试 MRR、头尾分项、目标实体至少三客户端共享的 MRR 及 Hits@1/3/10。每个新训练的 V7 在 `seed_种子/v7/` 下保存下节所述的末轮诊断。

### 重放与对照

新采集的 `actual_last_round` 保留真实轮初模型和该轮每个客户端的更新。用 `as_used` 检查校准前的门控能否还原已提交模型，另用 `learned` 检验末次校准后的网络。旧种子 42 归档缺少第 149 轮模型和第 150 轮原始更新，只能从第 150 轮末的全局模型出发，按第 150 轮名单和种子额外训练一轮，结果标记为 `terminal_extra_step`。处理器与显卡的负采样随机流也可能不同。用下列命令可以独立生成这份补充对照。

```bash
python -u -m HFLSnF_KG_v7.replay --checkpoint "HFLSnF_KG_v7/results/metro_fb15k237_hflsnf_hgnn/batch_20261204_164749_960130/metro-fb15k237-hflsnf-hgnn/model_latest.pt" --directory "HFLSnF_KG_v7/results/gate_audit/terminal_cuda"
```

已有 `updates.pt` 时省略 `--checkpoint` 即可复算，处理器采集时加 `--device cpu`。采集文件只供离线实验使用，包含轮初模型、客户端和实体编号、正计数、正计数实体行的本地参数减轮初参数、关系更新和客户端损失。所有对照复用同一组更新。实体增量按计数乘门控求加权平均，等价于分组求和后在云端归一化。关系仍按原计数聚合，零贡献行沿用轮初值。

| 对照 | 处理方式 |
| --- | --- |
| `count` | 门控全为 1 |
| `learned` | 最终 HGNN 在末轮实际参与集合上重算 |
| `random` | 在共享关联上随机生成有界系数，匹配学习门控的均值与总体标准差 |
| `shuffled` | 在每个实体内部独立置换客户端系数，保留该实体的整组系数 |

单贡献者门控固定为 1。后两组各重复 100 次，逐次结果见 `draws.json`。`diagnosis.json` 汇总下列指标。

- `relative_update` 为与计数聚合的实体参数差的 Frobenius 范数除以计数基线的实体更新范数。`relative_model` 改用计数聚合后的整张实体表范数作为分母。
- `train_probe` 使用原末轮 256 条辅助训练事实。`valid_probe` 从未用于选优的验证事实中取 4,096 条。两组均为一半头预测、一半尾预测，每条 8 个负例，分别按训练真值和训练加验证真值过滤。各对照的正负例固定。报告不含门控正则项的自对抗损失，越低越好。
- `learned_minus_control` 按头尾分层对事实做 2,000 次配对重采样。随机对照先逐事实平均。区间仅描述本次固定更新下的事实抽样波动，随机重复次数不能充当训练种子数。
- `directions` 在本轮至少两名贡献者的实体上统计逐行更新范数、同实体不同客户端的所有无序对余弦、等权实体均值，以及与计数更新和剔除自身后的其余贡献者合成方向的余弦。范数为零时排除相应余弦。`per_client` 单列每位参与者。

判断是否继续时，重点比较独立验证损失与多种子测试差值。门控改变了更新方向或降低了校准集损失，单凭这些现象无法确定它提高了泛化能力。

```bash
python -m unittest HFLSnF_KG_v7.tests.test_rotate HFLSnF_KG_v7.tests.test_hgnn HFLSnF_KG_v7.tests.test_replay
```
