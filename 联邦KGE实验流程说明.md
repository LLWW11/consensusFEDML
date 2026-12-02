## 1. 客户端划分机制：基于头实体的贪心均衡划分

**数据集**：FB15k-237，train 约 27.2 万条三元组、valid 17,535、test 20,466，实体 14,541、关系 237。

 37 个客户端，划分策略 balanced_head_entity（按**头实体均衡**），过程是：

1. 按头实体把所有训练三元组分组，统计每个头实体拥有多少条三元组；
2. 按头实体的三元组数**降序**排列，相同频次用固定种子（seed=42）的随机数打破平局。这一步保证"大头实体优先分配"，使计算负载更均衡
3. 贪心分配：每次把一个头实体（连同它所有三元组）整体分给当前累计三元组数最小的客户端。这是经典的 LPT（Longest Processing Time first）贪心均衡策略
- **结果特性**：训练三元组无重复、无遗漏（并集=整个训练集）；头实体互斥——每个头实体只属于一个客户端；而尾实体和关系因为可能作为别的客户端的头实体出现，所以跨客户端有重叠。每个客户端实际分到的就是一个“局部知识子图”：train_triples + 局部头实体集合/实体集合/关系集合，三元组数大致均衡（37 个客户端负载被贪心拉平）。
- **互斥性保证**：校验头实体不跨客户端重复，违反则直接报错。
- **注意：**头实体互斥，但**尾实体可以重叠**——因为不同头实体可能指向相同尾实体，这是知识图谱联邦学习（FedE 思想）中允许实体共享的关键设计。

---

## 2. 数据分布

**数据集**：

GitHub链接：[FB15k-237官方数据集](https://github.com/villmow/datasets_knowledge_embedding/blob/master/FB15k-237/original/FB15k-237.tar.xz)

或 PyG 官方引用源：
[train.txt](https://raw.githubusercontent.com/MichSchli/RelationPrediction/master/data/FB-Toutanova/train.txt)，[valid.txt](https://raw.githubusercontent.com/MichSchli/RelationPrediction/master/data/FB-Toutanova/valid.txt)，[test.txt](https://raw.githubusercontent.com/MichSchli/RelationPrediction/master/data/FB-Toutanova/test.txt)

实体名是 Freebase 的 MID（如 `/m/027rn`），关系是层级路径串（如`/location/country/form_of_government`）

| 划分      | 三元组数 |
| --------- | -------- |
| train.txt | 272,115  |
| valid.txt | 17,535   |
| test.txt  | 20,466   |

全局共 **14,505 个实体、237 种关系**

**每个客户端获得的数据**：每个客户端持有一组互斥头实体对应的所有三元组。从最终三元组重新计算三类局部集合：

- `head_entity_ids`：本客户端的头实体（与其他客户端互斥）
- `entity_ids`：本客户端涉及的全部实体（头+尾，**可跨客户端重叠**）
- `relation_ids`：本客户端涉及的关系（普遍重叠）

由于贪心均衡，37 个客户端的三元组量较为均衡（约272,115/37≈7000+ 条/客户端），但实体集合会有显著重叠——这正是后续行级聚合需要处理的核心问题。

---

## 3. 客户端本地训练阶段

每个活跃客户端从**同一份轮初全局参数**开始本地训练。具体工作流程：

(1) **参数下发**：将云端完整实体/关系嵌入表载入共享 TransE 模型（256 维：如`/m/027rn` 映射为一个256维的连续实数向量，L1 距离），所有客户端在同一通信轮内从同一全局状态出发。

**(2) TransE 模型参数与得分函数**

设全局实体集合 $\mathcal{E}=\{1,\dots,N_e\}$（$N_e=14{,}505$），关系集合 $\mathcal{R}=\{1,\dots,N_r\}$（$N_r=237$），嵌入维度 $d=256$。模型包含两个可训练嵌入矩阵（关系嵌入$\mathbf{R}$和实体嵌入$\mathbf{E}$）：

$$\mathbf{E}\in\mathbb{R}^{N_e\times d},\qquad \mathbf{R}\in\mathbb{R}^{N_r\times d} \tag{1}$$

其中 $\mathbf{E}$ 的第 $i$ 行 $\mathbf{e}_i\in\mathbb{R}^d$ 为实体 $i$ 的嵌入向量，$\mathbf{R}$ 的第 $k$ 行 $\mathbf{r}_k\in\mathbb{R}^d$ 为关系 $k$ 的嵌入向量。TransE 的核心假设为：对正确三元组 $(h,r,t)$，其嵌入满足 $\mathbf{e}_h+\mathbf{r}_r\approx\mathbf{e}_t$。得分函数采用 L1 距离：

$$f(h,r,t)=\left\|\mathbf{e}_h+\mathbf{r}_r-\mathbf{e}_t\right\|_1 \tag{2}$$

距离越小，三元组越可信。为保证实体嵌入处于统一尺度，每次参数更新后对实体行做 L2 归一化：

$$\mathbf{e}_i \leftarrow \frac{\mathbf{e}_i}{\|\mathbf{e}_i\|_2} \tag{3}$$

**(3) 负采样与自对抗损失**

**本地训练采用双向自对抗负采样**：对每条正三元组 $(h_i,r_i,t_i)$，生成 $N_{\text{neg}}=256$ 条严格过滤的负样本，**破坏方法如下**：
同一批（batch）的所有正样本的 256 个负样本全部破坏同一边，方向在批次之间交替：
批次 0：对该批每个正样本生成 256 个全部破坏头实体的负样本 → $(h'_i,r_i,t_i)、(h''_i,r_i,t_i)、(h'''_i,r_i,t_i)……$
批次 1：生成 256 个全部破坏尾实体的 → $(h_i,r_i,t'_i)、(h_i,r_i,t''_i)……$
批次 2：又全部破坏头，如此循环。

记正样本距离 $d_p=f(h,r,t)$，第 $j$ 条负样本距离 $d_n^{(j)}$。将距离转化为 logit 形式：

$$\ell_p=\gamma-d_p,\qquad \ell_n^{(j)}=\gamma-d_n^{(j)} \tag{4}$$

其中 $\gamma=9.0$ 为边际间距。自对抗权重按负样本的困难程度（logit 越大即距离越小越困难）分配：

$$w^{(j)}=\frac{\exp\!\big(\ell_n^{(j)}\cdot\tau\big)}{\displaystyle\sum_{k=1}^{N_{\text{neg}}}\exp\!\big(\ell_n^{(k)}\cdot\tau\big)} \tag{5}$$

其中 $\tau=1.0$ 为温度系数。该权重在反向传播中视为常数（detached）。

**本地优化目标**为自对抗逻辑损失：

$$\mathcal{L}=\frac{1}{2}\left[-\log\sigma(\ell_p)-\sum_{j=1}^{N_{\text{neg}}}w^{(j)}\log\sigma\!\big(-\ell_n^{(j)}\big)\right] \tag{6}$$

其中 $\sigma(\cdot)$ 为 sigmoid 函数。正样本项 $-\log\sigma(\ell_p)$ 鼓励减小正样本距离，负样本项按困难程度加权后鼓励增大负样本距离，二者等权求平均。

**(4) 梯度下降更新**

客户端采用 Adam 优化器，学习率 $\eta=5\times10^{-5}$，动量衰减系数 $\beta_1=0.9$、$\beta_2=0.999$。对模型参数 $\boldsymbol{\theta}$（涵盖 $\mathbf{E}$ 与 $\mathbf{R}$），设第 $t$ 步的损失梯度为 $\mathbf{g}_t=\nabla_{\boldsymbol{\theta}}\mathcal{L}$，一阶、二阶动量的指数移动平均更新为：

$$\mathbf{m}_t=\beta_1\,\mathbf{m}_{t-1}+(1-\beta_1)\,\mathbf{g}_t \tag{7}$$

$$\mathbf{v}_t=\beta_2\,\mathbf{v}_{t-1}+(1-\beta_2)\,\mathbf{g}_t^{\odot 2} \tag{8}$$

其中 $\mathbf{g}_t^{\odot 2}$ 表示逐元素平方。经偏差修正：

$$\hat{\mathbf{m}}_t=\frac{\mathbf{m}_t}{1-\beta_1^{\,t}},\qquad \hat{\mathbf{v}}_t=\frac{\mathbf{v}_t}{1-\beta_2^{\,t}} \tag{9}$$

参数更新公式为：

$$\boldsymbol{\theta}_{t+1}=\boldsymbol{\theta}_t-\frac{\eta}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}\odot\hat{\mathbf{m}}_t \tag{10}$$

其中 $\epsilon$ 为数值稳定项，$\odot$ 为逐元素乘积。每轮通信采用 reset 模式：Adam 动量状态在每轮开始时清零，客户端不跨轮保留一阶、二阶矩。

每个客户端本地训练 3 个 epoch 后，输出训练后的完整嵌入表 $\boldsymbol{\theta}_k^{(r)}$，以及行所有权信息——实体/关系在本地正三元组中的出现次数 $\mathbf{c}_k$ 与存在性掩码 $\mathbf{m}_k$。

---

## 4. 边缘节点聚合阶段

HFL 架构下，每轮由拓扑调度将活跃客户端划分多个边缘组 $\{\mathcal{G}_1,\dots,\mathcal{G}_G\}$，组间客户端互斥。聚合采用逐行出现次数加权（RowCountWeightedFedAvg），核心思想是：参数矩阵的每一行按该实体/关系在客户端本地正三元组中的出现次数加权平均，而非按客户端三元组总量加权。

**(1) 行出现次数的定义**

设客户端 $k$ 在第 $r$ 轮的本地正三元组集合为 $\mathcal{T}_k$。对实体 $i$，其行出现次数为：

$$c_{k,i}^{e}=\big|\{(h,r,t)\in\mathcal{T}_k:\;h=i\;\text{或}\;t=i\}\big| \tag{11}$$

即该实体作为头或尾在客户端 $k$ 正三元组中出现的次数。对关系 $j$ 类似地定义：

$$c_{k,j}^{r}=\big|\{(h,r,t)\in\mathcal{T}_k:\;r=j\}\big| \tag{12}$$

为符号统一，以下以参数行索引 $i$ 泛指实体行或关系行，$c_{k,i}$ 为对应的行出现次数。

**(2) 边缘级累加**

对边缘组 $\mathcal{G}_g$，组内各客户端的参数行按出现次数加权求和，得到未归一化的统计量。组内第 $i$ 行的加权分子与分母为：

$$S_{g,i}^{(r)}=\sum_{k\in\mathcal{G}_g} c_{k,i}\cdot\boldsymbol{\theta}_{k,i}^{(r)} \tag{13}$$

$$D_{g,i}^{(r)}=\sum_{k\in\mathcal{G}_g} c_{k,i} \tag{14}$$

其中 $\boldsymbol{\theta}_{k,i}^{(r)}\in\mathbb{R}^d$ 为客户端 $k$ 训练后参数矩阵第 $i$ 行的嵌入向量。组内贡献客户端计数为：

$$n_{g,i}^{(r)}=\sum_{k\in\mathcal{G}_g}\mathbb{1}\!\left[c_{k,i}>0\right] \tag{15}$$

**关键约束**：聚合阶段校验每个客户端仅属于一个边缘组，即组间 $\{c_{k,i}\}$ 的贡献者集合不相交，违反则直接报错。

**注：**每个边缘组输出的是**未归一化的统计量** $(S_{g,i},\;D_{g,i},\;n_{g,i})$ **而非最终平均参数**，避免在边缘层提前归一化导致跨组精度损失。

**大白话:**

> **核心思想：按"行"加权，不按"客户端"加权**
>
> 每个客户端训练完交上来一张完整的大表（实体嵌入表 + 关系嵌入表）。这张表是"一行一个实体/一个关系"的。
>
> 普通 FedAvg 的做法是"你训练样本多就权重高"（按客户端总量加权）。但这里不行——因为客户端是按头实体划分的，大家的实体集合重叠得厉害：同一个实体"迈克尔·乔丹"在客户端 A 是头实体，在客户端 B、C 可能是尾实体，三家都训过它。所以这里换了个更精细的规则：每一行单独算权重，权重 = 这个实体（或关系）在你本地正三元组里出现了多少次。
>
> - 你本地有 100 条三元组，其中 80 条都带"迈克尔·乔丹"→ 你对"乔丹"那一行的意见权重就很大；
>
> - 你只有 1 条三元组带"某个冷门实体"→ 你对那一行的意见权重就很小；
>
> - 你压根没见过某个实体 → 你那行的权是 0，你说了不算。
>
> 一句话：谁更了解这个实体，谁对它那行的话语权就更大。
>
> **边缘节点具体干什么**：只算"半成品"，不算结果
> 组内的客户端把各自更新后的嵌入表交上来后，边缘节点按上面说的出现次数做加权求和，产出三个东西（对每一行）：
>
> - 分子 S = Σ（每个客户端该行的出现次数 × 该客户端的行向量）——"加权后的加总"
>
> - 分母 D = Σ 出现次数——"用来除的权重总和"
>
> - 贡献客户端数 n = 有多少个客户端碰过这一行
>
> 注意关键点：边缘节点故意不除、不归一化，交上去的就是 S、D、n 这三个"未除过的数"。
>
> 为什么要这么绕？
> 因为如果边缘先自己归一化，就相当于先求了个组内平均，再拿组平均去和别的组平均——这样后面云再合并时，权重信息就丢了（比如 3 人组和 10 人组被当成平等对待）。延迟归一化：所有组的数据先原样攒到云上，分子加分子、分母加分母，最后统一除一次，这样数学上等价于"所有客户端一次算完"，精度和信息都不丢。

---

## 5. 云端聚合阶段

云端接收各边缘组的统计量，依次完成合并、归一化与服务器端优化。

**(1) 跨组合并（merge）**

将 $G$ 个边缘组的分子、分母逐行累加，得到全局未归一化统计量：

$$\widetilde{S}_i^{(r)}=\sum_{g=1}^{G} S_{g,i}^{(r)}=\sum_{g=1}^{G}\sum_{k\in\mathcal{G}_g} c_{k,i}\cdot\boldsymbol{\theta}_{k,i}^{(r)} \tag{16}$$

$$\widetilde{D}_i^{(r)}=\sum_{g=1}^{G} D_{g,i}^{(r)}=\sum_{k\in\mathcal{C}^{(r)}} c_{k,i} \tag{17}$$

其中 $\mathcal{C}^{(r)}$ 为第 $r$ 轮全部活跃客户端的并集。由于组间互斥，该求和等价于对所有活跃客户端的逐行加权累加。

**(2) 归一化与零贡献行回退（finalize）**

对分母大于零的行，按累计出现次数归一化得到 FedAvg 候选参数；对分母为零的行（本轮无任何客户端拥有的实体/关系），回退至轮初全局值：

$$\boldsymbol{\theta}_i^{\text{cand}}=\begin{cases}\displaystyle\frac{\widetilde{S}_i^{(r)}}{\widetilde{D}_i^{(r)}},&\widetilde{D}_i^{(r)}>0\\[6pt]\boldsymbol{\theta}_i^{(r)},&\widetilde{D}_i^{(r)}=0\end{cases} \tag{18}$$

该回退机制解决了动态拓扑下部分实体本轮不被任何客户端训练的问题——其嵌入保持上一轮全局值不变。

**(3) 服务器端 FedAdam 优化**

FedAvg 候选 $\boldsymbol{\theta}^{\text{cand}}$ 仅是加权平均，云端进一步通过 FedAdam 对其施加动量加速。设模型更新增量为：

$$\Delta_i^{(r)}=\boldsymbol{\theta}_i^{\text{cand}}-\boldsymbol{\theta}_i^{(r)} \tag{19}$$

服务器维护逐行一阶、二阶动量，按指数移动平均更新（仅对有效行 $\widetilde{D}_i^{(r)}>0$）：

$$\mathbf{m}_i^{(r)}=\beta_1\,\mathbf{m}_i^{(r-1)}+(1-\beta_1)\,\Delta_i^{(r)} \tag{20}$$

$$\mathbf{v}_i^{(r)}=\beta_2\,\mathbf{v}_i^{(r-1)}+(1-\beta_2)\,\big(\Delta_i^{(r)}\big)^{\odot 2} \tag{21}$$

其中服务器超参数为 $\eta_s=0.1$、$\beta_1=0.9$、$\beta_2=0.99$、$\tau=0.001$（**此为论文示例取值；v5 主线实际取 $\eta_s=0.05$ 且关闭偏差修正，见本节 (4)(5) 小节的代码与配置对照**）。设服务器步数 $t=r$，经偏差修正：

$$\hat{\mathbf{m}}_i^{(r)}=\frac{\mathbf{m}_i^{(r)}}{1-\beta_1^{\,t}},\qquad \hat{\mathbf{v}}_i^{(r)}=\frac{\mathbf{v}_i^{(r)}}{1-\beta_2^{\,t}} \tag{22}$$

服务器更新量与新全局参数为：

$$\mathbf{u}_i^{(r)}=\frac{\eta_s\cdot\hat{\mathbf{m}}_i^{(r)}}{\sqrt{\hat{\mathbf{v}}_i^{(r)}}+\tau} \tag{23}$$

$$\boldsymbol{\theta}_i^{(r+1)}=\boldsymbol{\theta}_i^{(r)}+\mathbb{1}\!\left[\widetilde{D}_i^{(r)}>0\right]\cdot\mathbf{u}_i^{(r)} \tag{24}$$

即仅对有效行施加 FedAdam 更新，无效行保持 $\boldsymbol{\theta}_i^{(r)}$ 不变。该掩码机制与式 (18) 的回退机制协同，确保动态拓扑下未被训练的实体行不会被错误更新。


**(4) 实现对照：v5 用的是 FedAvg 还是 FedAdam？**

一句话：**两者都用，且不是二选一，而是"FedAvg 候选 → 服务端 FedAdam"两级串联**。边缘/云端先按行出现次数做 RowCountWeightedFedAvg，得到候选模型 $\boldsymbol{\theta}^{\text{cand}}$（式 13–18）；云端再把它当作一次"伪梯度"交给逐行 FedAdam（式 19–24），产生真正下发给下一轮的 $\boldsymbol{\theta}^{(r+1)}$。因此式 (18) 之前是 FedAvg 部分，式 (19) 之后是 FedAdam 部分，二者是同一条流水线的两段。

- **代码位置**：行级加权平均在 HFLSnF_KG_v5/core/aggregation.py:392 的 RowCountWeightedFedAvgAggregator；FedAdam 在 HFLSnF_KG_v5/core/server_optimization.py:11 的 RowWiseFedAdamOptimizer；串联点在 HFLSnF_KG_v5/fedml_kge/dynamic_trainer.py:496-519——先 aggregator.finalize(...) 得 FedAvg 候选，再 server_fedadam_optimizer.step(...) 得新全局状态。
- **可切换，且缺省是纯 FedAvg**：server_optimizer 只接受 fedavg / fedadam，缺省 fedavg（dynamic_trainer.py:137-143）。fedadam 必须与 aggregation_mode=row_count_weighted 搭配，否则构造期直接抛错（dynamic_trainer.py:144-150）。取 fedavg 时 new_global_state = fedavg_candidate_state，即退化为纯行级加权 FedAvg、不维护任何服务端动量（dynamic_trainer.py:518-539）。
- **v5 主线全部开启 FedAdam**：正式主线配置写死 "server_optimizer": "fedadam"，例如 HFLSnF_KG_v5/configs/dynamic/final_dynamic_fedadam_hflsnf_u0p6_bcfalse_seed42_150round_cuda.yaml:33-39 与 HFLSnF_KG_v5/tasks/kge/fixed_count_four_scenarios.py:425-430。**结论：v5 主报表的 MRR / Hits@k 来自 FedAvg + FedAdam，不是纯 FedAvg。**
- **纯 FedAvg 仅作对照臂**：HFLSnF_KG_v5/tasks/kge/graph_semantic_fedavg_comparison.py:149-172 从"同种子、同拓扑"的 FedAdam 配置派生 FedAvg 配置——把 server_optimizer 改成 fedavg，并删除 5 个 FedAdam 专属字段（server_learning_rate、server_beta1、server_beta2、server_tau、server_bias_correction，见同文件 FEDADAM_ONLY_FIELDS）。但该对照臂的本地学习率另设为 5e-4（graph_semantic_fedavg_seed42.py:26），FedAdam 主线是 5e-5，**比较 FedAvg vs FedAdam 时这一项不是单变量**，论文中须显式声明。

**(5) 超参口径：本文档公式 vs v5 实际配置**

| 项 | 式 (20)–(24) 的写法 | v5 主线实际值 | 说明 |
| --- | --- | --- | --- |
| 服务器学习率 $\eta_s$ | 0.1 | **0.05** | dynamic / stochastic / fedadam_stage2 系列 150 轮正式配置为 0.05；fixed_count_four_scenarios.py 的正式训练合同为 0.1 |
| $\beta_1$ / $\beta_2$ | 0.9 / 0.99 | 0.9 / 0.99 | 全部配置一致 |
| $\tau$ | 0.001 | 0.001 | 全部配置一致 |
| 偏差修正 | 式 (22) 默认开启 | **关闭** | server_bias_correction: false（上引 YAML 第 39 行） |

因此主线实验实际执行的是**不做偏差修正的 FedAdam**：

$$\mathbf{u}_i^{(r)}=\frac{\eta_s\cdot\mathbf{m}_i^{(r)}}{\sqrt{\mathbf{v}_i^{(r)}}+\tau}\tag{25}$$

其中 $\mathbf{m}_i^{(r)}$、$\mathbf{v}_i^{(r)}$ 直接取式 (20)(21) 的未校正动量，不再除以 $1-\beta^{\,t}$。代码开关为 bias_correction（构造默认 False，见 server_optimization.py:20；生效位置 server_optimization.py:191-193），仅 fedadam_stage1、fixed_count_four_scenarios 等筛查/合同配置置 True。论文若引用式 (22)，必须同时说明主线 $\text{bc}=\text{False}$，否则公式与实际不一致。

**大白话：**

> 云服务器拿到所有边缘组交上来的"半成品"后，干三件事：合并 → 归一化 → 用 FedAdam 再优化一步
>  - **第一步：合并（merge）**
>     每个边缘组交上来的都是"分子 S + 分母 D + 贡献数 n"。云把所有组的分子相加、分母相加，变成一份"全轮所有客户端的总账"：
>     总分子 = 所有客户端"出现次数 × 行向量"的加总
>     总分母 = 所有客户端出现次数的加总
>     因为组间互斥（一个客户端只在一组），这样合起来就等价于"所有活跃客户端直接一次性算完"，中途没有任何信息丢失。
>  - **第二步：归一化（finalize）**
>     云现在才做除法：行向量 = 总分子 ÷ 总分母，得到 FedAvg 候选模型。
>     但有个特殊情况要处理：分母为 0 的行——意思是这一轮没有任何一个客户端碰过这个实体/关系（动态拓扑下经常发生，比如某人这轮没被选中训练）。这种行没有更新，直接保留上一轮的全局值，原封不动。这就是"零贡献行回退"：没有更新数据，就维持原状
>  - **第三步：FedAdam优化**
>     FedAvg 结果只是一个加权平均，云觉得它"太平滑、走得太慢"，所以再套一个类似 Adam 的优化器：
>     先算更新增量 Δ = 候选模型 − 上一轮全局模型（"大家这轮想让参数往哪走"）；
>     每个实体行/关系行单独维护一阶动量 m（"历史想往哪走"）和二阶动量 v（"历史走得有多大步"），都是指数移动平均，相当于记住过去的趋势；
>     只对有效行更新：新参数 = 旧参数 + 学习率 × m̂ / (√v̂ + τ)。
>     超参数：一二阶动量衰减系数β₁=0.9、β₂=0.99、步长τ=0.001；学习率主线取 0.05（论文式 (20)-(24) 里的 0.1 只是示例值），且主线**关闭**偏差修正（bc=False）——此时直接用未校正的 m、v，不再除以 1-βᵗ，即式 (25)。只有 fedadam_stage1、fixed_count_four_scenarios 等筛查/合同配置才开启偏差修正（前几步动量从 0 开始，先校正一下避免步子过小）。
>     关键设计：FedAdam 也只动"有效行"，无效行（本轮没人训练的实体）的动量不更新、参数不动。这一步和第二步的"回退"是配套的——回退保证无效行参数不被改，掩码保证无效行的动量不被污染，这样动态拓扑下没被选中的实体不会因为巧合被错误更新。
>  - 类比
>     合并：各考场把"每道题的总分 + 总人数"汇总到教育局；
>     归一化：教育局统一算平均分（缺考的人用上次的成绩顶上）；
>     FedAdam：不算完就发榜，还要按"过去的分数走势"给平均分再修一下——某些人进步快（有动量趋势）就多往上提一点，防止平均分变化太慢。

---

## 6. 下发后处理

**(1) 参数下发**：将新全局参数 $\boldsymbol{\theta}^{(r+1)}$（含完整实体与关系嵌入表）载入共享模型。

**(2) 实体归一化**：对所有实体行执行 L2 归一化。由于聚合与 FedAdam 会改变实体行范数，而 TransE 要求实体嵌入位于单位球面，故在云端统一投影。

**(3) 验证评估**：每轮（$\text{eval\_every}=1$）在验证集上做 filtered 排名评估，计算 MRR。若当前 MRR 超过历史最优，则保存该轮全局状态为 $\boldsymbol{\theta}^{\text{best}}$ 并记录最优轮次。

**(4) 指标记录**：逐轮写入参与人数、分组、损失、FedAdam 步数、服务器更新 L2 范数、行级统计与验证 MRR 等指标，以及拓扑调度记录。

**(5) 终止评估**：全部 150 轮通信结束后，恢复最佳验证模型 $\boldsymbol{\theta}^{\text{best}}$，在完整 20,466 条测试三元组上做 filtered 头预测与尾预测，输出综合 MRR 与 Hit@k。

---

## 数据流向总结

整条链路以全局参数 $\boldsymbol{\theta}^{(r)}$ 为纽带，单向数据流为：

$$\boldsymbol{\theta}^{(r)} \;\xrightarrow{\text{下发}}\; \{(\boldsymbol{\theta}_k^{(r)},\,\mathbf{c}_k,\,\mathbf{m}_k)\}_{k\in\mathcal{C}^{(r)}} \;\xrightarrow{\text{边缘累加}}\; \{(S_{g,i},\,D_{g,i})\}_{g=1}^{G} \;\xrightarrow{\text{云端合并}}\; (\widetilde{S}_i,\,\widetilde{D}_i)$$

$$\xrightarrow{\text{归一化}}\; \boldsymbol{\theta}^{\text{cand}} \;\xrightarrow{\text{FedAdam}}\; \boldsymbol{\theta}^{(r+1)} \;\xrightarrow{\text{归一化+评估}}\; \text{进入下一轮}$$

**关键设计要点**：

1. **头实体互斥、尾实体共享**：划分仅保证头实体不跨客户端重复，尾实体天然重叠，导致实体嵌入表存在共享行，这是行级聚合需解决的核心矛盾。
2. **行出现次数加权**：聚合权重为实体/关系在本地正三元组中的出现次数 $c_{k,i}$，而非客户端三元组总量，使高频实体获得更大权重。
3. **零贡献行回退与有效行掩码协同**：式 (18) 让无贡献行回退至全局值，式 (24) 让 FedAdam 仅更新有效行，二者共同保护动态拓扑下未被训练的实体。
4. **两级延迟归一化**：边缘层仅产出未归一化的 $(S_{g,i},D_{g,i})$，直到云端融合后才 finalize，避免边缘过早归一化造成精度损失。

---

## 附录：研究假设、证据链状态与缺口（2026-11-20 增补）

> 本附录把训练/聚合流程放回整个研究假设中定位。完整全局视图见根目录 `README.md`；v5 提升归因见 `v5_vs_v3v4_提升原因分析.md`。

### A. 本文档覆盖的链路位置

本文档描述的是证据链的第④⑤段——"参与集合 → 行级聚合 → FedAdam → KGE 指标"。
它**不**覆盖第①②③段（TSMLG 建模、SnF 转发、拥塞→参与人数），那些由 MATLAB 侧（`Topo_opt/`、`TopoOptV2/`）生成 `.mat` 调度后，经 `HFLSnF_KG_v5/core/matlab_topology_schedule.py` 映射进训练流程。

### B. 关键边界声明

1. **Python 侧不模拟网络**：SnF/noSnF 的差异只体现为 MAT 调度中"哪些客户端本轮属于哪个边缘组"，队列、时延、丢包不在 Python 侧重算。论文中应写"调度复现（schedule replay）"，而非"网络仿真"。
2. **参与人数 ≠ 优化预算**：本地 3 epoch、Adam 每轮 reset、聚合为加权平均——更多客户端意味着"被平均的更新更多"，不等于"训练步数更多"。总数据暴露量、通信轮数、参与集合三者须分别报告（参见 `HFLSnF_KG_v5/reports/open_wn18rr_seed42_diagnosis_20261017`）。
3. **SnF vs noSnF 的对照原则**：若两臂活跃人数不同，必须增加"匹配活跃客户端数"或"匹配通信预算"的对照，否则不能把指标差异归因于 SnF 算法本身（`计划/plan.md` 阶段八）。
4. **零贡献行与动态拓扑**：式 (18) 的回退与式 (24) 的掩码保证"本轮未被任何客户端训练的实体行"不被误更新——这是动态参与拓扑下结果可信的前提，任何新聚合变体（如迟交感知聚合）都必须保持这两条性质。

### C. 与 IoA 叙事的接口

- 客户端 = 智能体/智能体群组；其局部知识子图 = 智能体掌握的知识（不要把 KG 实体说成智能体）。
- 边缘聚合 = 区域语义模型融合；云端 = 全局共享认知模型。
- 掉线 = 智能体知识缺席本轮；SnF 迟交 = 知识延迟到达。推荐术语：shared semantic model / hierarchical semantic model aggregation，避免把参数收敛直接称为"共识"。
