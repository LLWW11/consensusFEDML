# 在 HFLSnF_KG_v6 中引入 2WikiMultiHopQA 式多跳问答：可行度分析

> 范围：只做分析，**未改动任何现有代码**。所有数字来自本轮对仓库数据的只读探测与对 2Wiki 公开数据的实测。
> 环境：D:/Anaconda3/envs/lwpy37/python.exe（3.7.16 / torch 1.13.1+cu117）；探测脚本写在系统 TEMP，不落仓库。

---

## 0. 结论先行

**一句话：作为「IoA 叙事素材」可行度很高（结构证据比现有 FB15k-237 的统计更硬）；作为「换个数据集重跑一遍 HFLSnF」可行度很低（四个硬阻塞）；而真正空白的那个位置，不是 2Wiki，是「学习平面 × 执行平面」的接缝。**

分三档说：

| 方案 | 可行度 | 主要代价 |
|---|---|---|
| A. 直接把 2Wiki 当训练数据喂给 RotatE + HFLSnF | **≈ 0** | 证据子图不连通、名称空间对不上、答案是 yes/no |
| B. 用 2Wiki 的**题型模板**在 FB15k-237 上生成等价多跳查询 | **高** | 纯数据侧工作，不动模型；已测得生成容量充足 |
| C. 把「学习平面聚合」与「执行平面证据汇合」做成一个系统并测二者耦合 | **高，且是真空白** | 需要把 多跳协作推理/ 与 HFLSnF_KG_v6 接起来 |

文献风险先说清楚：**「垂直分区 + 多跳 KGQA」这个框已经被 FedV-KGQA 拿走了**（见 §4），B 和 C 必须绕开它。

---

## 1. 为什么 2Wiki 在结构上确实是好素材（实测）

用与 `core/topology.py` / `tasks/kge/graph_semantic_partition.py` 同构的口径切分 2000 条 2Wiki dev 的 evidences 三元组（**三元组归哪个 silo = 该三元组关系名的语义域**，即 `freebase_relation_domain` 的做法），得到 25 个 silo：

| 题型 | 单 silo 可凑齐 | 必须跨 silo | 跨 silo 率 | 平均涉及 silo 数 |
|---|---|---|---|---|
| comparison | 456 | 0 | **0.0000** | 1.00 |
| inference | 94 | 158 | 0.6270 | 1.63 |
| compositional | 0 | 850 | **1.0000** | 2.00 |
| bridge_comparison | 0 | 442 | **1.0000** | 2.00 |
| **合计** | **550** | **1,450** | **0.7250** | — |

对照仓库已有的 `多跳协作推理/` 工程（FB15k-237 实测）：

| 指标 | FB15k-237（现有工程） | 2Wiki（本轮实测） |
|---|---|---|
| 多跳可答率 | 51.85% | — |
| 正例中「全员可用也找不到单客户端见证」 | 71.83% | — |
| 跨 silo / 跨客户端率 | — | **72.50%** |
| 生来必然二跳的题型占比 | 无此概念 | **64.6%**（compositional + bridge_comparison），其中 **100%** 跨 silo 且**恰好 2 个 silo** |

**这条差异是本质性的：** FB15k-237 的 51.85% 是在任意度数图上**事后统计**出来的自然二跳；2Wiki 的 72.5% 是**数据集构造时就写在生成模板里**的二跳。对 IoA 叙事来说，后者的说服力强得多——「单代理原理上不可能完成」不再是观测结果，而是数据集的**定义**。

附加的干净性质（实测）：

- **silo 扇出只有两档**：{1 个 silo: 550 题, 2 个 silo: 1,450 题}。没有长尾扇出，实验可控。
- **每题的证据分摊极规整**：`(1,1)` 508 题、`(2,) `519 题、`(2,2)` 431 题 —— 绝大多数题目是「两个 silo 各出 1 或 2 条边」。
- **证据路径可闭合率 73.75%**（1,475/2,000，后一跳的头 = 前一跳的尾），与 72.5% 的跨域率互相印证。
- **bridge_comparison 是 2×2 网格**：331/431 条 4 三元组题目的 `(0→2, 1→3)` 双链都闭合。即它同时要求**两条并行链**各自跨域，最后再对两个日期做**比较**——天然是「检索 + 决策」两个平面叠在一起。

---

## 2. 为什么「直接引入」不可行（四个硬阻塞，都有实测）

### 阻塞 1 · 2Wiki 的证据子图根本不是一张知识图谱

把 2000 条 dev 的 4,761 条 distinct 证据三元组拼成图：

```
nodes 6680   edges 4761   mean_deg 1.42   max_deg 124
connected components 1924
largest component share 8.56%
```

1,924 个连通分量、最大分量只占 8.56%、平均度 1.42 —— 这是**「每题一个局部星型」的集合**，不是 HFLSnF 需要的可训练、可切分、可做 K 跳遍历的连通图。

要拿到真图就得去 Wikidata 物化。实测 WDQS 可达，但锚点实体的平均属性数是 **444.4**（Q1203 John Lennon 850、Q9682 670、Q42 665、Q6107 539……）。按 6,680 个实体 × 均值 444 估算，物化出来的子图量级在**百万三元组**，且实体名→Q-id 的解析本身就有损（见阻塞 2）。

### 阻塞 2 · 名称空间对不上，而且 2Wiki 的关系词表极窄

| 数据集 | 实体 id 形态 | 与 2Wiki 人类名可对齐率 | 2Wiki 35 个构造属性的命中 |
|---|---|---|---|
| FB15k-237 | **全部是 `/m/` Freebase MID**（14,541 个，无任何可读名称） | **0**（原理上无名称可比） | first13 **4/13**、second22 **9/22** |
| YAGO3-10 | 下划线人类名 | **17.03%**（205/1204） | first13 **0/13**、second22 **1/22** |
| DBpedia50 | 下划线人类名 | **4.0%**（48/1204） | first13 9/13、second22 8/22 |

2Wiki 2000 条 dev 汇总只有 **30 个关系**、4,761 条证据三元组；仓库里 FB15k-237 是 237 个关系、272,115 条训练边。**用 30 个关系去撑 37 客户端的语义域划分，退化成 25 个极不均衡的 silo**：director 25.0% + date 23.6% = 前两个占 48.6%，max/mean = **6.26**，最小 silo 只有 1 条边。

### 阻塞 3 · 名字→Q-id 的解析会引入不可忽视的噪声

用 Wikidata `wbsearchentities` 实测 60 个 2Wiki 实体名（含重试）：

```
成功调用 43 次：命中 42，未命中 1   → 解析率 97.67%
但 label 完全一致只有 36/42 = 85.71%
```

错配的例子是会破坏实验的：

- `America` → Q828（Americas，南北美洲）
- `American` → Q7976（American English，一种方言）
- `Canadian` → Q15752348（Canadian Journal of Public Health，一本期刊）
- `Blanche of Portugal` → Q4755558（Branca of Portugal，Huelgas 子爵夫人）

85.7% 的精确率意味着**每 7 个实体就有 1 个被接到错误的节点上**，而且错误偏向「同名类目/子串匹配」。这种噪声在单跳 KGE 里会被平滑掉，但在**跨 silo 路径拼接**里会直接制造假见证——而现有工程的 soundness 口径是 100%，一旦接进来就会崩。

### 阻塞 4 · 2Wiki 有一整类答案不是「检索」出来的，是「比较」出来的

实测答案形态：

| 题型 | 答案是证据节点 | 不是证据节点（yes/no 等） | 命中率 |
|---|---|---|---|
| compositional | 850 | 0 | **1.0000** |
| inference | 252 | 0 | **1.0000** |
| comparison | 330 | 126 | 0.7237 |
| bridge_comparison | 370 | 72 | 0.8371 |

yes/no 答案合计 **198/2000 = 9.9%**，全部落在 comparison 与 bridge_comparison 上。

现有的 `tasks/kge/evaluator.py`（`FilteredRankingEvaluator` + `metrics_from_ranks`，输出 mrr / mean_rank / hits@1,3,10）**只做 link prediction 排序，没有比较算子**。而 2Wiki 原始统计里 comparison 题型平均答案只有 1.58 词、bridge_comparison 的问题是 17.01 词对 2.01 词的答案——这是「读两跳再比大小」，不是「排序候选项」。

**含义：** 直接接进来会让 ~10% 的题目在方法上就答不了，且这不是调参能解决的。

---

## 3. 另外一个容易被忽略的细节：comparison 题型在联邦约束下其实是「本地题」

`comparison` 的跨 silo 率是 **0.0000**，425 条 2 三元组题目的两跳全部落在同一个关系域（`same_dom 425 / diff_dom 0`）。也就是说：

> **占 2Wiki 30.1%（57,989/192,606）的 comparison 题型，在这个切分下完全不需要协作。**

这对叙事是双刃的：一方面它给了你一个天然的控制组（「本可以本地答的题，联邦系统会不会反而答错」）；另一方面，如果你拿总体的 72.5% 去讲故事，审稿人会立刻指出其中 30% 的题是本地题，**72.5% 这个数字的分母需要说明**。

---

## 4. 文献撞车：这个框已经被占了

这是本轮最重要的风险发现，且都做了原文核实（curl 抓 arXiv API / PDF，不是二手摘要）。

### 4.1 FedV-KGQA 已经拿走了「垂直分区 + 多跳 KGQA」

- *FedV-KGQA: Multi-Hop Question Answering over Vertically Partitioned Knowledge Graphs*，Md Saikat Islam Khan Bappy & Oshani Seneviratne，**arXiv 2608.24846**，2026-08-25；同时是 **LNCS / ISWC 2026**（doi 10.1007/978-3-032-42015-2_22）。
- 原文定义：「organizations share entities but own disjoint sets of relations」——**和 HFLSnF 的 `freebase_relation_domain` 切分口径一字不差**。
- 原文机制：每个 silo 本地建图 + 训 KGE，服务器拼接各 silo 的实体视图、把问题锚到 topic entity、按相似度排序；「raw triples and relation parameters never leave each silo」。
- 原文关键句（PDF 已核实）：**"without any runtime inter-silo communication"** —— 他们**明确不做运行时跨 silo 通信**。
- 基准：MetaQA / PathQuestion / WebQSP。**不含 2Wiki。**

### 4.2 它的姊妹篇已经把你的「成本刻画」也算完了

- *Cost Characterization of Vertically Partitioned Federated Knowledge Graphs*，同两位作者，**arXiv 2609.13664** / CEUR-WS Vol-4322 paper_25。
- 提出五个指标：communication cost、candidate index size、**cross-silo path length (CSPL)**、load balance、query latency。
- CSPL 定义原文：「a hop crosses a silo boundary whenever two consecutive relations are assigned to different silos」——**这正是本轮 §1 里那个 72.5% 的度量**。
- 结论原文：「Three of the five prove to be determined by the graph and the silo count rather than by the partition, which reduces the design problem to two conflicting axes, cross-silo path length and load balance.」
- 对比四种分区策略、3/5/7 silo。

**这条最危险**：如果你打算做「按语义域切 silo → 测跨 silo 路径长度 → 发现局部性与负载均衡的权衡」，那**结论已经被发表了，而且是用同样的四个策略、同样的五个指标**。

### 4.3 2Wiki 在联邦场景下也已经被用过——但用的是文档 silo，不是关系 silo

- **FedMosaic**（arXiv 2602.05235，SIGIR'26，doi 10.1145/3805712.3809655）：federated RAG，按 topic-conditioned Dirichlet 把 **passage** 分成 non-IID silo，评测集含 **2WikiMultiHopQA**。
- **FedGRAG**（arXiv 2610.30728，ICLR 2027）：「Since they are designed for centralized settings, we construct federated scenarios」，含 HotpotQA / MuSiQue / **2Wiki**。

**这两个用的都是「文本段落」silo，不是「关系三元组」silo。** 所以严格来说：

> ✅ **2WikiMultiHopQA 从未被用作「KG 三元组垂直分区」的基准。**
> ❌ 但「把 2Wiki 放进联邦场景」这件事本身已经不是新的了。

---

## 5. 那么真正的空白在哪里

把 §1–§4 合起来看，空白不是 2Wiki，而是一个**两平面之间的接缝**：

| | 学习平面（慢） | 执行平面（快） |
|---|---|---|
| **FedV-KGQA / 2609.13664** | ✅ 做了（本地 KGE + 服务器拼接 embedding） | ❌ **明确不做**（"without any runtime inter-silo communication"） |
| **你的 多跳协作推理/** | ❌ 不做（只读已冻结检查点，零训练） | ✅ 做了（限时、带宽受限、跨组汇合、soundness 100%） |
| **接缝** | **空** | **空** |

这正是 `zOld/1.md` 里已经写好的两平面划分：

> 学习平面（慢时间尺度）→ HFL；执行平面（快时间尺度）→ 标签/概率/置信度聚合。

**没有任何一篇工作同时拥有这两半。** FedV-KGQA 把跨 silo 的一切都压进了「学到的 embedding 里」，因此它的多跳是**近似的、不可追溯的**（他们自己在 poster 里说「a single silo recovers little」，靠服务器融合救回来）；你的工程是**精确的、可审计的**（soundness 100%），但前提是已经有一份好的关系排序。而你的实测恰好量化了这条链的衰减：

> 宽条件下真实 B 被执行评分 **23.96%** → 被模型提名 **22.14%** → 完整路径按时回云 **8.07%**（损失 14.07pp）

**这句话就是接缝的问题陈述**：模型排序（学习平面）与协作投递（执行平面）之间，有 14 个百分点的损失谁也解释不了，因为从来没人把两半放进同一个系统测过。

---

## 6. 三条路线的具体建议

### 路线 A（不推荐）：直接把 2Wiki 当训练集

阻塞 1/2/4 各自独立致命，且修任何一个都要重造数据。**放弃。**

### 路线 B（推荐，成本最低）：用 2Wiki 的**题型模板**在 FB15k-237 上生成等价多跳查询

不动模型、不动分区，只在**查询侧**引入 2Wiki 的四种题型形状。已实测生成容量充足：

- **compositional**：抽样 6,000 个头实体，**5,976 个**存在「两个不同关系的二跳链」，候选关系对 3,898 种。头部关系对：`award → award_winner`（6,396）、`award → nominated_for`（5,378）、`genre → titles`（4,269）。
- **bridge_comparison（2×2 网格）**：在 FB15k-237 上找到 **2,462** 个「共享关系 r + 共享属性 a」的网格组合。样例：两个奖项获得者共享同一奖项，再用 `/people/person/gender` 或 `/people/person/nationality` 做比较维度。
- 属性维度可用：`/people/person/place_of_birth`、`/people/deceased_person/place_of_death`、`/people/person/gender`、`/people/person/nationality`、`/people/deceased_person/place_of_burial`。

**这条路线的好处在叙事上很实在**：它把「2Wiki 式的协作必要性」**搬到了已经跑通的 FB15k-237 上**，于是你能同时给出两组数——自然二跳的 51.85% 与模板化二跳的跨 silo 率——而**不需要**重建任何数据管线、也不需要碰 Wikidata。

代价：FB15k-237 的实体仍然是 MID，生成出来的「问题」只能是结构化查询，不能是自然语言问句。如果 IoA 叙事需要「可读的问题」，这是缺口。

### 路线 C（推荐，叙事最强）：做两平面接缝

把 `多跳协作推理/`（执行平面）与 `HFLSnF_KG_v6`（学习平面）接成一个系统，回答一个两者单独都答不了的问题：

> **学习平面的聚合质量，如何决定执行平面上完整见证的按时交付率？**

具体可测的量（都是现成的）：

1. 用现成的三臂 checkpoint（`hflsnf` / `hflnosnf` / `flnosnf`，results/ 里已有）分别驱动同一个执行平面，看 §5 那条 23.96% → 8.07% 的衰减曲线如何随学习平面的方法臂移动。
2. 用 `metadata` 里的 `d_J`、`Slack` 与 `candidate_source='index'` 的真实成本（deg_out(A) 均值 62.7、deg_in(X) 均值 565.9）做二维扫描。
3. 输出「共识指标」——`zOld/1.md` 里已经点名要补的 D_θ、Jensen–Shannon 输出分歧、共识比例 A(x)、共识熵 H(x)、错误共识率 R_wrong——**这条路线是唯一能自然产出这些指标的**。

**为什么这是最强的**：它同时绕开了 FedV-KGQA 的两个已占位（他们不做运行时通信；他们不测两平面耦合），而且**直接兑现了 `zOld/newIdea/后续研究方向.md` 里那句「通信契约仍是零」的自我诊断**。

---

## 7. 对 IoA 叙事的具体增益（可以直接写进论文的点）

沿用 `zOld/1.md` 已定的表述（「不将联邦学习等同于 IoA 中的全部共识过程……共享模型为执行阶段的任务级决策共识提供共同的知识基础」），2Wiki 能补的恰好是这句话缺的那块**证据**：

1. **「协作不是设计选择，是任务定义」** —— 64.6% 的 2Wiki 题目在构造上就必然跨 2 个 silo。这句话让两平面划分从「框架偏好」变成「数据集强迫」。
2. **「本地题 vs 协作题」有天然对照** —— comparison 题型 100% 本地（跨 silo 率 0.0000），可以当作「共识机制的零假设组」。
3. **两平面的损失可分离** —— §5 的 23.96% → 22.14% → 8.07% 把「模型排序」与「协作投递」拆成了两个独立可报的数，这是 IoA 论文里最缺的那种分解。
4. **soundness 100% 是 IoA 的执行平面独有的卖点** —— FedV-KGQA 的近似融合给不出这个。

---

## 8. 未验证项（写进论文前必须补）

- **没有做端到端实验**：2Wiki 证据图 → 联邦 RotatE → 多跳检索，本轮只做结构度量。
- **没有物化 Wikidata 全图**：WDQS 可达（实测返回正常 JSON），但没跑全量抽取；平均出度 444.4 是 10 个锚点的测量，不代表全体。
- **名字→Q-id 解析只测了 60 个**，其中 17 个因限流失败未计入；85.71% 的精确率是这 42 个的统计，样本小。
- **2Wiki 的 4 三元组 comparison 形态在「每条边恰好一个客户端持有」下的四 silo 协同**没有单独量化（§1 只按关系域算了 2 silo）。
- **FedV-KGQA 的完整实验数字**未取（只核了 abstract + 机制段），它的 three benchmarks 准确率具体多少没抄下来。
- **2Wiki 官方 split 规模**用的是论文 Table 1 的数字（192,606 / dev 12,576 / test 12,576），本地只是 2000 条镜像抽样，比例同量级但非官方。

---

## 9. 一页速览

```
引进 2Wiki 本身           → 不可行（4 个硬阻塞）
用 2Wiki 题型重塑查询      → 可行，成本低，叙事够用（路线 B）
做学习平面 × 执行平面接缝   → 可行，且是唯一真空白（路线 C）
照抄「垂直分区 + 跨 silo 路径」 → 已被 FedV-KGQA / 2609.13664 发表，不要碰
```
