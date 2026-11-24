---
title: 联邦知识图谱嵌入（Federated KGE）论文清单
topic: Federated Knowledge Graph Embedding / Federated KGC
last_updated: 2026-11-23
citation_source: OpenAlex
status: living-document
---

# 联邦知识图谱嵌入（Federated KGE）论文清单

> 维护说明：本文件按“引用量降序”组织主清单，另设“时间倒序”前沿区。新增论文时请同步更新三处：①概览表 ②条目详情 ③时间线与 BibTeX 附录。
> 引用量取自 **OpenAlex**（检索日期 2026-11-23）。Google Scholar 数值通常更高，跨源排序可能有小幅差异。

## 0. 阅读路径速查

| 目的 | 建议顺序 |
|---|---|
| 快速上手 | FedE → FedR → FedLU |
| 安全 / 隐私方向 | FedR（重建攻击）→ DP-Flames（推断攻击）→ Poisoning（投毒）→ Untargeted Poisoning（2026） |
| 工程落地（通信 / 存储） | FedR → FedS（Top-K 稀疏化）→ FedKD（低维蒸馏）→ Compositional FKGE |
| 异构与非对齐 | FedLU（互蒸馏）→ PFedEG（个性化）→ UniFE（无对齐） |

**命名易混**：`FKGE` 既是通用缩写，也是 Peng et al. (CIKM'21) 的专有框架名；FedE 系列论文也常自称 FKGE 方法。检索时优先用论文标题全称。

---

## 1. 概览表：按引用量降序

| # | 论文（简称） | 年份 · 会议 / 期刊 | 引用 | 方向标签 | 链接 |
|---:|---|---|---:|---|---|
| 1 | Differentially Private FKGE（FKGE） | 2021 · CIKM | 130 | 跨域、P2P、DP | [arXiv](https://arxiv.org/abs/2105.07615) · [DOI](https://doi.org/10.1145/3459637.3482252) |
| 2 | FedE | 2021 · IJCKG | 127 | 基线、实体嵌入聚合 | [arXiv](https://arxiv.org/abs/2010.12882) · [DOI](https://doi.org/10.1145/3502223.3502233) |
| 3 | FedLU | 2023 · WWW | 118 | 异构、互蒸馏、遗忘 | [arXiv](https://arxiv.org/abs/2302.02069) · [DOI](https://doi.org/10.1145/3543507.3583305) |
| 4 | FedEC | 2022 · KBS | 68 | 对比学习、异构 | [DOI](https://doi.org/10.1016/j.knosys.2022.109459) |
| 5 | FedR | 2022 · EMNLP Findings | 61 | 重建攻击、关系嵌入聚合 | [arXiv](https://arxiv.org/abs/2203.09553) · [DOI](https://doi.org/10.18653/v1/2022.findings-emnlp.43) |
| 6 | FedCKE | 2022 · IEEE TBD | 46 | 跨域、加密对齐 | [DOI](https://doi.org/10.1109/tbdata.2022.3205705) |
| 7 | Meta-KG Extrapolation | 2022 · IJCAI | 43 | 元学习、归纳、冷启动 | [DOI](https://doi.org/10.24963/ijcai.2022/273) |
| 8 | DP-Flames | 2023 · WWW | 33 | 推断攻击、差分隐私 | [arXiv](https://arxiv.org/abs/2304.02932) · [DOI](https://doi.org/10.1145/3543507.3583450) |
| 9 | FedEAN | 2024 · IEEE TKDE | 29 | 负采样、GAN、推理 | [DOI](https://doi.org/10.1109/tkde.2024.3464516) |
| 10 | GFedKG | 2024 · KBS | 21 | GNN、邻居特征传输 | [DOI](https://doi.org/10.1016/j.knosys.2024.112290) |
| 11 | FLEST | 2023 · ICDM | 18 | 张量分解、潜在字典共享 | [arXiv](https://arxiv.org/abs/2311.10341) · [DOI](https://doi.org/10.1109/icdm58522.2023.00175) |
| 12 | Poisoning Attack on FKGE | 2024 · WWW | 15 | 投毒、影子模型 | [DOI](https://doi.org/10.1145/3589334.3645422) |
| 13 | IoT Privacy-Preserving KGE | 2026 · ACM TOIT | 15 | 应用、IoT、结构保留 | [DOI](https://doi.org/10.1145/3747351) |
| 14 | Membership Inference + 个性化 DP | 2024 · IEEE TDSC | 10 | 成员推断、个性化 DP | [DOI](https://doi.org/10.1109/tdsc.2024.3522025) |

---

## 2. 条目详情

> 统一格式：**问题 → 做法 → 结论 → 备注（代码 / 局限 / 核对状态）**

### 1. Differentially Private Federated Knowledge Graphs Embedding（FKGE）
- **作者**：Hao Peng, Haoran Li, Yangqiu Song, Vincent Wenchen Zheng 等
- **发表**：CIKM 2021 · 2021-10-26 · 引用 130
- **问题**：多张跨域 KG 之间，集中式嵌入既用不上彼此的领域知识，也无法扩展。
- **做法**：去中心化的**异步 P2P** 框架（无中心服务器）；两两 KG 之间用**对抗生成**把相同实体、关系翻译到接近的嵌入空间；再加隐私保护网络结构，保证原始数据不泄露。
- **结论**：在 11 张 KG 上验证了可扩展性与有效性。
- **备注**：与 #5 FedR 的路线差异在于共享的是“对齐后的嵌入映射”而非原始实体嵌入。

### 2. FedE: Embedding Knowledge Graphs in Federated Setting
- **作者**：Mingyang Chen, Wen Zhang, Zonggang Yuan, Yantao Jia, Huajun Chen
- **发表**：IJCKG 2021 · 2021-12-06 · 引用 127
- **问题**：KG 数据孤岛，各方希望互相补全又不暴露原始图。
- **做法**：首次把 KG 补全形式化为联邦学习问题。客户端本地训练 KGE，服务器**只聚合共享实体的 embedding**（FedAvg 式均值），关系嵌入不共享。
- **结论**：确立了本领域的标准基线与实验范式（FB15k-237、WN18RR 等）。
- **备注**：三个被后续反复攻击的弱点：①必须有实体对齐；②共享实体嵌入会泄露关系信息；③非 IID 下取均值有偏。

### 3. Heterogeneous Federated Knowledge Graph Embedding Learning and Unlearning（FedLU）
- **作者**：Xiangrong Zhu, Guangyao Li, Wei Hu
- **发表**：WWW 2023 · 2023-04-30 · 引用 118
- **问题**：数据异构导致本地最优与全局收敛漂移；以及“知识遗忘”需求。
- **做法**：**双向互蒸馏**（本地知识蒸馏到全局，全局知识再吸收回本地）缓解漂移；遗忘方法借鉴认知神经科学的**倒摄干扰 + 被动衰减**，擦除特定知识并传播到全局。
- **结论**：少有的同时覆盖“学习 + 遗忘”的 FKGE 框架。
- **备注**：代码 [nju-websoft/FedLU](https://github.com/nju-websoft/FedLU)；数据集 FB15k-237-C3/C5/C10 被后续工作广泛复用。

### 4. Federated Knowledge Graph Completion via Embedding-Contrastive Learning（FedEC）
- **作者**：Mingyang Chen, Wen Zhang, Zonggang Yuan, Yantao Jia, Huajun Chen
- **发表**：Knowledge-Based Systems 2022 · 引用 68（S2 计 59）
- **问题**：本地模型在异构数据上偏离全局共识。
- **做法**：在**本地训练中引入对比学习**，以全局聚合嵌入为参照拉近正例、推远负例，约束本地更新方向。
- **备注**：⚠️ 摘要原文被出版社反爬拦截，做法描述依据后续论文（如 DFedKG）的引用总结；结论方向可靠，细节请以原文为准。

### 5. Efficient FL on KGs via Privacy-preserving Relation Embedding Aggregation（FedR）
- **作者**：Kai Zhang, Yu Wang, Hongyi Wang, Lifu Huang, Carl Yang, Xun Chen, Lichao Sun
- **发表**：Findings of EMNLP 2022 · 引用 61
- **问题**：FedE 共享实体嵌入会泄露隐私。
- **做法**：先提出 **KG 重建攻击**——已知实体嵌入即可推断某客户内部是否存在特定关系三元组，实证 FedE 的泄露真实存在；再把共享对象从**实体嵌入换成关系嵌入**。
- **结论**：关系数量远少于实体，泄露面更小且通信量显著下降；在 5 种 KGE 模型 × 3 个数据集上效果与 FedE 接近。
- **备注**：代码 [taokz/FedR](https://github.com/taokz/FedR)。

### 6. FedCKE: Cross-Domain Knowledge Graph Embedding in Federated Learning
- **作者**：Wei Xiao Huang, Jia Liu, Tianrui Li, Shenggong Ji 等
- **发表**：IEEE Transactions on Big Data 2022 · 引用 46
- **问题**：跨域 KG 之间的实体 / 关系对齐怎么做且不泄露。
- **做法**：借用**纵向联邦学习的加密样本对齐**，在双方不暴露三元组结构与额外实体关系的前提下求出交集；服务器按关联聚合相同实体 / 关系嵌入，并结合参数聚合。
- **备注**：同一作者团队后续延展出 FedMDKGE（时序）等工作。

### 7. Meta-Learning Based Knowledge Extrapolation for KGs in the Federated Setting
- **作者**：Mingyang Chen 等
- **发表**：IJCAI 2022 · 引用 43
- **问题**：已有 KG 上训练的模型，如何快速嵌入一个含**未见实体与关系**的新 KG。
- **做法**：元学习设定——在已有 KG 上采样任务以模拟“新图链接预测”，元训练一个 GNN，使其仅凭结构信息就能为新组件生成嵌入。
- **结论**：优于归纳式 KGE 与直接套用传统 KGE 的基线。
- **备注**：联邦 KGE 中少见的**归纳 / 冷启动**视角。

### 8. Quantifying and Defending against Privacy Threats on FKGE（DP-Flames）
- **作者**：Yuke Hu, Wei Liang, Ruofan Wu, Kai Xiao 等
- **发表**：WWW 2023 · 引用 33
- **做法**：攻击端提出**三种新的推断攻击**，可从受害客户端推断三元组是否存在；防御端提出 **DP-Flames**，用实体分桶 + 私有选择（private selection）在同等隐私预算下换取更好的隐私—效用权衡。
- **备注**：首次对 FKGE 隐私威胁做“攻击 + 防御”的双向系统研究。

### 9. FedEAN: Entity-Aware Adversarial Negative Sampling for FedKGR
- **作者**：Lingyuan Meng, Ke Liang, Hao Yu, Yue Liu 等
- **发表**：IEEE TKDE 2024 · 引用 29
- **问题**：联邦 KG 推理中随机替换实体产生大量“假负例”，导致损失为零、训练信号弱。
- **做法**：首次把 **GAN** 引入联邦 KG 负采样（生成器 + 判别器联合训练），并做实体感知的自适应采样（按实体表示相似度调整）。
- **备注**：**plug-and-play**，可直接挂到现有 FedKGR 框架上。

### 10. GFedKG: GNN-based Federated Embedding Model for KGC
- **作者**：Yuzhuo Wang, Hongzhi Wang, Xianglong Liu, Yu Yan
- **发表**：Knowledge-Based Systems 2024 · 引用 21
- **问题**：前人忽略 KG 之间在**结构拓扑**上的互补性，且强制对齐重叠实例会束缚各客户模型的灵活性。
- **做法**：传输**邻居特征而非实体嵌入本身**（更隐私友好）；用上下文感知 GNN + 上下文增强评分函数做自适应聚合；并处理 KG 的低同质性（low-homophily）。
- **备注**：首个 GNN-based 联邦多图补全框架。

### 11. Federated KGC via Latent Embedding Sharing and Tensor Factorization（FLEST）
- **作者**：Maolin Wang, Dun Zeng, Zenglin Xu, Ruocheng Guo 等
- **发表**：ICDM 2023 · 引用 18
- **问题**：动机直接列出三条——FedE 有泄露风险、FedR 在关系重叠极少时优化退化、“FKGE” 计算开销大且存在模式坍缩。
- **做法**：用**联邦张量分解**分解嵌入矩阵，只共享**潜在字典嵌入**以降低隐私风险。
- **结论**：在效果与隐私之间取得更均衡的折中。

### 12. Poisoning Attack on Federated Knowledge Graph Embedding
- **作者**：Enyuan Zhou, Song Guo, Zhixiu Ma, Zicong Hong 等
- **发表**：WWW 2024 · 引用 15
- **问题**：FKGE 的投毒攻击此前无人研究；难点是攻击者拿不到受害者 KG，无法直接注入脏数据。
- **做法**：①用新的 **KG 组件推断攻击**猜出受害者的目标关系；②本地用脏数据训练 **shadow model**；③通过聚合过程做**优化后的动态投毒**，迫使受害者预测指定假事实。
- **备注**：首个把 FKGE 投毒系统化的框架。

### 13. Enhancing Privacy-Preserving KGE with Federated Learning for IoT Services
- **作者**：Hongliang Sun, Xiaofeng Bi, Zhiying Tu 等
- **发表**：ACM Transactions on Internet Technology · 2026-01-15 · 引用 15
- **问题**：IoT 设备侧 KG 数据不能集中采集；已有 FKGE 方法难以保留实体间的固有图结构。
- **做法**：在联邦框架下加强结构保留与分布式可扩展性，面向知识驱动的 IoT 下游应用。
- **备注**：代表“领域应用化”方向。

### 14. Privacy Risks of FKGE: Membership Inference Attacks and Personalized DP Defense
- **作者**：Yuke Hu, Yang Wang, Jian Lou 等
- **发表**：IEEE TDSC · 2024-12-24 · 引用 10
- **做法**：针对 FKGE 的新**成员推断攻击**；防御从“全局统一 DP”升级为**个性化差分隐私**——按客户端分配不同隐私预算，缓解统一加噪的效用损失。
- **备注**：与 #8 同一作者线，是 2024–2026 的延伸。

---

## 3. 前沿区：按时间倒序（2024–2026）

| 时间 | 论文 | 引用 | 关键点 | 链接 |
|---|---|---:|---|---|
| 2026-04 | Unveiling and Mitigating Untargeted Poisoning Attacks on FKGE（WWW'26） | 5 | 首个**无目标**投毒研究；数据级与嵌入级共三种攻击 + 缓解方案 | [DOI](https://doi.org/10.1145/3774904.3792117) |
| 2026-01 | IoT Privacy-Preserving KGE（ACM TOIT） | 15 | 面向 IoT 的结构保留（同 #13） | [DOI](https://doi.org/10.1145/3747351) |
| 2025-07 | Communication-Efficient FKGE with Entity-Wise Top-K Sparsification（FedS） | 9 | 上传只传变化最大的 Top-K 实体嵌入，下载做**个性化聚合** | [arXiv](https://arxiv.org/abs/2406.13225) · [DOI](https://doi.org/10.1016/j.knosys.2025.114147) |
| 2025-06 | DFedKG: Diffusion-Based Federated KGC | 5 | 用**扩散模型**应对不同源 KG 的连接类型异构，摆脱统一评分函数 | [DOI](https://doi.org/10.1007/s41019-025-00292-z) |
| 2025-06 | MMFeD3-HidE: Federated **Multimodal** KGC | — | 提出 FedMKGC 新任务；超模态插补扩散 + 双重蒸馏 | [arXiv](https://arxiv.org/abs/2506.22036) |
| 2025-06 | FedMDKGE: Multi-granularity Dynamic KGE in FL | 4 | 首次把**时序动态 KG**的多粒度时间信息与联邦结合 | [DOI](https://doi.org/10.1007/s44196-025-00878-5) |
| 2025-06 | A Federated Compositional KGE for Communication Efficiency | 0 | 组合式嵌入，削减全局模型聚合开销 | [DOI](https://doi.org/10.1016/j.knosys.2025.113873) |
| 2025-01 | PFedEG: Personalized FKGE with Client-Wise Relation Graph | 12 | 批评“全客户端取均值”，改用**客户端关系图**学习个性化聚合权重 | [arXiv](https://arxiv.org/abs/2406.11943) · [DOI](https://doi.org/10.1007/s10489-024-06211-5) |
| 2024-11 | Unaligned Federated KG Embedding（UniFE, ISWC'24） | 4 | 去掉“必须实体对齐”假设；用**基边**建模通用结构，结构与语义双模块编码 | [DOI](https://doi.org/10.1007/978-3-031-77844-5_10) · [代码](https://github.com/deyu-chen/UniFE) |
| 2024-08 | Low-Dimensional FKGE via Knowledge Distillation（FedKD） | 4 | 轻量蒸馏组件，低维嵌入逼近高维效果，降存储与传输 | [arXiv](https://arxiv.org/abs/2408.05748) |

**补充线索（尚未逐条核实摘要，仅记录）**

| 时间 | 论文 | 链接 |
|---|---|---|
| 2024 | Federated Knowledge Graph Unlearning via Diffusion Model | [arXiv](https://arxiv.org/abs/2403.08554) · [DOI](https://doi.org/10.1007/978-981-97-7235-3_18) |
| 2025 | Parameter-Efficient Federated KG Embedding Learning and Unlearning | [DOI](https://doi.org/10.1007/978-3-032-09527-5_25) |
| 2025 | ALPPA: Accuracy-Lossless Privacy-Preserving Aggregation for Federated KGC | [DOI](https://doi.org/10.1016/j.neucom.2025.129693) |
| 2026 | Hyper-modal Imputation Diffusion Embedding w/ Dual-Distillation for Fed Multimodal KGC（TMM） | [DOI](https://doi.org/10.1109/tmm.2026.3705201) |

---

## 4. 时间线与脉络判断

```
2021  FedE ──────────────── 确立范式（聚合实体嵌入）
      FKGE(CIKM) ────────── 跨域 P2P + DP
2022  FedR ──────────────── 重建攻击：共享实体嵌入不安全 → 改共享关系嵌入
      FedEC ─────────────── 对比学习抑制异构
      FedCKE ────────────── 加密对齐（纵向 FL）
      Meta-Extrapolation ── 归纳 / 冷启动
2023  FedLU ─────────────── 互蒸馏 + 遗忘
      DP-Flames ─────────── 推断攻击 + DP 防御
      FLEST ─────────────── 张量分解，降泄露
2024  Poisoning ─────────── 投毒（有目标）
      FedEAN ────────────── 负采样质量
      GFedKG ────────────── GNN + 邻居特征传输
      UniFE ─────────────── 无对齐
      FedKD ─────────────── 低维蒸馏
2025  FedS / PFedEG / DFedKG / FedMDKGE / MMFeD3-HidE / Compositional
      → 通信效率、个性化、扩散模型、多模态、时序
2026  Untargeted Poisoning ─ 无目标投毒；IoT 应用落地
```

**三条观察**

1. **主线演进**：FedE 确立范式 → FKGE 扩到跨域 P2P → FedR / DP-Flames / Poisoning 连续证明“共享实体嵌入不安全” → 2023–2024 转向异构、通信、非对齐、负采样等工程问题 → 2025–2026 走向多模态、动态时序、扩散模型与新攻击面。
2. **可见空白**：本轮检索**未找到专门的 FKGE 综述**（最接近的是 federated graph learning 综述 10.1145/3575637.3575644）。若计划做综述型工作，这是一个切入点。
3. **评估口径不统一**：各文的“通信量”与“隐私”度量方式差异很大（有的报上传参数量、有的报轮数；隐私有的用攻击成功率、有的用 ε），横向比较需谨慎。

---

## 5. 核对状态说明

| 状态 | 论文 | 说明 |
|---|---|---|
| ✅ 摘要原文已核对 | #1 #2 #3 #5 #7 #8 #11 #12 #13 #14；前沿区 FedS / DFedKG / PFedEG / MMFeD3-HidE / GFedKG | arXiv 摘要页或 OpenAlex 摘要字段 |
| ✅ 官方页面核实 | #10 GFedKG、PFedEG、UniFE | 作者主页 / Springer 摘要页 |
| ⚠️ 依据二次引用 | #4 FedEC | 出版社反爬，做法描述取自后续论文的引用总结 |
| ⚠️ 仅标题与元数据 | 第 3 节“补充线索”表全部 | 未取到摘要，未做判断 |

---

## 6. 新增条目模板

新增论文时复制以下模板，并在概览表、时间线、BibTeX 三处同步。

```
### N. <论文标题（简称）>
- **作者**：
- **发表**：<会议 / 期刊> · <YYYY-MM-DD> · 引用 <N>
- **问题**：
- **做法**：
- **结论**：
- **备注**：代码 / 局限 / 核对状态
```

---

## 附录 A：BibTeX

```bibtex
@inproceedings{peng2021dpfkge_cikm,
  title     = {Differentially Private Federated Knowledge Graphs Embedding},
  author    = {Peng, Hao and Li, Haoran and Song, Yangqiu and Zheng, Vincent Wenchen and others},
  booktitle = {Proceedings of the 30th ACM International Conference on Information and Knowledge Management (CIKM)},
  year      = {2021},
  doi       = {10.1145/3459637.3482252}
}

@inproceedings{chen2021fede,
  title     = {FedE: Embedding Knowledge Graphs in Federated Setting},
  author    = {Chen, Mingyang and Zhang, Wen and Yuan, Zonggang and Jia, Yantao and Chen, Huajun},
  booktitle = {Proceedings of the 10th International Joint Conference on Knowledge Graphs (IJCKG)},
  year      = {2021},
  doi       = {10.1145/3502223.3502233}
}

@inproceedings{zhu2023fedlu,
  title     = {Heterogeneous Federated Knowledge Graph Embedding Learning and Unlearning},
  author    = {Zhu, Xiangrong and Li, Guangyao and Hu, Wei},
  booktitle = {Proceedings of the ACM Web Conference (WWW)},
  year      = {2023},
  doi       = {10.1145/3543507.3583305}
}

@article{chen2022fedec,
  title   = {Federated knowledge graph completion via embedding-contrastive learning},
  author  = {Chen, Mingyang and Zhang, Wen and Yuan, Zonggang and Jia, Yantao and Chen, Huajun},
  journal = {Knowledge-Based Systems},
  volume  = {252},
  pages   = {109459},
  year    = {2022},
  doi     = {10.1016/j.knosys.2022.109459}
}

@inproceedings{zhang2022fedr,
  title     = {Efficient Federated Learning on Knowledge Graphs via Privacy-preserving Relation Embedding Aggregation},
  author    = {Zhang, Kai and Wang, Yu and Wang, Hongyi and Huang, Lifu and Yang, Carl and Chen, Xun and Sun, Lichao},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP},
  year      = {2022},
  doi       = {10.18653/v1/2022.findings-emnlp.43}
}

@article{huang2022fedcke,
  title   = {FedCKE: Cross-Domain Knowledge Graph Embedding in Federated Learning},
  author  = {Huang, Wei Xiao and Liu, Jia and Li, Tianrui and Ji, Shenggong and others},
  journal = {IEEE Transactions on Big Data},
  year    = {2022},
  doi     = {10.1109/TBDATA.2022.3205705}
}

@inproceedings{chen2022meta,
  title     = {Meta-Learning Based Knowledge Extrapolation for Knowledge Graphs in the Federated Setting},
  author    = {Chen, Mingyang and Zhang, Wen and Yao, Zhen and Chen, Xiangnan and others},
  booktitle = {Proceedings of the 31st International Joint Conference on Artificial Intelligence (IJCAI)},
  year      = {2022},
  doi       = {10.24963/ijcai.2022/273}
}

@inproceedings{hu2023dpflames,
  title     = {Quantifying and Defending against Privacy Threats on Federated Knowledge Graph Embedding},
  author    = {Hu, Yuke and Liang, Wei and Wu, Ruofan and Xiao, Kai and others},
  booktitle = {Proceedings of the ACM Web Conference (WWW)},
  year      = {2023},
  doi       = {10.1145/3543507.3583450}
}

@article{meng2024fedean,
  title   = {FedEAN: Entity-Aware Adversarial Negative Sampling for Federated Knowledge Graph Reasoning},
  author  = {Meng, Lingyuan and Liang, Ke and Yu, Hao and Liu, Yue and others},
  journal = {IEEE Transactions on Knowledge and Data Engineering},
  year    = {2024},
  doi     = {10.1109/TKDE.2024.3464516}
}

@article{wang2024gfedkg,
  title   = {GFedKG: GNN-based federated embedding model for knowledge graph completion},
  author  = {Wang, Yuzhuo and Wang, Hongzhi and Liu, Xianglong and Yan, Yu},
  journal = {Knowledge-Based Systems},
  volume  = {301},
  pages   = {112290},
  year    = {2024},
  doi     = {10.1016/j.knosys.2024.112290}
}

@inproceedings{wang2023flest,
  title     = {Federated Knowledge Graph Completion via Latent Embedding Sharing and Tensor Factorization},
  author    = {Wang, Maolin and Zeng, Dun and Xu, Zenglin and Guo, Ruocheng and others},
  booktitle = {IEEE International Conference on Data Mining (ICDM)},
  year      = {2023},
  doi       = {10.1109/ICDM58522.2023.00175}
}

@inproceedings{zhou2024poisoning,
  title     = {Poisoning Attack on Federated Knowledge Graph Embedding},
  author    = {Zhou, Enyuan and Guo, Song and Ma, Zhixiu and Hong, Zicong and others},
  booktitle = {Proceedings of the ACM Web Conference (WWW)},
  year      = {2024},
  doi       = {10.1145/3589334.3645422}
}

@article{sun2026iot,
  title   = {Enhancing Privacy-Preserving Knowledge Graph Embeddings with Federated Learning for IoT Services},
  author  = {Sun, Hongliang and Bi, Xiaofeng and Tu, Zhiying},
  journal = {ACM Transactions on Internet Technology},
  year    = {2026},
  doi     = {10.1145/3747351}
}

@article{hu2024membership,
  title   = {Privacy Risks of Federated Knowledge Graph Embedding: New Membership Inference Attacks and Personalized Differential Privacy Defense},
  author  = {Hu, Yuke and Wang, Yang and Lou, Jian and others},
  journal = {IEEE Transactions on Dependable and Secure Computing},
  year    = {2024},
  doi     = {10.1109/TDSC.2024.3522025}
}

@inproceedings{jiang2026untargeted,
  title     = {Unveiling and Mitigating Untargeted Poisoning Attacks on Federated Knowledge Graph Embedding},
  author    = {Jiang, Wenzheng and Liang, Ke and Huang, Wenke and others},
  booktitle = {Proceedings of the ACM Web Conference (WWW)},
  year      = {2026},
  doi       = {10.1145/3774904.3792117}
}

@article{zhang2025feds,
  title   = {Communication-efficient federated knowledge graph embedding with entity-wise top-K sparsification},
  author  = {Zhang, Xiaoxiong and Zeng, Zhiwei and Zhou, Xin},
  journal = {Knowledge-Based Systems},
  year    = {2025},
  doi     = {10.1016/j.knosys.2025.114147}
}

@article{zhao2025dfedkg,
  title   = {DFedKG: Diffusion-Based Federated Knowledge Graph Completion},
  author  = {Zhao, Chao and Cheng, Yurong and Li, Boyang and others},
  journal = {Data Science and Engineering},
  year    = {2025},
  doi     = {10.1007/s41019-025-00292-z}
}

@article{zhang2025pfedeg,
  title   = {Personalized federated knowledge graph embedding with client-wise relation graph},
  author  = {Zhang, Xiaoxiong and Zeng, Zhiwei and Zhou, Xin},
  journal = {Applied Intelligence},
  year    = {2025},
  doi     = {10.1007/s10489-024-06211-5}
}

@inproceedings{chen2024unife,
  title     = {Unaligned Federated Knowledge Graph Embedding},
  author    = {Chen, Deyu and Zhu, Hong and Gu, Jinguang and Chen, Rusi and Xie, Meiyi},
  booktitle = {The Semantic Web -- ISWC 2024},
  year      = {2024},
  doi       = {10.1007/978-3-031-77844-5_10}
}
```
