V2 只是在根目录的固定 A5之上加了一层**动态选边**，所以本文的重点是这一层新增逻辑，对固定 A5 只做衔接性回顾。

---

# 〇、术语表

| 中文名称         | 英文/代码名           | 符号                      | 含义                                                     |
| ---------------- | --------------------- | ------------------------- | -------------------------------------------------------- |
| 初始固定边缘集合 | `fixed` / `RelaySet`  | $\mathcal R_0$            | 实验给定的固定边缘集，如 TA2 的 20 个节点                |
| 候选池           | `pool`                | $\mathcal P$              | $\mathcal R_0$ ∪ 物理上到云 1~4 跳的节点                 |
| 当前预约方案     | `best`                | $S$                       | 完整解：边缘集合 + 每条边缘的回云预约 + 客户端接入流     |
| 边缘的物理节点   | `relay`               | $r$                       | 被选中承担聚合的物理节点                                 |
| 回云收集口       | `ReadyNode`           | $r@t$                     | 边缘开始聚合/发出代表流的时空节点                        |
| 到云时间片       | `ArrivalLayer`        | $\eta_r$                  | 代表流首次到达云端的时间片                               |
| 代表流路径       | `PathEdges`           | $P_r$                     | 预约占用的时空弧序列（含通信弧和等待弧）                 |
| 全候选放宽上界   | `UpperAll`            | $UB_{\text{all}}$         | 整个候选池都放开时的接入人数上界                         |
| 当前集合放宽上界 | `upper`               | $UB(\mathcal R)$          | 当前边缘集合放开时的接入人数上界                         |
| 最小割源侧       | `side` / `sourceSide` | $\mathcal S_{\text{cut}}$ | 当前放宽网络最大流的残量图里从源可达的时空节点           |
| 局部上界         | `Bound`               | $B(\cdot)$                | 局部束搜索中某个部分/完整局部预约的接入人数上界          |
| 冻结             | freeze                | —                         | 不被本次动作触碰、原样保留并预先扣容量的旧预约           |
| 脏集合           | `local`               | $\mathcal D$              | 本次动作中要重新决策的边缘：新节点 + 最多 3 个冲突旧边缘 |
| 增开动作         | Open                  | —                         | 新节点直接加入当前集合                                   |
| 替换动作         | Swap                  | —                         | 新节点加入，同时移除一个旧边缘                           |
| 重放精化         | `replay` / `refine`   | —                         | 用完整求解器校验入选预约、求 MCMF、再做提前到云          |
| 局部预算         | `MaxDynamicFlowCalls` | —                         | 整个快照两轮迭代共用的普通最大流调用上限                 |

---

# 一、为什么需要 V2：固定 A5 的局限

## 1.1 固定 A5 已经解决的问题

`0000Notice.md` 讲的是 **固定边缘集合上的 A5**：

```
贪心预约 reserve_uplinks
      ↓
束搜索 search_relay_reservations（BeamWidth=12, PathsPerLayer=2）
      ↓
接入 MCMF（mcmf_ssp，逐次最短路增广）
      ↓
提前到云（保名单、保有效组数的截止时间片试探）
```

这套 A5 的决策范围里，**哪些物理节点可以当边缘是写死的**（`settings.EdgeSet`）。束搜索只在"这 6/20 个边缘各自选哪个收集口、哪条回云路径"上做组合优化

## 1.2 固定集合带来的天花板

固定集合下 A5 做到最优，并不等于全网络下最优，原因：

1. **覆盖原因**：某个未交付客户端离固定边缘太远/路径被占满，但如果它自己或它旁边的物理节点充当边缘，它能立刻接入；
2. **容量原因**：多启用一个边缘要多占一条回云路径的容量，固定集合里的某些边缘反而在争用饱和弧，换掉它们（或干脆不启用）能让接入人数更多

V2 的做法就是：**把"哪些物理节点是边缘"也变成可搜索的决策**，同时满足三条硬约束：

- **保底**：结果人数永远 $\ge$ 固定固定边缘节点（初始就在 `base` 上改进，只接受严格增员）；
- **可控开销**：动态搜索的普通最大流消耗有统一预算 `MaxDynamicFlowCalls = 200`；
- **不破坏正确性**：最终入选方案要经过完整求解器重放（结构校验 + 接入 MCMF + 提前到云保护），不能只信局部搜索里的上界。

## 1.3 一个真实快照的引子

TA2，$U=0.8$，seed 20260987，$L=8$，Duration = 200、：

| 臂      | 参与人数    | 有效组数 | 最晚到云 | 是否达全候选上界                       |
| ------- | ----------- | -------- | -------- | -------------------------------------- |
| 固定 A5 | 62 / 64     | 17       | S7       | 只达到固定集合放宽上界 62              |
| 动态 V2 | **63 / 64** | 18       | S7       | 达到全候选放宽上界 63，`Certified = 1` |

V2 只做了一件事：把物理节点 **64**（离云 4 跳、同时也是未交付客户端之一）增开为边缘，并把它与旧边缘 **53** 的路径冲突通过局部替换化解。全程动态阶段只花了 **2 次**普通最大流

---

# 二、V2 在整体流水线中的位置

固定 A5 是"先预约、后接入"：第一层决定每个边缘的上云预留，第二层在剩余容量上跑接入 MCMF。V2 是在这个流水线**外面**再包一层：

```
原始容量张量 B、物理邻接 adj
        │
        ▼
┌───────────────────────────────────────────────┐
│ 固定：solve_fixed_relay_mcmf(..., fixed, ...)  │  ← 基线 base
└───────────────────────────────────────────────┘
        │
        ▼
预检：候选池 pool、可回云收集口、全候选放宽上界 UpperAll
        │ 当前能收集的客户端数达上界？── 是 ──► 直接返回 base
        │ 否
        ▼
┌────────────────────────────────────────────────────────────────────┐
│ improve 迭代 it = 1..MaxIterations（默认 2）                         │
│                                                                    │
│  1. 当前集合放宽上界 upper + 最小割源侧 side                           │
│  2. rank_candidates：候选排序，取 TopCandidates(默认 4)               │
│  3. test_actions：                                                 │
│       pass 0  ：对每个候选做 Open                                    │
│       pass 1、2：对每个候选做 Swap（按其冲突顺序替换旧边缘）              │
│     每个动作 → local_beam（冻结 + 局部束搜索，每展开一次 1 次最大流）      │
│     保留前 MaxFinalists（默认 1）个候选完整预约                         │
│  4. refine：入选方案 → 重放 solve_fixed_relay_mcmf（校验+MCMF+提前到云）│
│  5. 严格增员才更新 best；检查停止条件                                   │
└────────────────────────────────────────────────────────────────────┘
        │
        ▼
best（Served ≥ base.Served），info 记录全部开销
```

仍然保留基本顺序：

| 类型             | 第一步            | 第二步             |
| ---------------- | ----------------- | ------------------ |
| 算法求解顺序     | Edge → Cloud 预约 | Client → Edge 接入 |
| 数据实际传输顺序 | Client → Edge     | Edge → Cloud       |

V2 新增的只有：**在"Edge → Cloud 预约"之前，先决定哪些物理节点有资格做 Edge**

---

# 三、第零步：固定基线

对应 [solve_dynamic_relay_mcmf.m:11](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/solve_dynamic_relay_mcmf.m#L11)：

```matlab
base=solve_fixed_relay_mcmf(B,clients,fixed,cloud,[],opt.Fixed);
base.RelaySet=fixed;
best=base;
```

`opt.Fixed = struct('BeamWidth',12,'PathsPerLayer',2,'MinimizeMaxLayer',true)`（[dynamic_mcmf_options.m:3](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/dynamic_mcmf_options.m#L3)）

如果一开始的固定的边缘节点使用MCMF就能收集全部的客户端，直接跳过，不使用动态选边

---

# 四、第一步：预检——候选池、可回云收集口、全候选上界

对应 [solve_dynamic_relay_mcmf.m:21-41](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/solve_dynamic_relay_mcmf.m#L21-L41)

## 4.1 候选池 $\mathcal P$

```matlab
hops=distances(digraph(double(adj>0)),cloud);
pool=reshape(union(fixed,find(hops>=opt.MinHop & hops<=opt.MaxHop)),1,[]);
```

- `adj` 是未受占用影响的物理邻接矩阵（拓扑生成时返回），`hops` 是每个物理节点到云的无权重跳数；
- 默认 `MinHop = 1, MaxHop = 4`：云自身不能当边缘，离云 5 跳及以上的节点不进候选池；
- 初始固定集合无论如何都在池里

TA2拓扑为例：$N=65$，云 30，非云节点 64 个。`hops(18) = 5`，其余都在 4 跳内，所以 $\mathcal P$ 有 63 个节点，客户端 18 仍然可以参与，只是不能当边缘

## 4.2 动态搜索用的时空图 $G$

```matlab
G=te_graph(B,n,size(B,3),1,1,M+numel(pool),0);
G.Cloud=cloud;
G.Arc=sparse(G.From,G.To,(1:numel(G.From))',G.NT,G.NT);
G.Up=upload_graph(G,G.Cap);
```

- 节点编号 $(t-1)n+i$，通信弧和存储等待弧费用都是 1，存储弧容量取 $M+|\mathcal P|$（比 base 的 $M+|\mathcal R_0|$ 更宽松，保证等待弧不成为瓶颈）；
- `G.Arc` 是 $(u,v)\to$ 弧编号的稀疏查表，用于把路径节点序列映射成物理弧编号；
- `G.Up = upload_graph(...)`（[L71-77](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/solve_dynamic_relay_mcmf.m#L71-L77)）构造**上云专用图**：删掉容量为 0 的弧、删掉从任意时间片的云节点出发的弧（云对上云吸收），再把每个时间片的云节点连到虚拟汇点 $NT+1$（费用 0）

## 4.3 收集口集合 `ports` 与可行域

```matlab
reachable=isfinite(distances(flipedge(G.Up),G.NT+1));
G.Viable=reshape(reachable(1:G.NT),n,G.L);
G.Nodes=reshape(1:G.NT,n,G.L);
```

对 `G.Up` 向所有的候选池`pool`做反向可达性搜索，得到每个时空节点能否（经后续时间片等待后）到达云，之后：

```matlab
function nodes = ports(G,relays)
a=G.Nodes(relays,:);
nodes=a(G.Viable(relays,:));
```

`ports(G, relays)` 返回给定物理边缘在**所有可行时间片**的全部收集口（只查可达性，不看容量），一次可以给多个边缘合并返回

## 4.4 全候选放宽上界 `UpperAll`

```matlab
info.UpperAll=relay_access_count(G,clients,G.Cap,ports(G,pool),M,0);
```

`relay_access_count` / `relay_access_graph` 构造的接入网络是：

- 超级源 → 每个客户端，容量 1；
- 每条物理时空弧，容量 = 传入的 `capacity`（这里是 `G.Cap` 原始容量）；
- 每个收集口 → 超级汇，容量 $M$；
- 求超级源→超级汇的最大流得 $UB_{\text{all}}$

这一步**同时做了两个放宽**：

| 放宽               | 真实约束                         | 放宽后                                   |
| ------------------ | -------------------------------- | ---------------------------------------- |
| 每个边缘的收集口数 | 只能选一个收集口 $(r@\tau_r)$    | 该物理节点**所有**可行收集口同时作为出口 |
| 代表流容量         | 每个启用的边缘要预留一股回云容量 | 完全不扣，接入独占 `G.Cap`               |

所以放宽网络的可行域严格包含任何真实动态调度：

$$OPT_{\text{dyn}} \;\le\; UB_{\text{all}} = \operatorname{MaxFlow}\big(G.\mathrm{Cap};\ \mathcal C \to \mathrm{ports}(\mathcal P)\big)$$

同时断言 $UB(\mathcal R_0)  \le UB_{\text{all}}$，且  $\le UB_{\text{fix}}$

真实例子：`UpperFixed = 62`，`UpperAll = 63`，`base.Served = 62`已经是固定集合的放宽上界，但全候选放宽上界还有 1 个人的余量，于是进入 `improve`

---

# 五、每个迭代入口：当前集合上界与最小割源侧筛选

对应 [improve L79-98](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/solve_dynamic_relay_mcmf.m#L79-L98) 和 [L86-91](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/solve_dynamic_relay_mcmf.m#L86-L91)

```matlab
[upper,side]=relay_access_count(G,clients,G.Cap,ports(G,best.RelaySet),numel(clients),0);
...
useCut=upper==best.Served;
```

- `upper` 是**当前边缘集合 $\mathcal R$ 的放宽上界**：仍用原始 `G.Cap`、仍允许每个边缘多个收集口，只把出口限制到当前集合的收集口；
- 显然 `best.Served ≤ upper ≤ UpperAll`；
- `side` 是这次最大流的**最小割源侧** $\mathcal S_{\text{cut}}$：残量网络里从超级源可达的时空节点

设当前放宽网络 $N(\mathcal R)$ 的最大流值 `upper`，最小割为 $(\mathcal S_{\text{cut}}, V\setminus\mathcal S_{\text{cut}})$。现在考虑**增开**一个新物理节点 $e$，它的可行的收集口集合是 $\mathrm{ports}(e)$

在一个收集口 $v$ 上"开一个出口"相当于在网络里加一条 $v \to \text{sink}$、容量 $M$ 的弧。如果 $v \notin \mathcal S_{\text{cut}}$（在割的汇侧），这条新弧的起点和终点都在汇侧，不跨越割，所以割 $(\mathcal S_{\text{cut}}, V\setminus\mathcal S_{\text{cut}})$ 的容量**一弧不变**。由最大流-最小割：

$$\operatorname{MaxFlow}\big(N(\mathcal R) + (v\to\text{sink})\big) \;\le\; \operatorname{cap}(\mathcal S_{\text{cut}}, V\setminus\mathcal S_{\text{cut}}) = upper$$

即使把 $e$ 的所有可行收集口都加上、只要它们全在汇侧，这个割容量仍然不变。因此：

> **若 `upper == best.Served`**，一个收集口不在源侧的新节点，即便把它的所有可行收集口同时放开，放宽接入人数也不可能超过 `best.Served`；所以单点增开要想**严格增员**，只可能来自源侧上的收集口

这就是：

```matlab
if useCut, ready=ready(side(ready)); end
```

的理论依据。若 `upper > best.Served`（当前集合在放宽后都还没吃满），割的容量 $> best.Served$，汇侧新出口仍可能把最大流抬到 `best.Served` 以上，就不能用源侧排除，所以 `useCut = false` 时保留全部可回云节点。

## 5.2 一个必须说清楚的细节

`cand.Ready` 被筛成源侧收集口后，**同时**被 Open 和 Swap 两种动作共享（`local_beam` 里 t=1 用 `cand.Ready`）。上面的定理只严格适用于"增开单个节点"（因为替换释放了旧预约，割已经变了）；对 Swap 而言，用同一个源侧列表是一种**启发式收紧**，不是严格等价。README 的表述"已达到当前集合放宽上界时，用当前集合放宽最大流的最小割源侧筛选新增收集口"对应的是这个设计。

真实例子里：当前集合 20 个固定边缘的 138 个可行收集口全在汇侧（`nnz(side(outl)) = 0`）；42 个有可行收集口的候选节点经过源侧筛选后，**只有节点 64 一个合格**（`Viable = 42, Eligible = 1`），而且它的 S1、S2、S3 三个收集口都在源侧。这就是 `Trace{1}.UseCut = 1` 的实际含义。

---

# 六、候选排序 `rank_candidates`

对应 [L133-169](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/solve_dynamic_relay_mcmf.m#L133-L169)。只对 `pool \ best.RelaySet` 里的节点排序（已经在集合里的不再作为候选）。

## 6.1 未交付覆盖量 `coverage`

```matlab
missing=setdiff(clients,[best.ClientMap{:}]);
reach=isfinite(distances(digraph(G.From,G.To,[],G.NT),missing,1:G.NT));
```

- `missing`：当前还没被服务的客户端；
- `reach(m, u)`：未交付客户端 $m$ 在**原始容量图 $G$** 里能否沿时空弧到达时空节点 $u$；

```matlab
last=max(ready);
coverage=nnz(reach(:,last));
```

`ready` 是该候选节点通过筛选后的收集口；`last` 是其中**最晚时间片**的那个。因为等待弧容量 $M+|\mathcal P|$ 足够大，能到达该节点较早收集口的客户端一定能继续沿等待弧等到 `last`，所以"最晚收集口能覆盖的未交付客户端数"就是该节点所有收集口覆盖能力的上限，用它一次性衡量该节点对"剩余掉队者"的潜在贡献。（同样只看可达性，不看容量。）

## 6.2 代表路径的饱和冲突

```matlab
path=shortestpath(G.Up,last,G.NT+1);
route=path_option(G,path);
busy=route.PathEdges(occupied(route.PathEdges));
```

- 在**原始容量**的上云图 `G.Up` 里，从 `last` 到虚拟汇求最短路（费用就是跳数 + 等待弧数），得到该候选的"假想代表路径" `route`（字段 `ReadyNode / ArrivalLayer / PathEdges`，[path_option L326-331](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/solve_dynamic_relay_mcmf.m#L326-L331)）；
- `occupied = best.IngressFlow + best.UplinkFlow >= G.Cap`：当前完整解里两边流量之和已经吃满的时空弧（饱和弧）；
- `busy` = 假想代表路径上的饱和弧，数量记为 $|\text{busy}|$；
- 对每个**有效旧边缘** $j$（`best.Counts(j) > 0`）：

$$shared(j) = \big|\, P_j \cap \text{busy} \,\big|$$

即旧边缘 $j$ 的回云预约路径与候选假想路径共享了多少条饱和弧。

```matlab
[~,ord]=sortrows([-shared(active)' best.Counts(active)' active'],[1 2 3]);
order=reshape(active(ord),1,[]);
```

对有效旧边缘按 $( -shared,\ Counts,\ 索引 )$ 升序排，得到 `SwapOrder`：**先替换与候选代表路径争用饱和弧最多的旧边缘；共享弧数相同再挑负载最低的组；再按索引**。`Conflicts = order(shared(order)>0)` 就是真正存在共享饱和弧的那些旧边缘。

## 6.3 五元组评分

```matlab
score=[-coverage numel(busy) route.ArrivalLayer numel(route.PathEdges) e];
```

按字典序升序排序（即各分量按下面偏好）：

| 优先级 | 分量                     | 含义                      | 偏好               |
| ------ | ------------------------ | ------------------------- | ------------------ |
| 1      | `-coverage`              | 能覆盖的未交付客户端数    | 越多越好           |
| 2      | `numel(busy)`            | 假想代表路径上的饱和弧数  | 越少越好           |
| 3      | `route.ArrivalLayer`     | 代表路径到云时间片        | 越早越好           |
| 4      | `numel(route.PathEdges)` | 代表路径长度（跳数+等待） | 越短越好           |
| 5      | `e`                      | 物理节点编号              | 小者优先（破同分） |

取前 `TopCandidates = 4` 个进入动作测试；`nViable`（有可行收集口的候选数）和 `nEligible`（通过源侧筛选的候选数）只用于记录和测试断言。

注意这里用 `residual`——不，这里**不扣任何容量**，排序只是对"谁更值得试"的启发式打分；真正的可行性由局部束搜索里的容量检查和上界负责。

真实例子中唯一候选 64 的评分：

| 元素                           | 值                                                           |
| ------------------------------ | ------------------------------------------------------------ |
| 可行/通过源侧收集口            | S1、S2、S3                                                   |
| `coverage`                     | 1（只剩未交付客户端 64 自己可达；另一个掉队者 34 不可达）    |
| `busy`                         | 4 条饱和弧                                                   |
| 假想到云时间片                 | S6                                                           |
| 假想路径长度                   | 10 弧                                                        |
| `Conflicts` / `SwapOrder` 首位 | 固定列表第 18 位 = 节点 53（共享 1 条饱和弧）；其余有效边缘共享 0 条 |

---

# 七、动作集：Open 与 Swap

对应 [test_actions L171-201](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/solve_dynamic_relay_mcmf.m#L171-L201)：

```matlab
for pass=0:min(o.MaxSwapPerCandidate,best.GroupCount)
    for r=1:numel(ranked)
        ...
        drop=0;
        if pass>0
            drop=cand.SwapOrder(pass);
            d.Swaps=d.Swaps+1;
        else
            d.Opens=d.Opens+1;
        end
        [state,d]=local_beam(G,clients,best,cand,drop,o,d);
```

- `pass = 0`：**Open**，`drop = 0`，候选节点直接加入当前集合；
- `pass = 1..min(MaxSwapPerCandidate, GroupCount)`：**Swap**，`drop = cand.SwapOrder(pass)`，按 6.2 的冲突优先级依次尝试替换第 1 冲突旧边缘、第 2 冲突旧边缘……（默认最多 2 个）；
- 外层先跑完所有候选的 Open，再跑所有候选的 Swap#1，再跑 Swap#2，**共用同一个局部预算**；
- 每个动作返回一个局部最优完整预约 `state` 后，按

```matlab
score=[-plan.Served max(plan.ArrivalLayer) state.Cost];
```

排序（人数多优先 → 预约最晚到云层早优先 → 预约路径弧数少优先），只保留前 `MaxFinalists = 1` 个；
- 如果某个动作的 `Bound == UpperAll` 且已有至少一个 finalist，直接返回（已经到全候选放宽上界，不可能再高）。

---

# 八、局部搜索 `local_beam`（核心）

对应 [L203-284](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/solve_dynamic_relay_mcmf.m#L203-L284)。这是 V2 中唯一"带组合搜索"的新增模块，思路与 0000Notice 的束搜索同构，但搜索空间小得多：**只重排"新节点 + 冲突旧边缘"，其余有效预约冻结**。

## 8.1 构造局部问题

给定动作 $(e, drop)$：

```matlab
keep=find((1:numel(best.RelaySet))~=drop);
relays=[best.RelaySet(keep) cand.Node];
conf=cand.Conflicts(cand.Conflicts~=drop);
conf=conf(1:min(numel(conf),o.MaxLocalRelays-1));
[~,positions]=ismember(conf,keep);
local=[numel(relays) reshape(positions,1,[])];
```

1. `relays`：活下来的旧边缘列表，把新节点 $e$ 追加在最后（位置 $K$）；
2. `conf`：去掉被替换者后的冲突旧边缘索引，最多取 `MaxLocalRelays - 1 = 3` 个（`MaxLocalRelays = 4` 包含新节点）；
3. `local`：**脏集合** = `[新节点位置 K, 冲突旧边缘在 relays 里的位置]`。按这个顺序依次决策。

## 8.2 冻结（freeze）

```matlab
p=struct('ReadyNode',zeros(1,K),'ArrivalLayer',zeros(1,K),'PathEdges',{cell(1,K)},'Residual',G.Cap);
for k=1:numel(keep)
    j=keep(k);
    if best.Counts(j)==0 || ismember(j,conf), continue; end
    path=best.UplinkPathEdges{j};
    p.ReadyNode(k)=G.Nodes(relays(k),best.ReadyLayer(j));
    ...
    p.Residual(path)=p.Residual(path)-1;
end
```

- 只有**有效且不在冲突集**的旧边缘才被冻结：原样保留其收集口、到云层和整条回云路径，并从 `G.Cap` 上逐弧扣 1；
- 未启用的旧边缘（`Counts == 0`，如真实例里固定集合中 25、47、50）**不冻结、不扣容量**，它们在新计划里是空预约（`ReadyNode = 0`）——对应 README"未启用的旧预约不消耗冻结容量"；
- 冲突旧边缘和被 Drop 的边缘也被释放，取消预约、容量恢复，等待在 `choices` 里重新选择（或被 Drop）；
- 初始费用 `Cost = sum(G.Cap - p.Residual)` = 所有冻结路径的弧数之和。真实例为 47。

## 8.3 为脏集合的每个边缘生成候选路线 `routes`

```matlab
up=upload_graph(G,p.Residual);
for t=1:numel(local)
    r=local(t);
    if t==1
        slots=cand.Ready;
    else
        slots=ports(G,relays(r));
    end
    [choices{t},pruned]=routes(G,up,slots,o.DynamicPathsPerLayer);
    ...
```

- `up`：在**冻结后残量**上构造的上云图；
- t=1（新节点）：`slots = cand.Ready`（经过源侧筛选的收集口）；没有可选路线就整个动作失败返回；
- t>1（脏旧边缘）：`slots = ports(G, edge)`（原始图全部可行收集口，未经源侧筛选），生成路线后**额外加入**两个选项：
  - 它原来的预约路径 `old`（`append_unique` 去重）；
  - 空预约 `struct('ReadyNode',0,'ArrivalLayer',0,'PathEdges',[])`，即该旧边缘可以放弃预约。

`routes` 本身（[L286-308](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/solve_dynamic_relay_mcmf.m#L286-L308)）：

1. 收集口按**时间片从晚到早**遍历；
2. 对每个收集口，在 `up` 上求到虚拟汇的最短路 `first`；
3. `add_route` 做**等待前缀裁剪**（见下），被裁剪的计入 `WaitPruned`；
4. `DynamicPathsPerLayer = 1`（默认）时每个收集口只留主最短路；大于 1 时再按 0000Notice 7.1 的办法删主路单弧重求最短路，按路径长度排序取前 `limit-1` 条并同样做等待裁剪。

**等待前缀裁剪** `add_route`（[L310-324](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/solve_dynamic_relay_mcmf.m#L310-L324)）：

```matlab
extra=numel(item.PathEdges)-numel(later.PathEdges);
if extra<=0 || later.ReadyNode~=item.ReadyNode+extra*G.n, continue; end
prefix=item.PathEdges(1:extra);
if all(G.To(prefix)-G.From(prefix)==G.n) && isequal(item.PathEdges(extra+1:end),later.PathEdges)
    removed=true; return
```

含义：如果候选路径只是"在起点多等 `extra` 个时间片，然后走完全相同的弧后缀"，而收集口更晚的 `later` 已经在候选集里，那么 `item` 是冗余的：任何能在 `item` 起点接入的客户端都可以原地等到 `later` 再走同一条路，而等待弧容量是 $M+|\mathcal P|$，不构成瓶颈。因为槽位是从晚到早处理，晚的路线一定先进入候选集，所以早的重复路线能被准确识别并去除。

真实例：

| 边缘          | 收集口遍历   | 最短路径                            | 结果                                     |
| ------------- | ------------ | ----------------------------------- | ---------------------------------------- |
| 新节点 64     | S3           | len 10，`64@S3→18@S3→44@S3→…→30@S6` | 保留                                     |
|               | S2           | len 11 = 等待 S2→S3 + 同一后缀      | `WaitPruned` +1                          |
|               | S1           | len 12 = 等待 2 拍 + 同一后缀       | `WaitPruned` +1                          |
| 冲突旧边缘 53 | S6           | len 5（与 53 原预约完全相同）       | 保留；随后 `append_unique` 把 `old` 去重 |
|               | S5 / S4 / S3 | 分别比 S6 路径多 1/2/3 个等待前缀   | `WaitPruned` +3                          |
|               | S2、S1       | len 3、len 3                        | 保留（是不同后缀）                       |
|               | 空预约       | —                                   | 追加                                     |

所以节点 64 有 1 个选项，节点 53 有 4 个选项 `[S6→S6 len5] [S2→S2 len3] [S1→S1 len3] [空]`；`WaitPruned = 5`，`LocalCandidates = 1 + (4 − 1) = 4`（空预约不计入候选数）。

## 8.4 局部束搜索的每一层

初始化一个状态，`Cost = 冻结弧数`。然后对 `t = 1..|local|` 逐层展开：

```matlab
future=ports(G,relays(local(t+1:end)));
...
for a=1:numel(beam)
    for choice=choices{t}
        if d.LocalCalls>=o.MaxDynamicFlowCalls, return; end
        path=choice.PathEdges;
        q=beam(a);
        if any(q.Plan.Residual(path)<1), continue; end
        q.Plan.ReadyNode(r)=choice.ReadyNode;
        ...
        q.Plan.Residual(path)=q.Plan.Residual(path)-1;
        q.Cost=q.Cost+numel(path);
        outlets=[q.Plan.ReadyNode future(:)'];
        q.Bound=relay_access_count(G,clients,q.Plan.Residual,outlets,numel(clients),0);
        d.LocalCalls=d.LocalCalls+1;
        if q.Bound<=best.Served, continue; end
        if t==numel(local)
            ... 更新 winner
            if q.Bound==d.UpperAll, return; end
        else
            successors(end+1)=q;
        end
    end
end
```

逐条解释：

| 步骤     | 代码                                                         | 含义                                                         |
| -------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| 预算     | `d.LocalCalls>=MaxDynamicFlowCalls`                          | 预算耗尽立即返回，已找到的 winner 保留；整个快照 200 次共用  |
| 容量冲突 | `Residual(path) < 1`                                         | 与冻结预约、前面已决策的局部选择冲突则跳过，**不花最大流**   |
| 提交选择 | 扣残量；`Cost += numel(path)`                                | 空预约路径长度为 0，费用不变                                 |
| 放宽未决 | `future = ports(G, 未决局部边缘)`                            | 用**原始图**的全部可行收集口放宽未决的脏边缘（不扣它们的容量） |
| 局部上界 | `relay_access_count(G, clients, q.Plan.Residual, outlets, M, 0)` | 在"冻结 + 已决策选择"的残量图上，从**全体客户端**出发，到"已决策收集口 ∪ 未决边缘的全部可行收集口"的最大流 |
| 剪枝     | `q.Bound <= best.Served`                                     | 这个部分状态的任何补全都只是它的子集（进一步选收集口、进一步扣容量），因此接入人数不可能超过 `Bound`；不能严格超过现有最好解 `best.Served` 的分支直接剪掉 |
| 完整状态 | `t == numel(local)`                                          | 此时 `outlets` 只剩已决策收集口，`Bound` 就是这套完整局部预约在残量上的**精确**最大接入人数；按 `Bound` 最大、`Cost` 最小选 winner |
| 提前终止 | `Bound == UpperAll`                                          | 任何解都不可能超过全候选上界，直接返回                       |
| 层间截断 | `sortrows([-Bound, Cost])`，取前 `DynamicBeamWidth = 4`      | 束宽截断；被截断时 `LocalTruncated = true`                   |

注意几点：

1. **释放旧接入流**：`q.Plan.Residual` 只扣了冻结预约和本次局部选择，没有扣 `base.IngressFlow`；上界每次都是对"全部客户端重新接入"算的——所以 V2 不要求旧名单保留，只要求最终人数更高。
2. **Cost 的口径**：局部搜索里的 `Cost` 是弧数（等价于 `sum(G.Cost(path))`，因为物理弧费用都是 1）；冻结部分对同一动作的所有状态是常数，所以它实际在比较局部新增路径长度。
3. **上界只对"未决边缘还没选收集口"有效**：`future` 把所有未决边缘的所有可行收集口都当出口，所以中间层的 `Bound` 是"该部分状态所有补全方案"的上界，剪枝是安全的。

## 8.5 真实例子的局部展开

动作 Open(64)：`relays` 末尾是 64（位置 21），`local = [21 18]`（索引 18 是节点 53），冻结 16 条有效非冲突旧预约，`frozenCost = 47`。

| 层    | 状态     | 选项          | 弧长 | 容量检查 | Cost | Bound  | 处理                                                         |
| ----- | -------- | ------------- | ---- | -------- | ---- | ------ | ------------------------------------------------------------ |
| t=1/2 | 初始     | 64@S3→S6      | 10   | 通过     | 57   | **63** | > 62，进入后继（第 1 次最大流）                              |
| t=2/2 | 唯一后继 | 53@S6→S6 len5 | 5    | **冲突** | —    | —      | 与 64 新路径共用某条饱和弧，残量 < 1，跳过、不花最大流       |
| t=2/2 | 唯一后继 | 53@S2→S2 len3 | 3    | 通过     | 60   | **63** | 完整状态且 `Bound == UpperAll = 63`，成为 winner 并立即返回（第 2 次最大流） |

`LocalCalls = 2`，`LocalTruncated = false`。注意 "53 的旧路径与 64 新路径冲突"正是 6.2 里 `shared(53)=1` 预测到的；局部束搜索把 53 从 S6 挪到 S2 就解开了冲突。

---

# 九、重放精化：校验 + MCMF + 提前到云保护

局部搜索里的 `Bound` 只是普通最大流人数，没有算准入费用，也没有在真实求解器里走过一遍。所以入选的 finalist 要做**重放**（[improve L104-122](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/solve_dynamic_relay_mcmf.m#L104-L122)）：

```matlab
trial=solve_fixed_relay_mcmf(B,clients,w.Relays,G.Cloud,[],o.Fixed,w.Plan);
```

传入第 7 个参数 `acceptedPlan` 后进入 [solve_fixed_relay_mcmf.m:27-35](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/solve_fixed_relay_mcmf.m#L27-L35) 的 replay 分支：

```matlab
plan = check_plan(G,relays,cloud,acceptedPlan);
search = struct('WinningClients',plan.Served,'UpperBound',plan.UpperBound, ...
    'OptimalCertified',plan.Served==plan.UpperBound,'MaxFlowCalls',0, ...
    'UplinkCandidates',0,'BeamTruncated',false);
out = solve_ingress(G,clients,relays,clientLimit,plan,search,0);
```

## 9.1 `check_plan`：防旧索引/坏路径

[L75-93](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/solve_fixed_relay_mcmf.m#L75-L93)：从 `G.Cap` 重建 `Residual`，逐条校验：

- `ReadyNode` 数量与 `PathEdges` 数量等于 `relays`；
- 空路径 ⇔ `ReadyNode == 0 && ArrivalLayer == 0`；
- 非空路径：弧编号互不重复；第一条弧的起点 = `ReadyNode`；`ReadyNode` 的物理节点 = 第 $k$ 个边缘；弧首尾相接；路径中途不从云出发；最后一条弧终点是云；`ArrivalLayer = ceil(To(last)/n)`；
- 逐弧扣 1 后 `Residual >= 0`。

这一步保证"局部搜索里算出的人数和路径"确实对应一个合法的回云预约，而不是越界或张冠李戴的弧号。

## 9.2 `solve_ingress`：接入 MCMF 与真实费用

[L164-205](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/solve_fixed_relay_mcmf.m#L164-L205)：

- 有效收集口 = `plan.ReadyNode(plan.ReadyNode > 0)`（不再乘 `M`，每个边缘只有一个收集口）；
- `relay_access_graph(G, clients, plan.Residual, outlets, 0)`：源→客户端 cap 1、收集口→汇 cap $M$；
- `mcmf_ssp(..., clientLimit = M)`：最大人数优先、同人数下最小化接入费用（通信弧和等待弧费用都是 1）；`minGroups = 0`；
- `raised` 断言：`served == search.WinningClients`（重放人数必须等于局部束搜索的 `Bound`）；
- 只有 `Counts > 0` 的边缘计入 `uplinkFlow`（未启用边缘的预约不占容量）；`assert(all(flow(1:E) + uplinkFlow <= G.Cap))` 复核两类流共享容量；
- `decompose_clients` 回溯每个客户端的路径与所属边缘；
- 输出 `Cost = ingressCost + G.Cost' * uplinkFlow`（接入费用 + 有效边缘代表流路径费用），`MaxLayer = max(ArrivalLayer(used))`（只算有效组）。

真实例：重放 MCMF 得到 `Served = 63`（与 Bound 一致），`Groups = 18`，`MaxLayer = 7`，`Cost = 420`（固定 A5 为 416，因多了一条边缘的预约，费用略高，但人数优先）。

## 9.3 提前到云保护

`solve_fixed_relay_mcmf` 在 replay 且 `MinimizeMaxLayer` 开启时，会跑与 A5 相同的截止时间片试探（[L47-69](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/solve_fixed_relay_mcmf.m#L47-L69)）：

```matlab
target = clients(ismember(clients,[out.ClientMap{:}]));   % 重放得到的交付名单
for deadline = 1:out.MaxLayer-1
    [trial, work] = try_deadline(G, target, relays, cloud, deadline, out.GroupCount, searchOptions, work);
    if isempty(trial), continue; end
    ...
    out = trial; break;
end
```

`try_deadline`（[L102-146](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/solve_fixed_relay_mcmf.m#L102-L146)）：

1. 把图截断到 `deadline` 个时间片（保留 `To <= deadline*n` 的所有弧，弧编号不变）；
2. **必要检查一（代表流）**：`relay_access_count(G, relays, G.Cap, cloudNodes, minGroups, 0) < minGroups` 就跳过——忽略接入流，至少能送 `minGroups` 股代表流上云；
3. **必要检查二（接入流）**：`relay_access_count(G, target, G.Cap, lastRelays, M, minGroups) < M` 就跳过——忽略代表流，名单里全部 $M$ 个客户端都能到最后一层的边缘副本，且满足组数配额（`relay_access_graph` 的 `minGroups > 0` 分支：每个收集口→汇直接弧 cap 1，另经 overflow 总额度 $M-\text{minGroups}$，全员送达时至少用到 `minGroups` 个不同收集口）；
4. 通过两项检查后，在短窗口上重新跑完整的 `solve_window`（贪心 + 束搜索 BW=12、K=2，`minGroups` 要求全员且组数达标）和接入 MCMF；成功就返回，**第一个可行的截止时间片获胜**。

真实例（动态解 21 个候选边缘，有效组 18，名单 63 人，MaxLayer = 7）：

| 截止时间片 | 代表流检查（需 ≥18） | 接入检查（需 63） | 结果                                                      |
| ---------- | -------------------- | ----------------- | --------------------------------------------------------- |
| S1         | 1                    | —                 | 跳过（1 次最大流）                                        |
| S2         | 5                    | —                 | 跳过（1 次）                                              |
| S3         | 7                    | —                 | 跳过（1 次）                                              |
| S4         | 11                   | —                 | 跳过（1 次）                                              |
| S5         | 17                   | —                 | 跳过（1 次）                                              |
| S6         | **18** ✓             | **63** ✓          | 进入短窗口搜索：放宽上界 62 < 63，搜索 2 次最大流后返回空 |

合计 `RefineCalls = 1+1+1+1+1+2+2 = 9`；没有更早的可行截止时间片，最终保留 S7。顺便注意 S6 的短窗口搜索给出放宽上界 62 < 63，这实际上**证明**了在所选 21 个边缘集合下 63 人不可能在 S6 前到齐。

`RefineCandidates`、`RefineTruncated`、`ExtraMCMFCalls`（重放的 1 次接入 MCMF；若某个 deadline 成功还会有 trial 的 MCMF）等都在此处累加。

## 9.4 接受准则

```matlab
assert(trial.Served==w.Plan.Served && trial.Served>trace.Before);
if trial.Served>best.Served || (trial.Served==best.Served && ...
        (trial.MaxLayer<best.MaxLayer || (trial.MaxLayer==best.MaxLayer && trial.Cost<best.Cost)))
    best=trial;
    trace.Added=w.Added;
    trace.Dropped=w.Dropped;
end
```

由于 winner 在局部搜索里已经被要求 `Bound > best.Served`，正常情况下这里的 `trial.Served > best.Served` 恒成立，即**只接受严格增员的方案**。这就是"保底"：最终人数单调递增，最差也等于 `base.Served`。

真实例：`trial.Served = 63 > trace.Before = 62` → 接受，`trace.Added = 64, Dropped = 0, After = 63`。

---

# 十、迭代、停止条件与开销统计

## 10.1 停止原因

[improve L81-130](Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/solve_dynamic_relay_mcmf.m#L81-L130) 的检查顺序：

| 位置                   | 条件                                         | `Stop` 值                                   |
| ---------------------- | -------------------------------------------- | ------------------------------------------- |
| 入口（before improve） | `base.Served == M`                           | `'full'`                                    |
| 入口（before improve） | `base.Served == UpperAll`                    | `'upper'`                                   |
| 每轮开头               | `LocalCalls >= MaxDynamicFlowCalls`          | `'budget'`                                  |
| 每轮开头               | 相对 `fixed` 新增物理节点数 ≥ `MaxNewRelays` | `'new_limit'`                               |
| 每轮结束               | `best.Served == UpperAll`                    | `'upper'`                                   |
| 每轮结束               | 预算耗尽 / `ranked` 为空 / `winners` 为空    | `'budget'` / `'no_candidate'` / `'no_gain'` |
| 循环自然结束           | 跑满 `MaxIterations = 2`                     | `'iterations'`                              |

关于 `MaxNewRelays = 2`：每次迭代最多增开 1 个新物理节点（替换动作新增 1 个、可能移除 1 个），所以默认 `MaxIterations = 2` 时入口检查最多看到 1 < 2，`new_limit` 实际只在把 `MaxIterations` 调得大于 `MaxNewRelays` 时才会触发；它约束的是 `setdiff(best.RelaySet, fixed)` 的个数（包含替换引入的新节点）。

另外注意：**`RelaySet` 不等于有效组列表**。局部 search 里 `relays = [best.RelaySet(keep) cand.Node]` 会保留所有没被 drop 的旧边缘；其中 `Counts == 0` 的旧边缘在新计划里是空预约但仍在 `RelaySet` 里。README 也明确说"原边缘不会因空闲自动从候选集合删除，实际有效组以 Map 非空为准"。

## 10.2 开销统计

```matlab
info.MaxFlowCalls = base.Search.MaxFlowCalls + info.PrecheckCalls + info.LocalCalls + info.RefineCalls;
info.MCMFCalls    = base.MCMFCalls + info.ExtraMCMFCalls;
info.Certified    = best.Served == info.UpperAll;
info.BudgetReached= info.LocalCalls >= opt.MaxDynamicFlowCalls;
```

- **预算只管 `LocalCalls`**（局部束搜索中每次展开的 1 次最大流，两轮迭代共享 200 次）；预检、固定 A5、重放/提前到云试探都**不计入** 200，但全部计入总 `MaxFlowCalls`；
- `PrecheckCalls` = 1（`UpperAll`）+ 每轮 1 次当前集合上界（真实例 2 次）；
- `Certified = true` 表示动态解达到了全候选放宽上界，此时可证明它在"任意 $\mathcal P$ 子集 + 回云预约 + 接入"的模型下是**人数全局最优**；
- 若没达界，只说明在启发式搜索范围内没找到更好的即可，不保证全局最优，也不保证总耗时低于固定 A5。

## 10.3 默认参数表（`dynamic_mcmf_options.m`）

| 参数                                                 | 默认值        | 作用                                               |
| ---------------------------------------------------- | ------------- | -------------------------------------------------- |
| `Fixed.BeamWidth / PathsPerLayer / MinimizeMaxLayer` | 12 / 2 / true | 固定 A5 与重放提前到云的配置，与 0000Notice 相同   |
| `MinHop / MaxHop`                                    | 1 / 4         | 候选池的物理跳数范围                               |
| `TopCandidates`                                      | 4             | 每轮进入动作测试的排序前候选数                     |
| `MaxIterations`                                      | 2             | 外层迭代次数（每轮最多增开 1 个新节点）            |
| `MaxNewRelays`                                       | 2             | 相对初始集合新增物理节点数上限（含替换引入）       |
| `MaxSwapPerCandidate`                                | 2             | 每个候选最多尝试的替换数（按 `SwapOrder` 轮转）    |
| `MaxLocalRelays`                                     | 4             | 局部脏集合大小上限（新节点 + 至多 3 个冲突旧边缘） |
| `DynamicBeamWidth`                                   | 4             | 局部束搜索的束宽                                   |
| `DynamicPathsPerLayer`                               | 1             | 局部每条边缘每个收集口的常规候选路径数上限         |
| `MaxFinalists`                                       | 1             | 每轮送入重放的完整预约数                           |
| `MaxDynamicFlowCalls`                                | 200           | 整个快照共用的局部普通最大流预算                   |

---

# 十一、真实复算：TA2 $U=0.8$，seed 20260987

以下数字全部由 V2 代码在当前环境实际运行得到（`metro_snapshot(s,0.8,8,200,20260987)`）。

## 11.1 快照参数

| 项目                    | 数值                                                         |
| ----------------------- | ------------------------------------------------------------ |
| 拓扑                    | TA2，$N = 65$，云 = 30，客户端 $M = 64$（全部非云节点）      |
| 固定集合 $\mathcal R_0$ | 20 个节点：`[2 6 7 13 16 20 21 25 27 31 32 38 39 42 46 47 50 53 55 59]` |
| 候选池 $\mathcal P$     | 63 个节点（除云 30 和 `hops=5` 的节点 18 外的所有节点）；`hops(64)=4` |
| 时间片                  | 8 层，各层全网容量和 `[83 86 94 82 94 207 241 0]`（最后一层无可用容量） |
| 参数                    | `dynamic_mcmf_options()` 默认值                              |

## 11.2 固定 A5（基线）

| 字段                                        | 值                                                           |
| ------------------------------------------- | ------------------------------------------------------------ |
| Served / Groups                             | 62 / 64，17 个有效组                                         |
| MaxLayer / Cost                             | S7 / 416                                                     |
| GreedyClients = WinningClients = UpperBound | 62 = 62 = 62，`OptimalCertified = 1`                         |
| BeamTruncated / UplinkCandidates            | 0 / 0（贪心已等于放宽上界，束搜索直接返回）                  |
| 最大流调用                                  | 13 次 = 第 1 层满组试探 1 次 + 全窗口搜索 2 次 + S1…S6 截止试探 10 次 |
| 接入 MCMF                                   | 1 次                                                         |

其中 6 个固定边缘的 `Counts = 0`（25、47、50 三个物理节点在 `RelaySet` 里但没有客户端，其中 25、47 还有 S7 的空预约）。

## 11.3 预检与迭代 1

- `UpperAll = 63`（PrecheckCalls 1 次），`base.Served = 62 < 63` → 进入 `improve`；
- 第 1 轮当前集合放宽上界 `upper = 62`，同步取得最小割源侧；`62 == 62` → `useCut = 1`；
- `rank_candidates`：`Viable = 42`（43 个非固定候选中有 42 个有可行收集口），`Eligible = 1`，排名第一且唯一合格的是 **64**：

| 评分项                     | 值                                                           |
| -------------------------- | ------------------------------------------------------------ |
| 通过源侧的收集口           | S1、S2、S3                                                   |
| `coverage`                 | 1（未交付客户端只剩 34、64；只有 64 可达）                   |
| `busy` / 到云层 / 路径长度 | 4 条饱和弧 / S6 / 10 弧                                      |
| 冲突旧边缘                 | 53（共享 1 条饱和弧）；`SwapOrder` 以索引 18（节点 53）开头，随后按负载 1、2、5、6、8 的组排 |

- `test_actions`：
  - `pass=0`，Open(64)：`local = [21 18]`，冻结 16 条有效旧预约 `frozenCost = 47`；
  - t=1：64 唯一选项 S3→S6（长 10），`Cost = 57`，`Bound = 63 > 62` → 入束（最大流 #1）；
  - t=2：53 先试原 S6 路线（长 5）→ 与 64 新路径容量冲突，直接跳过；再试 S2 路线（长 3），`Cost = 60`，`Bound = 63 = UpperAll` → winner 并立即返回（最大流 #2）；
  - `Opens = 1, Swaps = 0, LocalCalls = 2, WaitPruned = 5, LocalCandidates = 4, LocalTruncated = 0`；因为到达 `UpperAll`，Swap 轮次没有执行。

## 11.4 重放与精化

- `check_plan` 通过：21 个候选边缘（20 固定 + 64），路径与原弧编号一致；
- 接入 MCMF：63 人、18 组、MaxLayer S7、Cost 420（Base 416 → 动态 420），`served == Bound = 63` 断言通过；
- 提前到云试探 S1…S6：9 次额外最大流（S1–S5 代表流检查 1/5/7/11/17 < 18；S6 通过 18 与 63 两项检查，但短窗口搜索放宽上界 62 < 63 失败）→ 保留 S7。

## 11.5 最终结果与分组成员变化

| 指标                | 固定 A5 | 动态 V2                                  |
| ------------------- | ------- | ---------------------------------------- |
| Served              | 62      | **63**（`Certified = 1`，达 `UpperAll`） |
| 唯一未交付客户端    | 34、64  | 只剩 34                                  |
| Groups              | 17      | 18                                       |
| MaxLayer            | 7       | 7                                        |
| Cost（接入 + 回云） | 416     | 420                                      |
| MaxFlowCalls        | 13      | 26 = 13 + 预检 2 + 局部 2 + 精化 9       |
| MCMFCalls           | 1       | 2 = 1 + 重放 1                           |
| 实测耗时            | 2.06 s  | 2.78 s（追加 0.72 s）                    |

局部重排后各组人数变化（仅列变化项）：

| 边缘        | 变化            | 说明                                       |
| ----------- | --------------- | ------------------------------------------ |
| 64          | 0 → 2           | 新边缘，接管客户端 64 和另一个客户端       |
| 53          | 5 → 2           | 从 S6 路径改到 S2 路径，让出被 64 争用的弧 |
| 2 / 32 / 46 | 2→3 / 1→2 / 2→3 | MCMF 全局重新分配接入路径                  |
| 55          | 8 → 7           | 少量客户端改投其他组                       |

新增的 1 名交付就是客户端 64（它自己就在新边缘上）；`Trace{1}` 记录：`Before=62, CurrentUpper=62, UseCut=1, Viable=42, Eligible=1, Top=64, Added=64, Dropped=0, After=63, Finalists=1, Calls=2`，`Stop = 'upper'`。

---

# 十二、完整伪代码

```
输入：B, clients, fixed R0, cloud, adj, opt
输出：best（可行调度，Served ≥ 固定 A5），info（各阶段开销与 Trace）

步骤 1：固定 A5 基线
    base ← solve_fixed_relay_mcmf(B, clients, R0, cloud, opt.Fixed)
    best ← base，base.RelaySet ← R0
    若 base.Served == M：返回 best（Stop='full'）

步骤 2：预检
    hops ← PhysicalHopDistance(adj, cloud)
    P ← R0 ∪ {v : MinHop ≤ hops(v) ≤ MaxHop}
    G ← TimeExpanded(B, waitCap=M+|P|)，G.Up ← 上云吸收图，G.Viable ← 可回云时空节点
    UpperAll ← MaxFlow(G.Cap ; clients → ports(P))          // 多收集口 + 不扣代表流
    若 base.Served == UpperAll：返回 base（Stop='upper'）

步骤 3：improve 迭代 it = 1..MaxIterations
    若 LocalCalls ≥ MaxDynamicFlowCalls：Stop='budget'，结束
    若 |best.RelaySet \ R0| ≥ MaxNewRelays：Stop='new_limit'，结束

    (upper, side) ← MaxFlow+MinCutSourceSide(G.Cap ; clients → ports(best.RelaySet))
    useCut ← (upper == best.Served)

    候选排序 rank_candidates：
        对每个 e ∈ P \ best.RelaySet：
            ready ← ports(e)；若 useCut：ready ← ready ∩ side
            若 ready 空：跳过
            last ← max(ready)
            coverage ← #{未交付客户端 m : m 在 G 中可达 last}
            route ← ShortestPath(G.Up, last → sink)
            busy ← route 中在当前解里饱和的弧
            shared(j) ← |P_j ∩ busy|（j 为有效旧边缘）
            SwapOrder ← 有效旧边缘按 (−shared, Counts, 索引) 排序
            score ← (−coverage, |busy|, route.ArrivalLayer, |route|, e)
        取分数最小前 TopCandidates 个

    动作测试 test_actions（预算共享）：
        for pass = 0 .. min(MaxSwapPerCandidate, GroupCount)：
            for cand in ranked：
                若 LocalCalls ≥ 预算：结束
                drop ← 0（pass=0）或 cand.SwapOrder(pass)（pass>0）
                state ← local_beam(cand, drop)
                若 state 非空且 score(state) 进前 MaxFinalists：记录
                若 已达 UpperAll 且已满 MaxFinalists：结束

    local_beam(cand, drop)：
        relays ← best.RelaySet \ {drop} ∪ {cand}
        D ← [新节点位置] ∪ [至多 MaxLocalRelays−1 个冲突旧边缘位置]
        frozen ← {j ∈ 剩余旧边缘 : Counts(j)>0 且 j ∉ D}
        Residual ← G.Cap − Σ_{j∈frozen} 1_{P_j}
        对 t = 1..|D|：
            if t = 1:  slots ← cand.Ready
            else:      slots ← ports(edge_t)
            choices[t] ← routes(G, Up(Residual), slots, DynamicPathsPerLayer)
                         （t>1 时追加“旧预约”和“空预约”）
        beam ← { (Plan=冻结+空, Cost=|frozen 弧|) }
        for t = 1..|D|：
            future ← ports(未决的局部边缘)
            for q in beam, c in choices[t]：
                若 预算耗尽：返回当前 winner
                若 Residual_q(c) 含容量不足弧：跳过
                q' ← q 提交 c（扣残量，Cost += |c|
                B(q') ← MaxFlow(Residual_q' ; clients → 已决策收集口 ∪ future)
                LocalCalls += 1
                若 B(q') ≤ best.Served：剪枝
                若 t = |D|：更新 winner（Bound 大者优先，同者 Cost 小）
                            若 B(q') == UpperAll：返回 winner
                否则：加入 successors
            若 successors 空：返回空
            successors ← 按 (−Bound, Cost) 排序取前 DynamicBeamWidth
        return winner

    重放精化 refine：
        对每个 finalist w：
            trial ← solve_fixed_relay_mcmf(B, clients, w.Relays, cloud, opt.Fixed, w.Plan)
                （check_plan 校验 → 接入 MCMF 并断言 served==Bound → 保名单、保组数的截止时间片试探）
            累计 RefineCalls / ExtraMCMFCalls / RefineCandidates / RefineTruncated
            断言 trial.Served == w.Plan.Served > Before
            若 trial 更优（人数 >，或同人数下最晚层早/费用低）：best ← trial；记录 Added/Dropped

    Trace[it] ← {Before, CurrentUpper, UseCut, Viable, Eligible, Top, Added, Dropped, After, Finalists, Calls}
    若 best.Served == UpperAll：Stop='upper'，结束
    若 LocalCalls ≥ 预算：Stop='budget'，结束
    若 ranked 为空：Stop='no_candidate'，结束
    若 winners 为空：Stop='no_gain'，结束

步骤 4：汇总
    MaxFlowCalls ← base + Precheck + Local + Refine
    MCMFCalls ← base + ExtraMCMCalls
    Certified ← (best.Served == UpperAll)
    返回 best, base, info
```

---

# 十三、与 0000Notice.md 的对照

| 0000Notice 中的概念                         | V2 中的对应                                     | 是否变化                                       |
| ------------------------------------------- | ----------------------------------------------- | ---------------------------------------------- |
| TSMLG / 时间扩展 / 等待弧 / 上云图          | `te_graph`、`upload_graph`                      | 不变，只是等待容量取 $M+|\mathcal P|$          |
| 边缘预约 $p_r=(\tau_r,P_r,\eta_r)$          | `ReadyNode / PathEdges / ArrivalLayer`          | 不变                                           |
| 贪心预约（割容量六元组评分）                | `reserve_uplinks` / `access_cut_bound`          | 不变，只在重放/截止试探里使用                  |
| 束搜索 + 最大流上界 + 三元组评分 + 束宽截断 | `search_relay_reservations`                     | 不变，只在重放/截止试探里使用                  |
| 放宽上界（多收集口、不扣代表流）            | `UpperFixed` → 推广为 `UpperAll` 与每轮 `upper` | **推广到动态候选集合**                         |
| 接入 MCMF（SSP + 势函数）                   | `solve_ingress` / `mcmf_ssp`                    | 不变，重放时复用；`minGroups` 分支用于截止试探 |
| 提前到云（保名单、保组数）                  | `try_deadline`                                  | 不变，重放时作为保护步骤                       |
| —                                           | 候选池 `pool`（跳数 1~4）                       | **新增**                                       |
| —                                           | 最小割源侧筛选 `side`                           | **新增**（V2 的理论亮点）                      |
| —                                           | 候选五元组排序                                  | **新增**                                       |
| —                                           | Open / Swap、冻结、脏集合、局部束搜索           | **新增**                                       |
| —                                           | 重放校验、预算与停止条件                        | **新增**                                       |

**一句话概括**：0000Notice 的固定 A5 解决"给定边缘集合，怎么选收集口、路径和客户端分组"；V2 在其外再加一层"用最小割判断还能不能增员、用局部重排（增开或替换）尝试增员、用完整求解器重放确认"，并且通过 `UpperAll` 提供"达到上界即全局人数最优"的证书、通过 `base` 保证结果永不劣于固定 A5。

几个容易误解的点：

1. **只优化人数，不保证名单和耗时**：V2 只接受严格增员的方案，新方案可以换掉旧方案已经服务过的客户端（`验收策略回放.csv` 里的"掉队人次"就是这个），也不保证传输时间或总时间比固定 A5 短；提前到云只是对入选方案做"保持新名单/新组数下的尽早到云"。
2. **`Certified` 只在 `Served == UpperAll` 时成立**。`UpperAll` 本身是两个放宽（多收集口 + 不扣代表流）出来的上界，达到它才证明全局最优；否则只有"在当前启发式搜索范围内没有找到更优"。
3. **源侧筛选对 Open 是严格推论，对 Swap 是沿用同一份 `cand.Ready` 的启发式限制**。
4. **局部里 `Bound <= best.Served` 的剪枝是安全的**，因为 `future` 把未决边缘所有收集口都放开且不扣它们的容量，是任何补全的松弛上界。
5. **重放的 `serve == Bound` 断言**说明局部束搜索的完整状态求的是精确最大接入人数（剩下只是 MCMF 在同样人数下换更便宜的路径），因此不会出现"局部说能到 63、实际 MCMF 只有 62"的不一致。

如果需要，我可以把这份讲解整理成一份 Markdown 文档（例如放到 `Topo_MCMF/动态边缘/Topo_MCMF_Dynamic_V2/算法讲解.md`），或补一张等价的流程图。