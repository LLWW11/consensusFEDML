# 动态边缘选点与局部回云重预约实验

## 服务器运行

解压 `Topo_MCMF_Dynamic_V2_server.zip`，在 MATLAB 中进入含 `test_U_dynamic.m` 的目录，执行

```matlab
test_U_dynamic
```

也可以在解压目录的终端直接提交

```bash
matlab -batch "test_U_dynamic"
```

程序无绘图，默认按 Metro、OPEN、USNET、Germany50、TA2 顺序运行。每个拓扑 U=0.1 至 0.8，步长 0.1，每档 1,000 轮，共 40,000 个快照。每个快照只生成一次网络并执行一次固定 A5，动态算法沿用这次 A5，再按需追加搜索。两臂均为允许存储转发的分层调度，不另外运行普通 FL、单层方案或两阶段最大流。

使用 MATLAB、Parallel Computing Toolbox 和 Statistics and Machine Learning Toolbox。并行池沿用服务器设置。建议在新 MATLAB 会话中从解压目录直接运行，避免其他工程的同名函数或旧工作进程影响实验。

### 可选运行方式

```matlab
% 只运行 TA2，可以按不同拓扑分开提交任务
test_U_dynamic('TA2')

% 两个进程、五拓扑各档 3 轮，另存到 Smoke
parpool('local',2)
test_U_dynamic([],3,'Smoke',2)

% 独立的小图、TA2、恢复与参数校验测试
test_dynamic_mcmf
```

第四个参数限制 parfor 使用的进程数，取 0 在本地串行执行。省略时为 Inf，由当前并行池分配。不要同时对同一结果目录的同一拓扑运行多个写入任务。

## 结果与恢复

默认结果目录为 `Results/Dynamic_MCMF_V2/Topo_拓扑名/`。例如 TA2 会产生

- `TA2_dynamic_v2_L8_duration200_epoch1000.mat`，逐轮结果和配置。
- `TA2_dynamic_v2_L8_duration200_epoch1000.csv`，八档配对统计。
- `checkpoints/`，每 100 轮一个独立检查点。若该档不足 100 轮，保存剩余轮数。

服务器中断后重新执行原命令即可。完整归档存在时会核对设置并重新导出 CSV，只有部分检查点时从缺失块继续。配置、种子、MATLAB 版本、求解源码或拓扑表不一致会拒绝混用。修改参数或程序后请指定新的输出目录。完成后只需拷回每个拓扑的最终 MAT 和 CSV，检查点可以留在服务器。MAT 和 CSV 都不覆盖旧四臂实验。

## 网络与算法

五拓扑沿用原四臂节点编号和固定边缘集。每档第 i 轮种子为 20260711 + i − 1。随机生成 10 个时间片，截取前 8 个计算容量，波长 5，平均间隔 100，模型传输时长 200。

1. 固定 A5 使用束宽 12、每时间片 2 条常规回云候选，开启保名单和有效组数的提前到云。全员时直接返回。
2. 候选为到云 1 至 4 跳的节点与初始固定集合的并集。放宽接入上界允许每个边缘有多个可回云收集口，暂时忽略代表流的容量竞争。全候选上界等于当前人数时直接返回。上界只认证人数。
3. 已达到当前集合放宽上界时，用当前集合放宽最大流的最小割源侧筛选新增收集口。未达界时保留全部可回云新增节点参与排序。按最晚可回云收集口的未交付覆盖量、代表路径饱和弧数、到云时间、路径长度、节点编号排序。该排序只用于筛候选。
4. 先尝试增加节点，再轮转尝试替换。优先替换与候选代表路径争用饱和弧的有效边缘，再考虑低负载组。局部集合包含新节点和最多 3 个仍有冲突的原边缘。冻结其余有效回云预约，释放所有旧接入流。未启用的旧预约不消耗冻结容量。
5. 每个局部状态在全局接入图上用普通最大流评价。旧边缘可放弃预约。若两条路径仅相差起点等待，已有晚收集路径且后续时空弧完全一致，则去除早收集的重复路径。候选预约必须严格增员才能入选。
6. 直接重放入选预约，检查弧序列、收集口、首次到云及物理容量，再求一次最小费用接入流。使用 A5 截止时间片试探保护该入选解的交付名单及有效组数。若增加候选方案数，最终按人数优先、同人数下最晚层和费用更低优先。未找到增员方案沿用原解。

默认配置见 `dynamic_mcmf_options.m`。每轮取前 4 个候选，每个最多尝试 2 个替换，局部束宽 4，每时间片 1 条常规路径，最多局部调整 4 个节点，每轮重放 1 个入选方案，最多 2 轮。相对初始集合，新增物理节点最多 2 个，包含替换引入的新节点。原边缘不会因空闲自动从候选集合删除，实际有效组以 Map 非空为准。

**预算范围**　每个快照的两轮局部搜索共用 200 次普通最大流评价。预检、固定 A5 和最终提前到云试探的开销均单独统计，实际总调用次数可能高于 200。第一版通过相同快照上的固定 A5 保底，目标为增员。允许新解的名单、有效组数及传输时间相对固定解变化，不保证整个动态搜索空间的全局最优，也不保证总耗时低于固定 A5。

可选参数试验示例

```matlab
opt = dynamic_mcmf_options();
opt.MaxDynamicFlowCalls = 100;
test_U_dynamic('Metro',1000,'Results/Budget100',Inf,opt)
```

## MAT 字段

数值矩阵按轮次 × 利用率排列，变长字段为同尺寸元胞。全局包含 settings、topology_seed_matrix、total_util、time_axis、pool_size 和 summary。time_axis 的维度为 10 × 轮次 × 利用率，保存原始时间轴。可用 `metro_snapshot` 按归档配置和种子重建网络。

| 分组 | 字段 | 含义 |
|---|---|---|
| fixed、dynamic | Served、Groups、Largest、MaxLayer、Cost | 实际交付人数、有效组、最大组人数、最晚到云时间片、流费用 |
| fixed、dynamic | Relays、Map、Ready、Arrival、Paths | 候选物理边缘编号、客户端分组、收集及到云时间片、预约弧编号。按本轮 Relays 的顺序对应 |
| fixed、dynamic | TransportTime、AggregationTime、TotalTime | 传输为 100 + 16 × MaxLayer，沿用四臂聚合系数 2，聚合为 2 × (Largest + Groups)，总时间为两者之和 |
| fixed、dynamic | Seconds、MaxFlowCalls、MCMFCalls、Candidates、Truncated | 本臂实际求解秒数与累计调用、预约候选和束宽截断。动态臂已含固定 A5 |
| stats | BaseSeconds、ExtraSeconds、TotalSeconds | 固定耗时、动态追加、动态总耗时。均排除网络生成和写盘 |
| stats | PrecheckSeconds、LocalSeconds、RefineSeconds | 上界检查、候选排序及局部搜索、入选预约重放和提前优化的耗时，不含少量流程管理时间 |
| stats | UpperFixed、UpperAll、Certified | 初始集合人数上界、全候选人数上界、动态结果是否达到全候选上界 |
| stats | PrecheckCalls、LocalCalls、RefineCalls、ExtraMCMFCalls | 各阶段额外普通最大流次数与额外最小费用流次数 |
| stats | Trace、Iterations、Opens、Swaps、Accepted、Stop、WaitPruned | 每轮动态搜索详情、迭代数、增加及替换试探数、成功更新数、停止原因、合并的等待路径数 |

Trace 记录增员前后人数、当前上界、是否使用最小割、可回云及筛选后的候选数、进入排序前列的编号、接受的增删节点、局部调用数。Added 与 Dropped 为 0 表示该步没有增加或移除节点。Stop 中 full、upper、budget、no_candidate、no_gain、iterations、new_limit 分别表示全员、已达界、局部预算耗尽、无候选、未增员、达到迭代上限、新增边缘达到上限。

CSV 中所有 Rate 为 0 到 1 的比例。Gain 为动态人数减固定人数，SavedTransport 为固定传输时间减动态传输时间。Ms 为实测毫秒，不计入模拟总时间。DynamicMs 已经包含 FixedMs，不应再次相加。
