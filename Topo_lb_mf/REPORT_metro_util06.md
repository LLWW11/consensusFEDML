# Metro / util=0.6 两图 MCMF 首次运行报告

## 运行配置

| 项 | 值 |
|---|---|
| 拓扑 | Metro, 38 节点, Cloud=18 |
| 时隙层数 | L = 8 |
| 波形数 | num_wave = 5 |
| 负载 | util = 0.6 (percent = 0.4) |
| 客户端 | 37 (排除 Cloud) |
| 候选中继 | 34 (1 <= hop <= 4) |
| 随机种子 | rng(20260712) |
| 折叠后可用波形层 | 5, 容量总和 600 |

## 结果 A: 固定 EdgeSet [7 8 9 12 20 27]

```
served=37  uplink=6  maxLayer=1  valid=1  status=optimal  cost=714
active relays: n7@L1 n8@L1 n9@L1 n12@L1 n20@L1 n27@L1
clients per relay: [8 5 10 6 3 4]
direct-to-cloud: 1 clients (35)
time = 142.6 ms
```

## 结果 B: Open/Swap/Close 在 MCMF 评估器上

```
best EdgeSet = [12 20 27]  (330 evaluations, 6.28 s, 19.0 ms/eval)
served=37  uplink=3  maxLayer=2  valid=1  status=optimal  cost=1142
active relays: n12@L1 n20@L2 n27@L1
clients per relay: [18 4 4]
direct-to-cloud: 11 clients
```

## 结果 C: 旧版 intlinprog baseline (同一固定 EdgeSet)

```
groups=6  clients=37  maxLayer=6  valid=1  cost=295.0  time=1436.2 ms
```

## 关键解读

1. **覆盖数一致**: 两条路径都达到 37/37,即无损失。
2. **时延层数**: MCMF 给 maxLayer=1,intlinprog 给 maxLayer=6。MCMF 的时隙
   选择是目标函数的一部分(intlinprog 里 maxLayer 是事后统计),所以它主动
   把交付压到最早时隙。
3. **搜索行为**: 同样的覆盖数 37 下,MCMF 搜索收敛到 3 个中继
   ([12 20 27]),而不是 6 个。这不是退化,而是因为优化目标只有覆盖数,
   3 个中继已经足够,越少的分组在 `OptimObj` 里聚合时间越低。
4. **成本不可直接比较**: 714 vs 295 是两套不同的成本模型。旧模型里的
   `DissipationCost=10` 在新模型里**不存在**,所以数值不能对比。
5. **速度**: 单次求解 142.6 ms,比 intlinprog 的 1436.2 ms 快约 10 倍。
   但 142.6 ms 里绝大部分是 `hopdist` 的 O(V*E) 循环,不是 MCMF 本身。
