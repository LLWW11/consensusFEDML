# 四臂 MCMF 服务器计时

## 运行

在与两阶段实验相同的服务器和并行配置下，将计时版压缩包解压到单独目录，在该目录的 MATLAB 中执行

```matlab
test_U_timed
```

默认依次运行 Metro、OPEN、USNET、Germany50、TA2，U 从 0.1 至 0.8，每档 1000 轮。共 40000 个快照，每个快照计算四臂。每档独立保存检查点，重新执行同一命令可续跑。不要向同一目录并发提交相同拓扑。另有以下调用方式。

```matlab
% 单独运行一个拓扑
test_U_timed('TA2')

% 每档 3 轮，只用两个工作进程，结果与正式实验分开
test_U_timed([],3,'Smoke',2)
```

默认并行池由 MATLAB 配置决定。两阶段回传归档中的 MATLAB 为 R2023b，未保存进程数。建议使用与当时相同的进程池大小、CPU 配额和服务器负载条件，避免同时运行其他大任务。切换机器、修改源代码或更改并行环境后应使用新结果目录。续跑会复用原计时，不会重测已完成的档位。

原有 test_U、test_F、test_L 入口也包含计时，仍按各自的 settings.Topology 运行单拓扑，保存至 Results 并绘图。新文件使用 _timed 后缀，不替换旧版 _early.mat。五拓扑批量入口无需图形界面。

## 回传与核对

将 Results/Topo_L8_Dura200_U_timed 下五个 Topo_拓扑名 目录中的 *_early_timed.mat 拷回本地 Topo_MCMF 下相同位置，保留目录层级。checkpoints 留在服务器即可。

本地同级目录已有 Topo_opt_MultiTopo_server 的两阶段结果时，可以执行

```matlab
summary = compare_solver_times;
```

比较函数检查种子、节点、时间参数、四臂定义和两个普通 FL 对照，写入计时根目录的 paired_solver_times.csv。每行对应一个拓扑、一个实验臂和一个利用率。MeanDeltaMs 为 MCMF 版均值减两阶段版均值，MeanRatio 为两版均值之比，大于 1 表示 MCMF 版用时更多。MCMFFasterRate 是 MCMF 版求解时间更短的轮次比例。两个普通 FL 臂在两版都调用 CommonFL_v3，其耗时差可辅助识别环境变化。若同一拓扑的两个普通 FL 也有系统性差距，应先核查测试环境，再解释算法性能。

## 计时字段

四个后缀为 HFLSnF_fix、HFLnoSnF_fix、FLSnF、FLnoSnF。逐轮矩阵的行是轮次，列是扫描档位，列顺序见 sweep_values。与两阶段程序一致，每个快照只生成一次容量矩阵，然后在同一工作进程内依次运行四臂。

| 字段前缀 | 内容 |
|---|---|
| solver_seconds_ | 逐轮求解器墙钟耗时，单位秒 |
| solver_mean_seconds_ | 各档平均耗时 |
| solver_median_seconds_ | 各档中位耗时 |
| solver_p95_seconds_ | 各档第 95 百分位耗时 |
| maxflow_calls_ | 普通最大流调用次数，分层臂包含截止层预检与搜索上界，两个普通 FL 臂各调用一次 |
| mcmf_calls_ | 最小费用流求解器调用次数，普通 FL 为零 |
| uplink_candidates_ | 分层臂各次预约搜索实际生成的候选总数，不含空选项，不等于状态扩展次数 |
| beam_truncated_ | 分层臂是否至少一次发生束宽截断，包含提前到云试探 |

以 HFLSnF 为例，solver_seconds_HFLSnF_fix 包括 solve_fixed_relay_mcmf 内部建图、所有成功或失败试探、搜索、最小费用流和路径分解。随机轨迹生成、有效容量计算、单层截取、排队、归档和绘图均在计时范围之外。JIT 首次调用和工作进程间的资源竞争可能影响测量，保留所有轮次并同时报告均值、中位数和 P95。

原来的 time_、transport_time_、time_agg_ 和 total_time_ 仍表示模拟时间。求解器实测秒数单独存放。pool_size 记录各档并行池大小，worker_limit 为调用者指定的并行上限，两者均不表示每个时刻实际活跃的工作进程数。
