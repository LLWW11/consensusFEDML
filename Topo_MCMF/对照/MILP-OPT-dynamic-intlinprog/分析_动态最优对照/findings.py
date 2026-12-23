"""生成中文报告并核对逐轮证据。报告区间保留全体快照，未证明部分不以零替代。"""
from verify import np,pd,ad,root,out,getdata,proofdir
from dashboard import build
from scipy.io import loadmat

def interval(x,y,d=4):
    """按指定小数位显示结果，未闭合时向外取整以保持包络。"""
    if abs(x-y)<1e-10:return f'{x:.{d}f}'
    m=10**d
    return f'{np.floor(x*m+1e-7)/m:.{d}f}～{np.ceil(y*m-1e-7)/m:.{d}f}'

def validate(t):
    """按原始变量语义回放新增见证，对照每个最终结论，并检查跨预算传递的方向。"""
    assert len(t)==40000 and not t.duplicated(['Topology','U','Round']).any()
    assert (t.PL2<=t.PH2).all() and (t.PLAll<=t.PHAll).all()
    assert (t.PL2<=t.PLAll).all() and (t.PH2<=t.PHAll).all()
    assert (t.PHAll<=t.UpperAll).all()
    assert (t.Lo2>=9*t.FixedP-t.FixedD).all() and (t.Hi2<=t.HiAll).all()
    assert (t.LoAll>=t.Lo2).all() and (t.LoAll<=t.HiAll).all() and (t.Lo2<=t.Hi2).all()
    for k in ['2','All']:
        assert (t['Exact'+k]==(t['Lo'+k]==t['Hi'+k])).all()
        assert (t['CountExact'+k]==(t['PL'+k]==t['PH'+k])).all()
        assert (t['TL'+k]<=t['TH'+k]).all()
    data=t.set_index(['Topology','U','Round'])
    count=0
    for folder in [proofdir,out/'limits']:
        for f in sorted(folder.glob('*.npz')):
            name,u,i,digest,suffix=f.stem.split('_')
            key=(name,int(u)/10,int(i))
            r=data.loc[key]
            if not r.Archive.startswith(digest):continue
            s=getdata(name)
            with np.load(f) as z:
                k='All' if suffix.startswith('All') else '2'
                m=ad.check(ad.graph(s,int(i)-1,int(u)-1),z['vector'].astype(int),s,np.inf if k=='All' else 2)
                assert m['Score']==int(z['score'])<=r['Lo'+k],(key,m,k,r['Lo'+k])
                assert m['Score']<=r.LoAll
                if m['NewCount']<=2:assert m['Score']<=r.Lo2,(key,m,r.Lo2)
                count+=1
    for key,expected in [(('TA2',.8,285),(56,37,40,57,57)),(('Germany50',.8,32),(37,37,45,49,49)),(('Germany50',.7,139),(13,15,17,17,23))]:
        r=data.loc[key]
        assert r.BothExact and (r.FixedP,r.V2Served,r.DynamicTwoServed,r.PL2,r.PLAll)==expected
    return count

def report():
    """将预算效应、同预算差距、条件延迟、求解时间及验证边界写入分析报告。"""
    a=pd.read_csv(out/'paired.csv')
    s=pd.read_csv(out/'summary.csv')
    g=pd.read_csv(out/'segments.csv')
    count=validate(a)
    t=s[s.U==0].set_index('Topology');r=t.loc['ALL']
    stop=g[g.Type=='stop'].set_index('Value')
    zone=g[(g.Type=='zone')&(g.Value=='True')].iloc[0]
    load=g[(g.Type=='load')&(g.Value=='True')].iloc[0]
    ng=stop.loc['no_gain']
    assert len(s)==54 and r.N==40000 and r.V2LossL>r.BudgetH
    wall=[loadmat(next((root/('OPT-'+k)/'Results/epoch1000').glob('run_*.mat')),simplify_cells=True)['elapsedSeconds'] for k in ['2','All']]
    rawcommon=a[(a.Certified2==1)&(a.CertifiedAll==1)]
    assert len(rawcommon)==37631 and (a.Score2>a.ScoreAll).sum()==6
    same=a[a.DynamicTwoServed==a.V2Served]
    joint=a[a.BothExact]
    loss=int(a.V2LossL.sum());high=int(a.V2LossH.sum())
    recover=int(a.FixedRecovery.sum())
    gap=int(a.BudgetH.sum())
    share=loss/(loss+gap)
    counter=a[(a.Topology=='USNET')&(a.U==.8)&(a.Round==712)].iloc[0]
    assert counter.RawAbsGap2==0 and counter.Served2==19 and counter.Last2==7
    assert counter.Lo2==counter.Hi2==173
    md=f"""# 动态选边最优性分析

[交互图表](动态选边对照.html) · [分组统计](summary.csv) · [逐轮配对](paired.csv) · [待核轮次](pending.csv) · [异常与补算](exceptions.csv)

五种拓扑、八档利用率、每档 1,000 轮，两套预算使用相同的 40,000 个网络快照。统计单位是一次调度，所有快照等权。两套预算合计 80,000 次服务器调用。

## 结论

**先改进同预算下的调度与搜索，再测试更多新增节点。** V2 平均交付 {r.V2P:.4f} 人。在新增上限同为两个的条件下，仍有每轮 {interval(r.V2LossL,r.V2LossH)} 人的提升空间。达到 OPT-2 后，解除新增限制还能多交付 {interval(r.BudgetL,r.BudgetH)} 人。即使取同预算差距的下界和放宽预算收益的上界，前者仍占 V2 到 OPT-All 总人数差距的至少 {np.floor(share*1000)/10:.1f}%。

这是根据每轮可行解和上界得到的确定性范围。仍有 {40000-int(r.BothExact):,} 个快照至少一套预算的联合目标未定，不能把全量结果写成一个精确最优均值。下表保留所有轮次。统计表的上下界未人为取中点。

|方案|平均交付人数|平均模拟传输时间|全员交付率|服务器单轮均值（秒）|
|---|---:|---:|---:|---:|
"""
    for k,n in [('TwoStage','固定两阶段'),('A5','固定 A5'),('Fixed','固定最优 OPT-0'),('V2','动态 V2'),('DynamicTwo','动态两阶段')]:
        md+=f"|{n}|{r[k+'P']:.4f}|{r[k+'T']:.3f}|{r[k+'Full']:.2%}|{r[k+'Sec']:.4f}|\n"
    for k in ['2','All']:
        md+=f"|OPT-{k}|{interval(r['PL'+k],r['PH'+k])}|{interval(r['TL'+k],r['TH'+k],3)}|{interval(100*r['FullL'+k],100*r['FullH'+k],2)}%|{r['MeanSec'+k]:.4f}|\n"
    md+=f"""
目标按 9P−D 排序。P 是交付客户端数，D 是最后到云时间片（0 至 8），多一人优先于任何提前完成。模拟传输时间等于 100+16D，零交付计 100。聚合、总时长、组数及启用节点数均未作为第三级目标。OPT-All 仍限于原固定集合与距云一至四跳候选的并集。

## 按拓扑和负载定位

|拓扑|固定最优|V2|动态两阶段|OPT-2|OPT-All|同预算尚可增员|解除上限可再增员|
|---|---:|---:|---:|---:|---:|---:|---:|
"""
    for n,q in t.iterrows():
        md+=f"|{n}|{q.FixedP:.4f}|{q.V2P:.4f}|{q.DynamicTwoP:.4f}|{interval(q.PL2,q.PH2)}|{interval(q.PLAll,q.PHAll)}|{interval(q.V2LossL,q.V2LossH)}|{interval(q.BudgetL,q.BudgetH)}|\n"
    md+=f"""
U=0.7 和 0.8 合计占样本的 25%，同预算至少能多交付 {round(load.N*load.V2LossL):,} 人次。其中 Germany50 和 TA2 的这两档共 4,000 轮，仅占样本的 10%，每轮还有 {interval(zone.V2LossL,zone.V2LossH)} 人的改进空间。推荐先用这四档做小规模消融，再回到全部 40 档验证。

|U|固定最优|V2|动态两阶段|OPT-2|OPT-All|OPT-2 单轮秒数|OPT-All 单轮秒数|
|---|---:|---:|---:|---:|---:|---:|---:|
"""
    for q in s[(s.Topology=='ALL')&(s.U>0)].itertuples():
        md+=f"|{q.U:.1f}|{q.FixedP:.4f}|{q.V2P:.4f}|{q.DynamicTwoP:.4f}|{interval(q.PL2,q.PH2)}|{interval(q.PLAll,q.PHAll)}|{q.MeanSec2:.3f}|{q.MeanSecAll:.3f}|\n"
    md+=f"""
## 区分搜索、预约和新增预算

V2 相比固定最优净增 7,401 人次。它在 4,675 轮超过固定最优，共多交付 12,337 人次，也在 1,503 轮少交付 {recover:,} 人次。把固定最优作为理想保底，可以追回后者。即便如此，OPT-2 仍可在每轮取 V2 与固定最优中更好的方案之上，再多交付 {loss-recover:,} 至 {high-recover:,} 人次。这部分包括选边、聚合时机、回云预约和接入分配的联合优化，不能单凭这组对照进一步归因。

|V2 停止条件|轮数|确定仍能增员的轮数|同预算平均人数差|放宽预算平均增益|
|---|---:|---:|---:|---:|
"""
    for k,n in [('full','固定解已全员'),('upper','达到放宽上界'),('no_gain','未找到增员方案'),('iterations','达到迭代次数'),('budget','用完局部最大流调用次数')]:
        q=stop.loc[k]
        md+=f"|{n}|{int(q.N):,}|{int(q.CountWin2):,}|{interval(q.V2LossL,q.V2LossH)}|{interval(q.BudgetL,q.BudgetH)}|\n"
    md+=f"""
V2 的 3,743 个 `no_gain` 快照全部只实际启用零个或一个新增节点，至少 {int(ng.CountWin2):,} 轮可在原预算内增员。代码最多检查四个优先候选，每轮只精化一个入围方案，并要求严格增员。未找到增益只能说明当前搜索未找到更优方案。可分别测试放宽候选数、扩大共同重排的预约范围，以及保留一个同人数中间方案。三项分别测量增员、同人数完成时间及新增求解用时，避免把不同改动的效果混在一起。

动态两阶段相对 V2 净增 6,863 人次。实际新增超过两个的 3,141 轮贡献 6,532 人次，其余 36,859 轮净增 331 人次。两组难度不同，不能将 6,532 人次解释为新增预算的因果收益。按同一快照对比 OPT-All 与 OPT-2，至少 {int(r.BudgetCountWin):,} 轮确实需要放宽限制才能增员，至少 {int(r.BudgetCountTie):,} 轮人数必然相同。

## 时间只在人数相同时解释

- 相同预算下，V2 至少有 {int(r.CountTie2):,} 轮已达到最优人数，至少 {int(r.CountWin2):,} 轮可以增员。已确定人数和最早完成片、且 V2 人数相同的 {int(r.EqualN2):,} 轮中，V2 有 {int(r.SlowerN2):,} 轮更晚，平均多用 {r.EqualDelay2:.3f} 个模拟时间单位（含并列）。
- 动态两阶段与 OPT-All 同人数且联合目标已定的 {int(r.EqualNAll):,} 轮中，平均多用 {r.EqualDelayAll:.3f} 个模拟时间单位。动态两阶段与 V2 同人数的 {len(same):,} 轮中，前者平均多用 {16*(same.DynamicTwoLast-same.V2Last).mean():.3f}。
- 两套预算联合目标均已确定的 {len(joint):,} 轮里，有 {int(r.BudgetEqualN):,} 轮交付人数相同，其中 {int(r.BudgetFaster):,} 轮解除限制后更早，平均节省 {r.BudgetEqualSaving:.3f} 个模拟时间单位（含并列）。这些是条件均值，不能视为全体平均改善。

## 三轮有代表性的快照

|快照|固定 A5|固定最优|V2|动态两阶段|OPT-2|OPT-All|说明|
|---|---:|---:|---:|---:|---:|---:|---|
|TA2，U=0.8，第 285 轮|36|56|37|40|57|57|V2 少 20 人，其中 19 人在固定集合内就能追回。两套最优都在第 6 片完成。|
|Germany50，U=0.8，第 32 轮|36|37|37|45|49|49|V2 启用一个新增节点后停止。OPT-2 在第 5 片交付全员。OPT-All 某个解用了七个新增节点，仍与两个节点的方案同分。|
|Germany50，U=0.7，第 139 轮|12|13|15|17|17|23|两套最优均在第 3 片完成，解除上限可再交付 6 人。|

## 求解耗时和复核进度

|指标|OPT-2|OPT-All|
|---|---:|---:|
|服务器提交|40,000|40,000|
|MATLAB 内部通过|38,417|38,565|
|其中直接达到人数和时间界|32,384|33,515|
|限时停止 / 低于已知可行解|1,582 / 1|1,432 / 3|
|已发现原通过解被更优解推翻|{int(r.Refuted2):,}|{int(r.RefutedAll):,}|
|原未通过，现已确定联合目标|{int(r.Recovered2):,}|{int(r.RecoveredAll):,}|
|人数已确定|{int(r.CountExact2):,}|{int(r.CountExactAll):,}|
|人数与最早完成片均已确定|{int(r.Exact2):,}|{int(r.ExactAll):,}|
|单轮中位数 / P95（秒）|{r.P50Sec2:.4f} / {r.P95Sec2:.2f}|{r.P50SecAll:.4f} / {r.P95SecAll:.2f}|
|内部未通过轮的累计耗时占比|{r.FailedShare2:.2%}|{r.FailedShareAll:.2%}|
|服务器整套运行（秒）|{wall[0]:,.2f}|{wall[1]:,.2f}|

两套均使用 40 个进程，每档整批一次 parfor。单轮 WallSec 按 solver_call_wall_seconds 统计，包含建模、求界、短试、重试、内部校验和解码。每套运行时间另含环境检查、池管理、归档等。两套顺序合计 {sum(wall)/3600:.3f} 小时。U=0.7 这一档两套分别有 538 和 540 轮未通过，U=0.8 降至 308 和 290 轮，解释了耗时峰值。现有归档没有完整分支树，无法据此确认具体搜索瓶颈。

MILP 的均值包含未完成的尝试，不能作为保证每轮都证明最优的成本。V2 和动态两阶段来自历史同输入实测，硬件负载与运行批次可能不同。独立复核未计入服务器时间，额外记录的两轮本地逐任务时间相加约 {(r.Audit2+r.AuditAll+r.ExtraSec)/3600:.2f} 个进程小时，排除数据加载、初次回放及汇总，不能直接当作实际等待时间。

原通过解中已有 {int(r.Refuted2+r.RefutedAll)} 条被更优可行解推翻，其中 {int((a.PL2>a.Served2).sum()+(a.PLAll>a.ServedAll).sum())} 条确定少算了人数。例如 USNET 在 U=0.8 第 712 轮，OPT-2 原记录为 19 人、第 7 片完成，退出标志为 1，报告绝对间隙为 0。独立求解证明了 20 人、第 7 片完成的方案，得分从 164 提高到 173。仅重跑原先失败的轮次无法修正这类记录。异常表保留原始结果；筛选 Refuted2 或 RefutedAll 可以定位。

## 证据和复现范围

1. 对两套 MAT、逐轮 CSV、检查点容量、候选集合、种子、时间轴和历史基线校验配对。逐个回放 76,982 份内部通过的整数见证，检查共享容量、两类流守恒、每边缘单次聚合、实际新增预算与到云时间。原始归档保留不变。内部同时通过的 37,631 轮中，有 6 轮 OPT-2 目标严格高于 OPT-All，说明可行且报告间隙为零仍可能遗漏更优解。
2. 以放宽回云容量后的接入最大流 B(d) 作上界。若 P=B(8) 且 B(D−1)<P，则人数和最早完成片均已证明。零交付单独检查。固定最优、V2 及新增数符合预算的历史动态两阶段调度提供已知可行下界，依赖历史调度符合本模型。历史方法在本次按归档核对，未重新生成每条历史路径。
3. 同时直接达界的 31,965 轮无需再解。其余 8,035 轮使用两套预算的可行域包含关系及 SciPy HiGHS 独立求解，第一轮每次限 1.5 秒。要求至少多一分，或在缺少见证时从已知可行目标重求。对未决轮次补做固定截止片人数检验，每次限 0.42 秒，接入流可连续放松，只有原模型整数回放通过的解才能提高可行下界。共重新回放 {count:,} 份本地补充向量。超时未返回证明时保留区间，不将超时当作不可行。
4. 每轮预算增益下界取 max(0, OPT-All 人数下界减 OPT-2 人数上界)，上界取 OPT-All 人数上界减 OPT-2 人数下界，再跨快照求均值。时间以可行人数下界的最早可能到达片和已证明条件下的最晚完成片包络。所有区间是问题的界，与统计置信区间含义不同。
5. `paired.csv` 中 Served、Last、Certified 为服务器原字段，PL / PH 为人数下上界，TL / TH 为模拟时间下上界，Lo / Hi 为联合目标下上界。后缀 2 或 All 表示预算。Exact 表示最终联合目标已确定，CountExact 表示人数已定。State 只记录第一轮判定，Refuted 标出有更高可行分数的原通过解。分组表中 ALL 合并拓扑，U=0 合并八档。

本目录的脚本只处理分析数据。复现顺序为 `replay.py`、`verify.py 1.5 8`、`tighten.py 0.42 2`、`summarize.py`、`findings.py`，使用 Python、NumPy、SciPy 与 pandas，保留相邻历史工程和对比表。不同计算环境下限时内可补齐的轮数会变化。若用于论文的完整最优均值，仍需继续求解待核轮次并排除更优整数解。
"""
    (out/'分析报告.md').write_text(md,encoding='utf-8')
    build()
    print('见证复查通过',count,'配对',len(a),'两套均确定',len(joint))

if __name__=='__main__':
    assert __debug__
    report()
