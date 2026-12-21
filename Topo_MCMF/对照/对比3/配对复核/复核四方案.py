import pandas as pd,numpy as np,scipy.io as io
from pathlib import Path
base=Path(__file__).resolve().parents[3];root=base/'对照'; out=root/'对比3'
src=root/'TopoOpt_2StageMF_MultiTopo_server'
p=pd.read_csv(out/'data/per_snapshot.csv')
d=p.rename(columns=lambda c:c.replace("Dyn2S_","D").replace("MCMFDyn_","V"))
d=d.assign(g=d.DServed-d.VServed,dt=d.DTransport-d.VTransport,w=d.DServed>d.VServed,l=d.DServed<d.VServed,full=d.DFull.astype(int)-d.VFull.astype(int),extra=d.DMs-d.VSolverMs,above=d.DServed>d.VUpperAll,overfix=d.DServed>d.VUpperFixed)
h=d[d.U==.8]

dest=out/'配对复核'
dest.mkdir(exist_ok=True)
def read(path,fields):
    # 仅提取与配对有关的字段，绕过无关的 MATLAB 对象。
    return io.loadmat(path,squeeze_me=True,struct_as_record=False,variable_names=fields.split())
def flatten(v):
    # 按原边缘顺序读取每个组中的实际交付客户端。
    if np.asarray(v).dtype!=object:return (tuple(np.atleast_1d(v)),)
    return tuple(tuple(np.atleast_1d(group)) for group in np.atleast_1d(v))
parts=[]
assert len(d)==40000 and not d.duplicated(['Topology','U','Seed']).any()
for n,q in d.groupby('Topology'):
    q=q.sort_values(['Round','U']).copy()
    f,=src.glob('Topo_2StageMF_Dynamic_server/Results/Dynamic_2StageMF/Topo_'+n+'/*epoch1000.mat')
    v,=(base/'动态边缘').rglob(n+'_dynamic_v2*epoch1000.mat')
    o,=src.glob('TopoOpt_2StageMF_MultiTopo_server/Results/Topo_L8_Dura200_U/Topo_'+n+'/*epoch1000.mat')
    fields='time_axis topology_seed_matrix'
    a=read(f,fields+' link_indices link_capacity fixed dynamic total_util settings stats')
    b=read(v,fields+' fixed dynamic settings stats')
    c=read(o,fields+' link_indices link_capacity actual_c2e_map_HFLSnF_fix')
    for k in fields.split()+['link_indices','link_capacity']:
        assert np.array_equal(a[k],c[k])
        if k in fields.split():assert np.array_equal(a[k],b[k])
    assert np.array_equal(a['settings'].EdgeSet,b['settings'].EdgeSet)
    assert np.array_equal(q.Seed,a['topology_seed_matrix'].ravel()) and np.array_equal(q.U,np.tile(a['total_util'],1000))
    assert np.array_equal(q.VUpperAll,b['stats'].UpperAll.ravel())
    assert np.array_equal(q.VStop,b['stats'].Stop.ravel())
    assert np.array_equal(q.DNewRelays,[len(set(np.atleast_1d(x))-set(a['settings'].EdgeSet)) for x in a['dynamic'].Relays.ravel()])
    assert np.array_equal(q.DSearchServed,[z.SearchServed for z in a['stats'].ravel()])
    for key,arm,ms in [('D',a['dynamic'],'DMs'),('V',b['dynamic'],'VSolverMs'),('F',a['fixed'],'DFixedMs'),('A',b['fixed'],'VBaseSolverMs')]:
        for metric in ['Served','Groups','TransportTime','AggregationTime','TotalTime','Largest' ]:
            val=np.array([max([0]+[len(g) for g in flatten(m)]) for m in arm.Map.ravel()]) if metric=='Largest' else getattr(arm,metric).ravel().astype(float)
            lab=key+metric.replace('TransportTime','Transport')
            if lab in q:assert np.array_equal(q[lab],val)
            q[lab]=val
        assert np.allclose(q[ms],arm.Seconds.ravel()*1000,atol=.001)
        assert (q[key+'TotalTime']==q[key+'Transport']+2*(q[key+'Groups']+q[key+'Largest'])).all()
    for m,r in zip(a['fixed'].Map.ravel(),c['actual_c2e_map_HFLSnF_fix'].ravel()):
        assert flatten(m)==flatten(r)
    q['rosterSame']=[set(sum(flatten(i),()))==set(sum(flatten(j),())) for i,j in zip(a['dynamic'].Map.ravel(),b['dynamic'].Map.ravel())]
    parts.append(q)
    print(n,'OK',flush=True)
d=pd.concat(parts,ignore_index=True)
d['total']=d.DTotalTime-d.VTotalTime
d['agg']=d.DAggregationTime-d.VAggregationTime
d['tie']=d.g==0
d['slack']=d.VUpperAll-d.VServed
d['ratio']=d.g/d.Clients*100
d['cert']=d.VServed==d.VUpperAll
d['extraR']=d.DNewRelays>2
d['tiediff']=d.tie & ~d.rosterSame
d.to_csv(dest/'核对明细.csv',index=False,encoding='utf-8-sig')
# 同一个种子在五拓扑八档重复，整组抽样避免将同源行当成独立样本。
rng=np.random.default_rng(20261221)
W=rng.multinomial(1000,np.ones(1000)/1000,3000)/1000
def summary(q,name,u):
    """计算同一快照的两阶段动态减 V2 的均值与配对区间。"""
    r=dict(拓扑=name,利用率=u,轮次=len(q),两阶段胜=q.w.sum(),平=q.tie.sum(),V2胜=q.l.sum(),同人数不同名单=q.tiediff.sum())
    for key,name in zip('FDAV',['两阶段固定','两阶段动态','A5','V2']):
        for field,label in zip(['Served','Transport','AggregationTime','TotalTime','Groups'],['人数','传输','聚合','总时间','组数']):
            r[name+label]=q[key+field].mean()
        r[name+'全员率%']=100*(q[key+'Served']==q.Clients).mean()
        r[name+'均耗时秒']=q[dict(F='DFixedMs',D='DMs',A='VBaseSolverMs',V='VSolverMs')[key]].mean()/1000
    r['均耗时比']=q.DMs.sum()/q.VSolverMs.sum()
    r['两阶段较快%']=100*(q.DMs<q.VSolverMs).mean()
    for k in ['DMs','VSolverMs']:
        r[k+'中位秒']=q[k].median()/1000
        r[k+'P95秒']=q[k].quantile(.95)/1000
    vals=q.groupby('Seed')[['g','full','dt','agg','total']].mean()
    ci=np.quantile(W@vals.to_numpy(),[.025,.975],axis=0)
    for col,label,lo,hi in zip(vals,['人数差','全员率差','传输差','聚合差','总时间差'],*ci):
        r[label]=q[col].mean()
        r[label+'下限']=lo
        r[label+'上限']=hi
    return r
rows=[]
for name,q in [('全部',d),*d.groupby('Topology')]:
    for u,x in [('全部',q),*q.groupby('U')]:
        rows.append(summary(x,name,u))
s=pd.DataFrame(rows)
s.to_csv(dest/'四方案配对区间.csv',encoding='utf-8-sig',index=False,float_format='%.7f')
# 只使用运行 V2 后可观测的信息决定是否启动两阶段，人数持平时保留 V2。
big=d.Topology.isin(['Germany50','TA2'])
stuck=d.VStop=='no_gain'
rules={'只用 V2':d.g!=d.g,'两大拓扑无改进且余量至少5':big&stuck&(d.slack>=5),'两大拓扑无改进':big&stuck,'全部无改进':stuck,'全部未达界':~d.cert,'全部双跑':d.g==d.g}
sim=[]
for name,mask in rules.items():
    use=mask&d.w
    sim.append(dict(策略=name,追加调用=mask.sum(),采用两阶段=use.sum(),多交付人次=d.g[use].sum(),平均人数=d.VServed.mean()+d.g[use].sum()/len(d),全员率百分比=100*(d.VFull.mean()+d.full[use].sum()/len(d)),模拟传输=d.VTransport.mean()+d.dt[use].sum()/len(d),估算秒=(d.VSolverMs.sum()+d.DMs[mask].sum())/len(d)/1000))
sim=pd.DataFrame(sim)
sim.to_csv(dest/'追加搜索回放.csv',encoding='utf-8-sig',index=False)
print(s.loc[(s.利用率==.8)|(s.利用率=='全部'),['拓扑','利用率','人数差','人数差下限','人数差上限','总时间差','均耗时比']].round(4).to_string(index=False))
print(sim.round(4).to_string(index=False))
# 报告使用同一批数据和内嵌样式，便于离线查看。
def tbl(t):
    """将数据框排成可横向滚动的数值表。"""
    return '<div class="scroll">'+t.to_html(index=False,border=0,float_format=lambda x:f'{x:.3f}')+'</div>'
def series(q):
    """列出两种动态算法的同档差值与耗时。"""
    return tbl(pd.DataFrame({'拓扑':q.拓扑,'U':q.利用率,'动态两阶段':q.两阶段动态人数,'V2':q.V2人数,'人数差':q.人数差,'95% 区间':[f'[{a:.3f}, {b:.3f}]' for a,b in zip(q.人数差下限,q.人数差上限)],'传输差':q.传输差,'总时间差':q.总时间差,'两阶段秒':q.两阶段动态均耗时秒,'V2 秒':q.V2均耗时秒,'耗时比':q.均耗时比}))
def bars(values):
    """以零为中心显示各拓扑净增人次。"""
    a=''
    for n,x in values.items():
        left=12+min(0,x/50)
        color='#006c66' if x>0 else '#c56434'
        a+=f'<div class="bar"><span>{n}</span><div><i style="margin-left:{left}%;width:{abs(x)/50}%;background:{color}"></i></div><b>{x:+,}</b></div>'
    return a
t=s.iloc[0]
four=pd.DataFrame([[lab]+[t[k+v] for v in ['人数','全员率%','传输','聚合','总时间','均耗时秒']] for lab,k in zip(['固定两阶段','动态两阶段','固定 MCMF A5','动态 MCMF V2'],['两阶段固定','两阶段动态','A5','V2'])],columns=['方案','交付人数','全员率 %','传输','聚合','总时间','求解秒'])
z=d.groupby(['VStop','extraR']).g.agg(['size','sum','mean']).reset_index()
z.columns=['V2 停止原因','两阶段新增节点超过 2 个','轮次','净增人次','均增人数']
z.iloc[:,0]=z.iloc[:,0].replace({'iterations':'达到迭代上限','budget':'预算用尽','full':'初始全员','upper':'达到上界','no_gain':'当前步未增员'})
z['两阶段新增节点超过 2 个']=z['两阶段新增节点超过 2 个'].map({True:'是',False:'否'})
html="""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>四方案配对复核｜动态选边</title>
<style>body{background:#eff4f5;color:#17354a;margin:0 auto;max-width:1140px;padding:20px;font:16px/1.8 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}header,section{padding:22px 28px;margin:16px 0;background:white;border-radius:14px}header{background:#103447;color:white}header b{color:#91eada}h1,h2{line-height:1.45}h1{font-size:29px}h2{font-size:22px}a,b{color:#046862}.scroll{overflow:auto}table{width:100%;font-size:14px;border-collapse:collapse;white-space:nowrap}th,td{padding:8px;text-align:right;border-bottom:1px solid #dae4e7}th{background:#eaf3f4}tr>*:first-child{text-align:left}tr:hover{background:#ecf9f5}aside{background:#fdf4e9;border-left:4px solid #c56434;padding:12px;margin:15px 0}.bar{display:grid;grid-template-columns:100px auto 72px;align-items:center;margin:8px 0}.bar div{background:linear-gradient(to right,#eef3f4 12%,#90a6ad 12%,#90a6ad 12.2%,#eef3f4 12.2%)}i{display:block;height:15px}.bar b{text-align:right}summary{color:#006c66;cursor:pointer}small{color:#526e7f}@media(max-width:640px){body{padding:5px}section,header{padding:15px}}</style>
<header>五拓扑　/　八档负载　/　40,000 对快照　/　2026.12.21
<h1>动态两阶段平均多交付 0.172 人，求解均耗时为 V2 的 30.2 倍</h1>
<p>以实际交付人数为目标，动态两阶段领先。计入求解成本和通信时间，<b>建议默认使用动态 MCMF V2，重点改进 Germany50 与 TA2 的局部搜索。</b></p></header>
<section><h2>01　四种方案使用同一批快照</h2>"""+tbl(four)+"""
<p>动态两阶段对 V2 为 2,995 胜、35,838 平、1,167 负，累计多交付 6,863 人次，平均人数差的配对 95% 区间为 0.159 至 0.184。全员交付多 318 轮。V2 平均传输少 4.209，聚合少 1.391，模拟总时间少 5.600。</p>
<p>同人数中有 490 轮名单不同。限定在名单完全相同的 35,348 轮，V2 仍平均少用 4.654 个传输时间单位、5.918 个总时间单位。这里比较客户端身份，允许边缘分组不同。</p>
<aside>固定方案耗时取本次各自动态算法的初始化计时，动态耗时已包含固定求解。两套算法来自不同运行批次，耗时反映各自实际运行环境。模拟时间与计算秒数分开报告。</aside></section>
<section><h2>02　差距随网络利用率变化</h2>
<p>下表差值均为动态两阶段减动态 MCMF V2。耗时比取两者平均耗时之比。人数差的 79.8% 来自 U=0.7 和 0.8。</p>"""+series(s[(s.拓扑=='全部')&(s.利用率!='全部')])+"""
<p>中位求解耗时为 0.238 秒与 0.153 秒，P95 为 116.00 秒与 2.32 秒。动态两阶段仍在 32.26% 的快照上更快。U=0.5 时它在 54.8% 的快照上更快，但平均耗时达到 V2 的 14.4 倍。少量昂贵搜索拉高了均值。</p></section>
<section><h2>03　各拓扑贡献的净增人次</h2>"""+bars(d.groupby('Topology').g.sum().sort_values(ascending=False))+"""
<p>Germany50 与 TA2 占总体差额的 92.2%。在 U=0.8 下，两者分别相差 1.794 和 1.290 人。与此前跨批次均值对照相比，Germany50 的差距缩小，TA2 的差距扩大。Metro 与 OPEN 在这一档的区间跨零。</p>"""+series(s[(s.拓扑!='全部')&(s.利用率==.8)])+''.join('<details><summary>'+n+' 各档明细</summary>'+series(s[(s.拓扑==n)&(s.利用率!='全部')])+'</details>' for n in d.Topology.unique())+"""</section>
<section><h2>04　V2 在哪里漏掉了增员机会？</h2>
<p>34,997 轮 V2 已达到全候选放宽人数上界，其中动态两阶段没有一次超过 V2。两阶段胜出的 2,995 轮全部位于剩余 5,003 轮。V2 因预算耗尽而停的 53 轮仅贡献净差 87 人次。</p>
<p><b>关键的 1,687 轮</b>满足两个条件。V2 当前步骤未找到增员方案，且两阶段最终边缘集合中有至少 3 个节点来自预设固定集合之外。这些快照只占 4.22%，却贡献了 5,523 人次，占总净差的 80.5%。</p>"""+tbl(z)+"""
<aside>新增节点数量是搜索后的观察量，不能在决定是否搜索时提前使用。V2 同时限制局部候选、冻结范围和新增节点数。分组关联无法单独证明某一项限制是原因。</aside>
<p>例子为 Germany50，U=0.8，种子 20261336。V2 交付 26 人，两阶段引入 6 个固定集合外节点后交付 45 人，放宽上界为 46。实际耗时约 1.47 秒和 152.50 秒。建议把这一轮及 TA2 的 U=0.6、种子 20261580 作为复盘样本。</p>
<p>两阶段共试探 Open 575,570 次、Swap 4,371,208 次、Close 115,176 次，分别接受 20,733、9,866、18 次。Swap 占试探次数约 86.4%，可优先尝试缩小替换范围。调用次数无法直接换算为耗时。</p>
<p>最终重算有 199 轮低于搜索分数，合计少 1,028 人次。其中 53 轮甚至低于固定两阶段。建议保存每次接受时的完整可行调度，并在最终重算后与固定初解和历史最佳实际解一起比较。本次按最终交付计分。</p></section>
<section><h2>05　按需补搜是否划算？</h2>
<p>先跑 V2，再依据可见的停止原因、拓扑和上界余量决定是否追加动态两阶段。仅在人数严格更多时采用追加方案。两个大拓扑指 Germany50 和 TA2，余量为全候选放宽上界减去 V2 实际人数。</p>"""+tbl(sim)+"""
<p>仅在两个大拓扑当前步未增员时补跑，人数均值接近全量动态两阶段，但平均计算仍需 8.21 秒。若在全部未达界快照补跑，可复现每轮人数取优的结果，并跳过 87.49% 的追加调用。困难快照耗时很高，平均耗时仍约 10.88 秒。</p>
<aside>回放利用已有结果与两套计时相加估算，未实际部署。规则在本批样本上提出并评估，需用独立种子验证。以时延为约束时，优先测试 V2 当前步无增益后放松冻结、扩大候选，再独立测试把两次迭代和两节点上限一起调到 4，保留原 V2 作为对照。</aside></section>
<section><h2>复核口径</h2>
<p>直接核对补跑 MAT 与固定两阶段归档的链路编号、容量、时间轴、种子及固定分组名单。与 MCMF V2 核对预设节点、时间轴和种子，并核对两套动态归档的最终人数、组数、时间及原有逐轮统计。未独立重建 V2 的逐弧容量。以每个拓扑每档 1,000 轮等权，按种子整组重采样 3,000 次，报告逐项百分位区间，未做多重比较校正。传输时间为 100 加最晚时间片的 16 倍，零交付也记 100。聚合时间为最大组人数与有效组数之和的两倍。</p>
<a href="四方案配对区间.csv">四方案分档数据</a>　<a href="追加搜索回放.csv">回放数据</a>　<a href="核对明细.csv">逐轮明细</a>　<a href="../动态两阶段补跑对比报告.html">原对比报告</a></section></html>"""
(dest/'四方案配对复核.html').write_text(html,encoding='utf-8')
