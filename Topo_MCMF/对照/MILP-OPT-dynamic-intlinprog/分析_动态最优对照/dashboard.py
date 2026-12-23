"""生成完全离线的中文交互图。只嵌入汇总行，不依赖图表服务。"""
from pathlib import Path
import pandas as pd
out=Path(__file__).resolve().parent

def build():
    """把分组统计嵌入单页，按拓扑及负载联动切换，横条实色和斜纹表示上下界。"""
    data=pd.read_csv(out/'summary.csv')
    page="""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>动态选边与最优解的距离</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f6f7;color:#172f3f;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main{margin:auto;max-width:1150px;padding:32px 22px 60px}h1{font-size:clamp(25px,4vw,36px);margin:7px 0}h2{font-size:19px;margin:0 0 10px}
header{border-top:5px solid #196d71;padding-top:18px}small,p{color:#466174;margin:6px 0 14px}small{font-size:13px}
nav,.cards,.legend{display:flex;gap:12px;align-items:center;flex-wrap:wrap}nav{margin:20px 0}
select{border:1px solid #afc4ce;border-radius:6px;background:white;padding:8px;font:inherit;color:inherit}
.cards>div,section{border:1px solid #dce5e7;border-radius:12px;background:white;padding:20px}
.cards>div{flex:1;min-width:210px}.cards b{display:block;color:#086965;font-size:24px;font-variant-numeric:tabular-nums}
section{margin-top:16px}.legend{font-size:13px;margin:12px 0 16px}.swatch{display:inline-block;width:15px;height:10px}
a{color:#096c71} .scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
th,td{text-align:right;border-bottom:1px solid #e6edef;padding:9px}th{background:#f4f8f8;font-weight:600}
td:first-child,th:first-child{text-align:left}tbody tr:hover,.active{background:#e8f5f2}button{border:none;background:transparent;color:#075b67;font:inherit;cursor:pointer;text-decoration:underline}
.barline{display:grid;grid-template-columns:52px 1fr 126px;align-items:center;gap:8px;font-size:13px}
.rail{display:flex;height:11px;background:#f0f3f4}.solid{background:var(--c)}
.hatch{background:repeating-linear-gradient(120deg,#fff,#fff 2px,var(--c) 2px,var(--c) 4px)}
.pair{padding:6px 0;border-bottom:1px solid #edf0f0}.pair:last-child{border:0}.pair:hover{background:#f8fafa}
.g1{--c:#147b78}.g2{--c:#bd621f}.num{text-align:right;font-variant-numeric:tabular-nums}
@media(max-width:570px){main{padding:16px 10px}section{padding:14px}.barline{grid-template-columns:42px 1fr 108px;font-size:12px}.cards{gap:7px}.cards>div{padding:12px}}
</style>
<main><header><small>动态边缘选择　/　5 种拓扑　×　8 档利用率　×　1,000 轮</small>
<h1>同样新增两个节点，V2 还能多交付多少人？</h1>
<p>OPT-2 最多新增两个实际参与聚合的边缘节点。OPT-All 解除数量限制，仍使用同一候选池。优先最大化人数，其次最小化最后到云时间片。</p></header>
<nav><label>拓扑 <select id="top"></select></label><label>利用率 <select id="load"></select></label><b id="n"></b></nav>
<div class="cards" id="cards"></div>
<section><h2>人数提升来自哪里</h2>
<p>每行比较同一负载下的两种变化。两条横条共用人数刻度，实色是已证明的最低增益，斜纹表示尚未确定的部分。点击负载可切换其余数据。</p>
<div class="legend"><span><i class="swatch solid g1"></i> V2 → OPT-2，同预算优化</span><span><i class="swatch solid g2"></i> OPT-2 → OPT-All，解除新增限制</span><span id="scale"></span></div>
<div id="bars"></div></section>
<section><h2>交付质量与服务器计算用时</h2><div class="scroll"><table>
<thead><tr><th>方案</th><th>平均参与人数</th><th>平均模拟传输时间</th><th>全员率</th><th>单轮均值（秒）</th></tr></thead>
<tbody id="methods"></tbody></table></div>
<p>模拟传输时间为 100 + 16 × 最后到云时间片，零交付也计 100。跨人数直接比较传输均值会混入交付规模变化。MILP 耗时含未认证尝试，另行复核耗时不在表内。</p>
<div id="delay"></div></section>
<section><h2>证明进度与长尾用时</h2><div class="scroll"><table>
<thead><tr><th>预算</th><th>服务器通过</th><th>人数已定</th><th>人数与时间均已定</th><th>中位秒数</th><th>P95 秒数</th><th>未通过耗时占比</th></tr></thead>
<tbody id="status"></tbody></table></div>
<p>区间覆盖本组全部快照。上下界相等时显示单值，显示精度有限。它们是优化问题的界，不代表统计置信区间。未认证轮次保留在分母中。</p></section>
<section><h2>三轮可以复查的例子</h2>
<p>以下示例固定展示，不随筛选切换。每轮两种预算都已确定人数和最早完成片。</p>
<div class="scroll"><table><thead><tr><th>快照</th><th>固定最优</th><th>V2</th><th>动态两阶段</th><th>OPT-2</th><th>OPT-All</th></tr></thead>
<tbody><tr><td>TA2 · 0.8 · 第 285 轮</td><td>56</td><td>37</td><td>40</td><td>57</td><td>57</td></tr>
<tr><td>Germany50 · 0.8 · 第 32 轮</td><td>37</td><td>37</td><td>45</td><td>49</td><td>49</td></tr>
<tr><td>Germany50 · 0.7 · 第 139 轮</td><td>13</td><td>15</td><td>17</td><td>17</td><td>23</td></tr></tbody></table></div>
<p>第一轮，固定边缘最优就能追回 19 人。第二轮，同样的新增预算足以全员交付。第三轮，解除预算才能再增加 6 人。</p></section>
<p><a href="summary.csv">54 组统计</a>　<a href="paired.csv">逐轮配对</a>　<a href="pending.csv">待核快照</a>　<a href="分析报告.md">分析与方法</a></p></main>
<script>
const rows=__DATA__;
// 按编号读取页面元素。
function el(id){return document.getElementById(id)}
// 数值和闭区间共用显示精度。
function fmt(x,d=3){return x==null?'—':x.toFixed(d)}
// 保留上下界的区别。
function rng(l,h,d=3){return l===h?fmt(l,d):fmt(l,d)+' – '+fmt(h,d)}
// 百分比统一用百分数显示。
function pct(x){return fmt(100*x,2)+'%'}
el('top').innerHTML=['ALL','Metro','OPEN','USNET','Germany50','TA2'].map(n=>'<option value="'+n+'">'+(n==='ALL'?'全部拓扑':n)+'</option>').join('');
el('load').innerHTML=Array.from({length:9},(_,i)=>'<option value="'+i/10+'">'+(i?'U = '+i/10:'合并八档')+'</option>').join('');
// 生成一行表格。
function tr(cells){return '<tr>'+cells.map(s=>'<td>'+s+'</td>').join('')+'</tr>'}
// 负载条形图与选择器共用筛选状态。
function choose(u){el('load').value=u;render()}
// 生成并排的实色和斜纹条形。
function bar(l,h,k,max,label,u){return '<div class="barline '+k+'" title="'+label+'"><span>'+(u?'<button onclick="choose('+u+')">'+u.toFixed(1)+'</button>':'')+'</span><span class="rail"><i class="solid" style="width:'+100*l/max+'%"></i><i class="hatch" style="width:'+100*(h-l)/max+'%"></i></span><span class="num">'+rng(l,h)+'</span></div>'}
// 同步刷新指标、图形和表格。
function render(){
 const a=rows.filter(r=>r.Topology===el('top').value),u=Number(el('load').value),r=a.find(r=>r.U===u);
 el('n').textContent=r.N.toLocaleString()+' 个配对快照';
 el('cards').innerHTML=[['同预算可增人数',rng(r.V2LossL,r.V2LossH)],['放宽预算可再增人数',rng(r.BudgetL,r.BudgetH)],['两套联合目标均已确定',pct(r.BothExact/r.N)]].map(p=>'<div>'+p[0]+'<b>'+p[1]+'</b></div>').join('');
 const max=Math.max(.01,...a.map(t=>Math.max(t.V2LossH,t.BudgetH)));
 el('scale').textContent='横轴 0 至 '+fmt(max)+' 人';
 el('bars').innerHTML=a.filter(t=>t.U).map(t=>'<div class="pair '+(u===t.U?'active':'')+'">'+bar(t.V2LossL,t.V2LossH,'g1',max,'同预算优化',t.U)+bar(t.BudgetL,t.BudgetH,'g2',max,'解除新增限制',0)+'</div>').join('');
 let m='';
 for(const [k,title] of [['TwoStage','固定两阶段'],['A5','固定 A5'],['Fixed','固定最优'],['V2','动态 V2'],['DynamicTwo','动态两阶段']]){
 m+=tr([title,fmt(r[k+'P'],4),fmt(r[k+'T'],2),pct(r[k+'Full']),fmt(r[k+'Sec'])])}
 let s='',delay='';
 for(const k of ['2','All']){
 const label='OPT-'+k;
 m+=tr([label,rng(r['PL'+k],r['PH'+k],4),rng(r['TL'+k],r['TH'+k],2),rng(100*r['FullL'+k],100*r['FullH'+k],2)+'%',fmt(r['MeanSec'+k])]);
 s+=tr([label,r['Certified'+k],r['CountExact'+k],r['Exact'+k],fmt(r['P50Sec'+k]),fmt(r['P95Sec'+k]),pct(r['FailedShare'+k])]);
 delay+='<div>与 '+label+' 人数相同且最早完成片已确定的 '+r['EqualN'+k]+' 轮中，'+(k==='2'?'V2':'动态两阶段')+' 平均多用 <b>'+fmt(r['EqualDelay'+k],2)+'</b> 个模拟时间单位。</div>'}
 el('methods').innerHTML=m;el('status').innerHTML=s;el('delay').innerHTML=delay;
}
el('top').onchange=render;el('load').onchange=render;render();
</script></html>"""
    (out/'动态选边对照.html').write_text(page.replace('__DATA__',data.to_json(orient='records')),encoding='utf-8')

if __name__=='__main__':build()
