# -*- coding: utf-8 -*-
"""根据 HFLSnF_KG_v6 的数据划分结果绘制分布图 / 热力图。"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans SC"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 130

BASE = r"D:\1\1myworkcode\HFLSnF_KG_v6"
OUT = os.path.join(BASE, "figures")
os.makedirs(OUT, exist_ok=True)

PATHS = {
    "FB15k-237": os.path.join(BASE, r"results\dim256_neg256\batch_20261201_153811_358136\metro-fb15k237-hflsnf\client_partition_summary.json"),
    "WN18RR":    os.path.join(BASE, r"results\metro_wn18rr\batch_20261204_115116_544297\metro-wn18rr-hflsnf\client_partition_summary.json"),
    "YAGO3-10":  os.path.join(BASE, r"results\metro_yago3_10\batch20261202_171822_710044\metro-yago3-10-hflsnf\client_partition_summary.json"),
}
DOC = {
    "FB15k-237": dict(max_dev=4.9975, purity=91.98, conn=98.54, entropy=0.175, repl=5.59, cv=4.30, domains=30,
        dom=[("award",72789),("film",56967),("people",35434),("music",22606),("location",14080),
             ("education",12602),("sports",9119),("base",8475),("olympics",5935),("soccer",5063),("其他20个域",29045)]),
    "WN18RR": dict(max_dev=4.9807, purity=96.53, conn=14.55, entropy=0.0668, repl=1.98, cv=2.67, domains=11,
        dom=[("_hypernym",34796),("_derivationally_related_form",29715),("_member_meronym",7402),("_has_part",4816),
             ("_synset_domain_topic_of",3116),("_instance_hypernym",2921),("_also_see",1299),("_verb_group",1138),
             ("_member_of_domain_region",923),("_member_of_domain_usage",629),("_similar_to",80)]),
    "YAGO3-10": dict(max_dev=4.9986, purity=91.16, conn=94.70, entropy=0.126, repl=3.43, cv=4.22, domains=37,
        dom=[("isAffiliatedTo",373783),("playsFor",321024),("isLocatedIn",88672),("hasGender",66163),
             ("wasBornIn",44978),("actedIn",32155),("isConnectedTo",32055),("hasWonPrize",24068),
             ("influences",10710),("diedIn",9248),("其他27个关系",76184)]),
}

data = {}
for name, p in PATHS.items():
    with open(p, encoding="utf-8") as f:
        d = json.load(f)
    data[name] = d
    print(name, "clients", d["client_count"], "domains", d.get("semantic_domain_count"),
          "hash", d["partition_hash"][:8])

# ---------- Figure 1: 客户端负载均衡分布 ----------
fig, axes = plt.subplots(1, 3, figsize=(19, 5.6))
for ax, (name, d) in zip(axes, data.items()):
    cl = d["clients"]
    ids = [c["client_id"] for c in cl]
    cnt = np.array([c["triple_count"] for c in cl], dtype=float)
    mean = d["mean_client_triple_count"]
    tol = d["load_tolerance"]
    dom = d["client_primary_domains"]
    uniq = sorted(set(dom))
    cmap = plt.get_cmap("tab20")
    colors = [cmap(uniq.index(x) % 20) for x in dom]
    ax.bar(ids, cnt, color=colors, edgecolor="white", linewidth=0.4, width=0.85)
    ax.axhline(mean, color="black", ls="--", lw=1.3, label="均值")
    ax.fill_between([-1, 37], mean*(1-tol), mean*(1+tol), color="#3182ce", alpha=0.13, label="±5% 容差带")
    ax.set_title(f"{name} · 客户端负载均衡", fontsize=13, fontweight="bold")
    ax.set_xlabel("客户端编号"); ax.set_ylabel("训练三元组数")
    ax.set_xlim(-1, 37); ax.set_ylim(0, max(cnt)*1.18)
    ax.grid(axis="y", alpha=0.25)
    ax.text(0.99, 0.95, f"均值 {mean:,.0f}\n最小 {cnt.min():,.0f} / 最大 {cnt.max():,.0f}\nCV {DOC[name]['cv']}%\n最大偏差 {DOC[name]['max_dev']}%",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cbd5e0", alpha=0.92))
    if ax is axes[0]:
        ax.legend(loc="upper left", fontsize=8)
plt.tight_layout()
fig.savefig(os.path.join(OUT, "01_负载均衡分布.png"), bbox_inches="tight")
plt.close(fig)

# ---------- Figure 2: 客户端画像热力图（多指标归一化） ----------
metrics = [
    ("三元组数", "triple_count"),
    ("域数量", "domain_count"),
    ("主域纯度", "dominant_domain_purity"),
    ("域熵", "normalized_domain_entropy"),
    ("关系JS散度", "relation_js_divergence"),
    ("实体复用率", "local_entity_reuse_ratio"),
    ("最大连通分量", "largest_component_entity_fraction"),
]
fig, axes = plt.subplots(1, 3, figsize=(20, 6.5))
for ax, (name, d) in zip(axes, data.items()):
    sc = d["semantic_clients"]
    cl = d["clients"]
    NC = d["client_count"]
    M = np.zeros((len(metrics), NC))
    for i, (lab, key) in enumerate(metrics):
        vals = np.array([s[key] for s in sc], dtype=float) if key != "triple_count" else np.array([c[key] for c in cl], dtype=float)
        lo, hi = vals.min(), vals.max()
        M[i] = (vals - lo) / (hi - lo + 1e-12)
    im = ax.imshow(M, aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_yticks(range(len(metrics))); ax.set_yticklabels([m[0] for m in metrics], fontsize=9)
    step = max(1, NC // 9); ax.set_xticks(range(0, NC, step)); ax.set_xticklabels(range(0, NC, step), fontsize=8)
    ax.set_xlabel("客户端编号")
    ax.set_title(f"{name} · 客户端画像", fontsize=12, fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(OUT, "02_客户端画像热力图.png"), bbox_inches="tight")
plt.close(fig)

# ---------- Figure 3: 客户端 × 主域专精热力图 ----------
fig, axes = plt.subplots(3, 1, figsize=(15, 14))
for ax, (name, d) in zip(axes, data.items()):
    dom = d["client_primary_domains"]
    sc = d["semantic_clients"]
    uniq = sorted(set(dom))
    M = np.full((len(uniq), d["client_count"]), np.nan)
    for j, (dm, s) in enumerate(zip(dom, sc)):
        M[uniq.index(dm), j] = s["dominant_domain_purity"]
    im = ax.imshow(M, aspect="auto", cmap="YlOrRd", vmin=0.4, vmax=1.0)
    ax.set_yticks(range(len(uniq))); ax.set_yticklabels(uniq, fontsize=9)
    ax.set_xticks(range(d["client_count"])); ax.set_xticklabels(range(d["client_count"]), fontsize=7, rotation=90)
    ax.set_xlabel("客户端编号"); ax.set_ylabel("主域")
    ax.set_title(f"{name} · 客户端主域专精热力图（单元格=主域纯度，空白=非该域客户端）", fontsize=12, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.015, pad=0.01)
    cb.set_label("主域纯度")
plt.tight_layout()
fig.savefig(os.path.join(OUT, "03_主域专精热力图.png"), bbox_inches="tight")
plt.close(fig)

# ---------- Figure 4: 三个数据集划分质量对比 ----------
fig, axes = plt.subplots(1, 2, figsize=(15.5, 6))
names = list(data.keys())
x = np.arange(len(names)); w = 0.25
ax = axes[0]
for k, (lab, key, c) in enumerate([("最大负载偏差%","max_dev","#e53e3e"),
                                    ("主域纯度%","purity","#3182ce"),
                                    ("最大连通分量%","conn","#38a169")]):
    vals = [DOC[n][key] for n in names]
    bars = ax.bar(x + (k-1)*w, vals, w, label=lab, color=c)
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v+1, f"{v:.2f}", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 112)
ax.set_ylabel("百分比 (%)"); ax.set_title("划分质量核心指标对比", fontsize=12, fontweight="bold")
ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.25)

ax = axes[1]
tab = np.array([[DOC[n]["max_dev"], DOC[n]["purity"], DOC[n]["conn"] / 10,
                 DOC[n]["entropy"] * 100, DOC[n]["repl"], DOC[n]["cv"]] for n in names])
row_labels = ["最大偏差%","主域纯度%","连通分量/10","域熵×100","实体复制因子","负载CV%"]
im = ax.imshow(tab, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100)
ax.set_xticks(range(len(row_labels))); ax.set_xticklabels(row_labels, fontsize=9, rotation=20, ha="right")
ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
for i in range(len(names)):
    for j in range(len(row_labels)):
        ax.text(j, i, f"{tab[i,j]:.2f}", ha="center", va="center", fontsize=9,
                color="black" if 15 < tab[i,j] < 85 else "white")
ax.set_title("指标明细热力表（数值为原始值，颜色仅作相对参考）", fontsize=12, fontweight="bold")
plt.tight_layout()
fig.savefig(os.path.join(OUT, "04_跨数据集质量对比.png"), bbox_inches="tight")
plt.close(fig)

# ---------- Figure 5: 语义域 / 关系规模分布 ----------
fig, axes = plt.subplots(1, 3, figsize=(19, 5.5))
for ax, name in zip(axes, names):
    dom = DOC[name]["dom"]
    labs = [d[0] for d in dom]; vals = np.array([d[1] for d in dom], dtype=float)
    total = vals.sum()
    bars = ax.bar(range(len(labs)), vals, color=plt.get_cmap("tab20")(np.linspace(0,1,len(labs))), edgecolor="white")
    ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("训练三元组数"); ax.set_title(f"{name} · 语义域规模分布", fontsize=12, fontweight="bold")
    ax2 = ax.twinx()
    cum = np.cumsum(vals) / total * 100
    ax2.plot(range(len(labs)), cum, color="black", marker="o", ms=3, lw=1.5)
    ax2.set_ylim(0, 105); ax2.set_ylabel("累计占比 %")
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, v, f"{v/total*100:.1f}%", ha="center", fontsize=7)
    ax.grid(axis="y", alpha=0.2)
plt.tight_layout()
fig.savefig(os.path.join(OUT, "05_语义域规模分布.png"), bbox_inches="tight")
plt.close(fig)

print("DONE")
for f in sorted(os.listdir(OUT)):
    print(f, os.path.getsize(os.path.join(OUT, f)))
