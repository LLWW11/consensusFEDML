
# -*- coding: utf-8 -*-
import math
from PIL import Image, ImageDraw, ImageFont

FONT = "C:/Windows/Fonts/msyh.ttc"
def f(sz): return ImageFont.truetype(FONT, sz)
F_H1 = f(46); F_H2 = f(37); F_B = f(29); F_S = f(24); F_L = f(34)

PEN_W, PEN_H, GAP = 780, 1215, 10
X0, Y0 = 26, 132
W = X0*2 + PEN_W*3 + GAP*2
BOX_H = 402
H = Y0 + PEN_H + 36 + BOX_H

BG_PANEL  = (253, 253, 255)
LN_PANEL  = (196, 198, 206)
RED   = (203, 40, 40)
RED_L = (255, 235, 235)
BLUE  = (56, 102, 198)
BLUE_L= (231, 239, 255)
GRAY  = (188, 190, 198)
DARK  = (24, 24, 30)
MID   = (92, 94, 106)
CUT_C = (124, 60, 172)
INFO_BG = (247, 248, 251)

R = 45
# 图区局部坐标
NODE = {"A": (140,  92), "B": (140, 272), "C": (140, 452),
        "M": (382, 378), "O": (604, 242)}
HOPS   = {"A":2, "B":1, "C":2, "M":1, "O":0}
CLIENTS= ["A","B","C"]
ARCS   = [("A","M",1), ("B","O",1), ("C","M",1), ("M","O",1)]
LOFF   = {("A","M"):  30, ("B","O"): -30, ("C","M"): -30, ("M","O"): 30}

GRAPH_X, GRAPH_Y = 20, 122        # 图区相对面板偏移
GRAPH_W, GRAPH_H = PEN_W-40, 540

img = Image.new("RGB", (W, H), (255,255,255))
d = ImageDraw.Draw(img)

def tc(cx, cy, s, font, fill):
    bb = d.textbbox((0,0), s, font=font)
    d.text((cx-(bb[0]+bb[2])/2.0, cy-(bb[1]+bb[3])/2.0), s, font=font, fill=fill)

def ends(p, q, trim=7):
    (x1,y1),(x2,y2) = p,q
    dx,dy = x2-x1, y2-y1
    L = math.hypot(dx,dy); ux,uy = dx/L, dy/L
    return (x1+ux*(R+trim), y1+uy*(R+trim)), (x2-ux*(R+trim), y2-uy*(R+trim)), (ux,uy)

def draw_arc(p, q, color, width):
    s, e, (ux,uy) = ends(p, q)
    d.line([s,e], fill=(255,255,255), width=width+8)
    d.line([s,e], fill=color, width=width)
    ah, nx, ny = 19, -uy, ux
    d.polygon([(e[0], e[1]),
               (e[0]-ux*ah+nx*ah*0.62, e[1]-uy*ah+ny*ah*0.62),
               (e[0]-ux*ah-nx*ah*0.62, e[1]-uy*ah-ny*ah*0.62)], fill=color)

def cap_label(p, q, off, txt, color):
    s, e, (ux,uy) = ends(p, q)
    nx, ny = -uy, ux
    mx = (s[0]+e[0])/2.0 + nx*off
    my = (s[1]+e[1])/2.0 + ny*off
    bb = d.textbbox((0,0), txt, font=F_S)
    hw, hh = bb[2]/2.0+10, (bb[3]-bb[1])/2.0+9
    d.rounded_rectangle([mx-hw, my-hh, mx+hw, my+hh], radius=7,
                        fill=(255,255,255), outline=color, width=2)
    tc(mx, my, txt, F_S, color)

def draw_node(p, ch, sink):
    cx, cy = p
    fillc, linec = (RED_L, RED) if sink else (BLUE_L, BLUE)
    d.ellipse([cx-R, cy-R, cx+R, cy+R], fill=fillc, outline=linec, width=5)
    tc(cx, cy, ch, F_L, linec)

def hull(pts):
    pts = sorted(set(pts))
    if len(pts) <= 2: return pts
    def cr(o,a,b): return (a[0]-o[0])*(b[1]-o[1])-(a[1]-o[1])*(b[0]-o[0])
    lo = []
    for p in pts:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    up = []
    for p in reversed(pts):
        while len(up) >= 2 and cr(up[-2], up[-1], p) <= 0: up.pop()
        up.append(p)
    return lo[:-1] + up[:-1]

def dashed_poly(pts, color, width, dash=9, space=9):
    for i in range(len(pts)):
        p, q = pts[i], pts[(i+1) % len(pts)]
        L = math.hypot(q[0]-p[0], q[1]-p[1])
        if L < 1: continue
        ux, uy = (q[0]-p[0])/L, (q[1]-p[1])/L
        t = 0.0
        while t < L:
            t2 = min(t+dash, L)
            d.line([(p[0]+ux*t, p[1]+uy*t), (p[0]+ux*t2, p[1]+uy*t2)], fill=color, width=width)
            t = t2 + space

def draw_cut(P, sink):
    pts = [P[k] for k in sink]
    if len(pts) == 1:
        cx, cy = pts[0]; rr = R + 32
        for i in range(0, 96, 2):
            d.arc([cx-rr, cy-rr, cx+rr, cy+rr], i*3.75, (i+1)*3.75, fill=CUT_C, width=4)
        return
    h = hull(pts)
    gx = sum(p[0] for p in h)/len(h); gy = sum(p[1] for p in h)/len(h)
    m = R + 28
    out = []
    for p in h:
        dx, dy = p[0]-gx, p[1]-gy
        L = math.hypot(dx, dy) or 1.0
        out.append((p[0]+dx/L*m, p[1]+dy/L*m))
    dashed_poly(out, CUT_C, 4)

for i, radius in enumerate([0, 1, 2]):
    ox = X0 + i*(PEN_W+GAP); oy = Y0
    d.rounded_rectangle([ox, oy, ox+PEN_W, oy+PEN_H], radius=18,
                        outline=LN_PANEL, width=3, fill=BG_PANEL)

    sink = {k for k, hh in HOPS.items() if hh <= radius}
    order = "ABCMO"
    names = "、".join(sorted(sink, key=order.index))
    d.text((ox+30, oy+22), "阶段 %d：radius = %d" % (i+1, radius), font=F_H2, fill=DARK)
    d.text((ox+30, oy+72), "汇侧集合 T = {%s}" % names, font=F_B, fill=MID)

    # 图区背景
    d.rounded_rectangle([ox+GRAPH_X, oy+GRAPH_Y, ox+GRAPH_X+GRAPH_W, oy+GRAPH_Y+GRAPH_H],
                        radius=14, fill=(255,255,255), outline=(233,235,241), width=2)
    GX, GY = ox+GRAPH_X, oy+GRAPH_Y
    P = {k: (v[0]+GX, v[1]+GY) for k, v in NODE.items()}

    draw_cut(P, sink)
    for (u,v,c) in ARCS:
        cross = (u not in sink) and (v in sink)
        draw_arc(P[u], P[v], RED if cross else GRAY, 7 if cross else 4)
    for (u,v,c) in ARCS:
        cross = (u not in sink) and (v in sink)
        cap_label(P[u], P[v], LOFF[(u,v)], str(c), RED if cross else (152,154,164))
    for k in NODE:
        draw_node(P[k], k, k in sink)

    # 图注
    d.text((ox+30, oy+GRAPH_Y+GRAPH_H+12),
           "A / B / C：客户端    M：中继节点    O：出口（云）", font=F_S, fill=MID)

    # 图例
    ly = oy + GRAPH_Y + GRAPH_H + 52
    d.ellipse([ox+32, ly-2, ox+56, ly+22], fill=RED_L, outline=RED, width=3)
    d.text((ox+64, ly-4), "汇侧 T", font=F_S, fill=MID)
    d.ellipse([ox+186, ly-2, ox+210, ly+22], fill=BLUE_L, outline=BLUE, width=3)
    d.text((ox+218, ly-4), "源侧 S", font=F_S, fill=MID)
    dashed_poly([(ox+340, ly+10), (ox+382, ly+10), (ox+382, ly+10.1), (ox+340, ly+10.1)],
                CUT_C, 4, dash=7, space=6)
    d.text((ox+394, ly-4), "割 S→T", font=F_S, fill=MID)
    d.line([ox+32, ly+44, ox+PEN_W-32, ly+44], fill=(224,226,232), width=2)

    # 数值区
    ny = ly + 62
    cross_arcs = [(u,v,c) for (u,v,c) in ARCS if (u not in sink) and (v in sink)]
    ncl  = sum(1 for c in CLIENTS if c in sink)
    capsum = sum(c for (_,_,c) in cross_arcs)
    cut  = ncl + capsum

    box_y = ny
    d.rounded_rectangle([ox+28, box_y, ox+PEN_W-28, box_y+300], radius=12,
                        fill=INFO_BG, outline=(226,228,236), width=2)
    ty = box_y + 20
    d.text((ox+46, ty), "① 汇侧客户端数  n_T = %d" % ncl, font=F_B, fill=DARK); ty += 46
    d.text((ox+46, ty), "② 跨割弧 %d 条，容量合计 %d" % (len(cross_arcs), capsum),
           font=F_B, fill=DARK); ty += 36
    det = "　".join("%s→%s(%d)" % (u,v,c) for (u,v,c) in cross_arcs) if cross_arcs else "无"
    d.text((ox+46, ty), "　　" + det, font=F_S, fill=MID); ty += 50
    d.text((ox+46, ty), "③ 割容量 = %d + %d = %d" % (ncl, capsum, cut), font=F_H2, fill=RED)

    # 条形
    bar_y = box_y + 316; bar_x = ox+30; bar_w = PEN_W-60; bmax = 4.0

    # 最紧标记
    if radius == 0:
        d.rounded_rectangle([ox+20, box_y-12, ox+PEN_W-20, bar_y+72], radius=14,
                            outline=RED, width=4)
        tag = "最紧的一刀：bound = 2"
        bb = d.textbbox((0,0), tag, font=F_B)
        tx = ox + 52
        ty = box_y - 34
        d.rounded_rectangle([tx-16, ty, tx+bb[2]+16, ty+46], radius=10, fill=RED)
        d.text((tx, ty+8), tag, font=F_B, fill=(255,255,255))
    d.text((bar_x, bar_y - 34), "本刀割容量 = %d（横轴 0–%d）" % (cut, int(bmax)),
           font=F_S, fill=MID)
    d.rounded_rectangle([bar_x, bar_y, bar_x+bar_w, bar_y+30], radius=8,
                        outline=(206,208,216), width=2)
    fw = int(bar_w*min(cut, bmax)/bmax)
    if fw > 2:
        d.rounded_rectangle([bar_x, bar_y, bar_x+fw, bar_y+30], radius=8, fill=RED)
    for t in range(int(bmax)+1):
        tx = bar_x + bar_w*t/bmax
        d.line([(tx, bar_y+30), (tx, bar_y+38)], fill=(196,198,206), width=2)
        lbl = str(t)
        bb = d.textbbox((0,0), lbl, font=F_S)
        d.text((tx-bb[2]/2.0, bar_y+40), lbl, font=F_S, fill=MID)

# ===== 结论 =====
by = Y0 + PEN_H + 36
d.rounded_rectangle([X0, by, W-X0, by+BOX_H], radius=18, outline=BLUE, width=3, fill=(243,247,255))
d.text((X0+34, by+22), "bound = min{ 3, 2, 3 } = 2        真实最大流 = 2        上界成立，本例中恰好取到",
       font=F_H1, fill=(14,38,108))
rows = [
    ("为什么取 min", "任何一刀都是合法上界，取数值最小（最紧）的那一刀才是最终答案。"),
    ("哪一刀最紧", "阶段 1 的 radius = 0：只有 B→O 与 M→O 两条弧能进入汇侧，不管容量多大，最多送出 2 股。"),
    ("另两刀为何偏松", "radius 增大后 M→O 被划进汇侧内部，真正的瓶颈“藏”起来了：阶段 2 只看 A→M、C→M（算出 3），阶段 3 退化为客户端总数 3。"),
    ("这条上界的局限", "割族只由“跳数 ≤ radius”定义，粒度太粗，无法切开同一半径内的瓶颈弧 —— 所以偶尔偏松（实测 1.2% 的图偏松，最大间隙 2）。"),
]
yy = by + 96
for k, v in rows:
    d.text((X0+34, yy), "· " + k + "：", font=F_B, fill=(28,60,140))
    d.text((X0+34+270, yy), v, font=F_B, fill=(38,42,54))
    yy += 50
d.text((X0+34, by+BOX_H-56),
       "代码里 for radius = 0:max(finite) 就是把每一刀都枚举一遍，用 bound = min(bound, ...) 逐步收紧，循环结束返回这个最小值。",
       font=F_S, fill=(88,92,106))

img.save("D:/1/1myworkcode/Topo_MCMF/cut_bound_demo.png")
print("saved", W, "x", H)