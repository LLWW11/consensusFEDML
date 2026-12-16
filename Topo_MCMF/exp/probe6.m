function p = probe6(c)
n=c.n; L=c.L; Cloud=c.Cloud; ES=c.EdgeSet; CS=c.ClientSet; N=n*L;
Aux = tsmlg2adj(c.B, n, L, inf);
vs = N+1; vd = vs+1;
Gv = add_vnode_vedge_v2(digraph(Aux), CS, ES, n, L, 1, inf);
[mf1, GF1] = maxflow(Gv, vs, vd);
GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
Ares = full(adjacency(GF2,'weighted'));
Aused = Aux - Ares;
cap = Aux(1:N,1:N);
res = Ares(1:N,1:N);
use = Aused(1:N,1:N);
p = struct();
p.MF1 = mf1;
p.CapTotal = sum(cap(cap>0 & cap<inf));
p.ResidSum = sum(res(res>0));
p.UsedSum  = sum(use(use>0));
rr = 0; ur = 0;
for j = 1:numel(ES)
    if any(feasibleLayers(res, ES(j), Cloud, n, L)), rr = rr + 1; end
    if any(feasibleLayers(use, ES(j), Cloud, n, L)), ur = ur + 1; end
end
p.ResidRelays = rr;
p.UsedRelays = ur;
[g, cn] = HFL_SnF_v5(c.B, CS, ES, Cloud, n, L);
p.RefServed = sum(cn);
p.RefGroups = g;
end

function ls = feasibleLayers(A2, relay, cloud, n, L)
ls = [];
for l = 1:L
    if canReach(A2, relay, l, cloud, n, L), ls(end+1) = l; end
end
end

function ok = canReach(A2, relay, layer, cloud, n, L)
N = n*L; seen = false(N,1); s = (layer-1)*n + relay; seen(s) = true;
q = s; h = 1; ok = false;
while h <= numel(q)
    u = q(h); h = h + 1;
    if mod(u-1,n)+1 == cloud, ok = true; return; end
    lu = floor((u-1)/n) + 1;
    if lu < L
        nx = u + n;
        if ~seen(nx), seen(nx) = true; q(end+1) = nx; end
    end
    base = (lu-1)*n;
    for w = find(A2(u, base+1:base+n) > 0)
        nx = base + w;
        if ~seen(nx), seen(nx) = true; q(end+1) = nx; end
    end
end
end