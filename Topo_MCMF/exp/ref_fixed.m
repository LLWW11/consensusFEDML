function r = ref_fixed(B, ClientSet, EdgeSet, Cloud, n, L)
% Same two-phase algorithm as Topo_opt/HFL_SnF_v5.m, with ONE line corrected:
%   original: A_PostEdge = AuxTopo - adjacency(GF2)   -> holds the USED amount
%   corrected: A_PostEdge = adjacency(GF2)            -> holds what REMAINS
% Everything else (priority lists, greedy escalation, retention) is unchanged.
w_src=1; w_dst=inf;
Aux = tsmlg2adj(B, n, L, inf);
G = digraph(Aux);
Gv = add_vnode_vedge_v2(G, ClientSet, EdgeSet, n, L, w_src, w_dst);
vs = n*L+1; vd = vs+1;
[mf1, GF1] = maxflow(Gv, vs, vd);
r = struct('MF1',mf1,'Groups',0,'Served',0,'ClientNum',zeros(1,numel(EdgeSet)));
if mf1 == 0, return; end
c2emap = C2E_Mapping_v4(ClientSet, EdgeSet, GF1, vd, n, L);

GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
A_usedBW = full(adjacency(GF2,'weighted'));
A_post = Aux - A_usedBW;          % <-- the original (inverted) graph
G_post_bad = digraph(A_post);

% corrected residual graph
Ares = zeros(size(Aux)); Ares(1:size(A_usedBW,1),1:size(A_usedBW,2)) = A_usedBW;
G_post_good = digraph(Ares);

[x,~] = find(GF1.Edges.EndNodes == vd);
El = GF1.Edges.EndNodes(x,1)'; Wl = GF1.Edges.Weight(x)';
act = (mod(El,n)==0).*n + mod(El,n);
agg = unique(act);
prio = cell(1,numel(agg)); pnum = zeros(1,numel(agg));
for i=1:numel(agg)
  idx = find(act==agg(i)); prio{1,i} = sort(El(idx),'descend'); pnum(i)=numel(prio{1,i});
end

[~, okBad] = runPhase2(G_post_bad, agg, prio, pnum, Cloud, n, L, vs, vd);
[mfG, okG]  = runPhase2(G_post_good, agg, prio, pnum, Cloud, n, L, vs, vd);

r.BadRelays = numel(okBad); r.GoodRelays = numel(okG);
% retention under each
r.ServedBad  = retained(okBad, act, El, Wl, EdgeSet, c2emap, n, L);
r.ServedGood = retained(okG,  act, El, Wl, EdgeSet, c2emap, n, L);
r.Served = r.ServedGood; r.Groups = numel(okG);
end

function [mf, ok] = runPhase2(Gpost, agg, prio, pnum, Cloud, n, L, vs, vd)
ci = ones(1,numel(agg)); cur = zeros(1,numel(agg)); ok = []; mf = 0;
for i=1:max(pnum)
  for j=1:numel(agg), cur(j)=prio{1,j}(ci(j)); end
  Gc = add_vnode_vedge_cloud(Gpost, cur, Cloud, n, L, 1, inf);
  [m2, GFc] = maxflow(Gc, vs, vd);
  mf = m2;
  if m2>0
    [xs,~]=find(GFc.Edges.EndNodes==vs);
    s = GFc.Edges.EndNodes(xs,2)';
    ok = (mod(s,n)==0).*n + mod(s,n);
    if numel(ok)==numel(agg), return; end
  else
    ok = [];
  end
  f = find(ismember(agg,ok)==0); ci(f)=ci(f)+1;
  for k=1:numel(ci), if ci(k)>pnum(k), ci(k)=pnum(k); end, end
end
end

function s = retained(ok, act, El, Wl, EdgeSet, c2emap, n, L)
% Keep a client only if it arrived no later than its relay's upload layer.
upLayer = zeros(1,numel(EdgeSet));
for i=1:numel(ok)
  j = find(EdgeSet == ok(i));
  upLayer(j) = max(floor((El(act==ok(i))-1)/n)+1);
end
s = 0;
for sj=1:numel(EdgeSet)
  if upLayer(sj)==0, continue; end
  for l=1:upLayer(sj), s = s + numel(c2emap{l,sj}); end
end
end
