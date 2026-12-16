function p = probe5(c)
% Hold phase 1 FIXED. Only change how phase 2 picks each relay's upload layer,
% and count clients under the SAME retention rule. Any gain here is pure
% suboptimality of the two-phase algorithm, not a different network model.
n=c.n; L=c.L; Cloud=c.Cloud; ES=c.EdgeSet; CS=c.ClientSet;
Aux = tsmlg2adj(c.B, n, L, inf);
vs = n*L+1; vd = vs+1;
Gv = add_vnode_vedge_v2(digraph(Aux), CS, ES, n, L, 1, inf);
[mf1, GF1] = maxflow(Gv, vs, vd);
GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
A_post = Aux - full(adjacency(GF2,'weighted')); A_post(A_post<0)=0;

% phase-1 placement, reproduced through the same helper the reference uses
c2emap = C2E_Mapping_v4(CS, ES, GF1, vd, n, L);
% arrival layer per (client, relay)
arrive = zeros(numel(CS), numel(ES));
for l=1:L
  for j=1:numel(ES)
    for k=1:numel(c2emap{l,j})
      i = find(CS == c2emap{l,j}(k),1);
      if arrive(i,j)==0, arrive(i,j)=l; end
    end
  end
end

% A) reference answer
[gRef, cnRef] = HFL_SnF_v5(c.B, CS, ES, Cloud, n, L);

% B) best feasible layer per relay on the residual; keep clients arriving <= it
bestCount = 0; bestLayerVec = zeros(1,numel(ES));
for j=1:numel(ES)
  ls = feasibleLayers(A_post, ES(j), Cloud, n, L);
  if isempty(ls), bestLayerVec(j)=0; continue; end
  % try every feasible layer, keep the one retaining the most clients
  bk = 0; bl = 0;
  for l = ls
    k = sum(arrive(:,j) > 0 & arrive(:,j) <= l);
    if k > bk, bk = k; bl = l; end
  end
  bestLayerVec(j) = bl; bestCount = bestCount + bk;
end
p = struct('MF1', mf1, 'RefServed', sum(cnRef), 'RefGroups', gRef, ...
    'BestPhase2', bestCount, 'Gain', bestCount - sum(cnRef), ...
    'BestLayerVec', bestLayerVec);
end

function ls = feasibleLayers(A2, relay, cloud, n, L)
ls = [];
for l = 1:L
    if canReach(A2, relay, l, cloud, n, L), ls(end+1) = l; end
end
end

function ok = canReach(A2, relay, layer, cloud, n, L)
N = n*L; seen = false(N,1);
startNode = (layer-1)*n + relay; seen(startNode)=true;
qv = startNode; head = 1; ok = false;
while head <= numel(qv)
    u = qv(head); head = head + 1;
    if mod(u-1,n)+1 == cloud, ok = true; return; end
    lu = floor((u-1)/n)+1;
    if lu < L
        nx = u + n;
        if ~seen(nx), seen(nx)=true; qv(end+1)=nx; end
    end
    base = (lu-1)*n;
    for w = find(A2(u, base+1:base+n) > 0)
        nx = base + w;
        if ~seen(nx), seen(nx)=true; qv(end+1)=nx; end
    end
end
end
