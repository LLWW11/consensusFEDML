function p = probe4(c)
% Fast version: for every relay used by phase 1, does ANY layer still allow an
% upload on the residual graph? A relay with no feasible layer lost its clients
% to BANDWIDTH DESTRUCTION by phase 1, not to the greedy layer heuristic.
n=c.n; L=c.L; Cloud=c.Cloud; ES=c.EdgeSet; CS=c.ClientSet;
Aux = tsmlg2adj(c.B, n, L, inf);
vs = n*L+1; vd = vs+1;
Gv = add_vnode_vedge_v2(digraph(Aux), CS, ES, n, L, 1, inf);
[mf1, GF1] = maxflow(Gv, vs, vd);
GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
A_post = Aux - full(adjacency(GF2,'weighted'));
A_post(A_post < 0) = 0;

[x,~] = find(GF1.Edges.EndNodes == vd);
El = GF1.Edges.EndNodes(x,1)';
Wl = GF1.Edges.Weight(x)';
act = (mod(El,n)==0).*n + mod(El,n);
agg = unique(act);

emptyFeas = []; partFeas = [];
for i = 1:numel(agg)
    ls = feasibleLayers(A_post, agg(i), Cloud, n, L);
    if isempty(ls), emptyFeas(end+1) = agg(i);
    elseif numel(ls) < L, partFeas(end+1) = agg(i); end
end
idxEmpty = ismember(act, emptyFeas);
[g, cn] = HFL_SnF_v5(c.B, CS, ES, Cloud, n, L);
p = struct('MF1', mf1, 'Relays', numel(agg), 'RefGroups', g, ...
    'RefServed', sum(cn), 'EmptyFeas', emptyFeas, ...
    'ClientsOnEmpty', sum(Wl(idxEmpty)));
end

function ls = feasibleLayers(A, relay, cloud, n, L)
ls = [];
for l = 1:L
    if canReach(A, relay, l, cloud, n, L), ls(end+1) = l; end
end
end

function ok = canReach(A2, relay, layer, cloud, n, L)
% BFS on the EXPANDED graph (size n*L), forward in time only.
% A2(u,w) > 0 means arc u->w carries bandwidth. Storage arcs are same-node
% next-layer and are treated as always available, exactly as in AuxTopo.
N = n*L;
seen = false(N,1);
startNode = (layer-1)*n + relay;
seen(startNode) = true;
qv = startNode; head = 1; ok = false;
while head <= numel(qv)
    u = qv(head); head = head + 1;
    if mod(u-1,n)+1 == cloud, ok = true; return; end
    lu = floor((u-1)/n) + 1;
    % storage arc to next layer
    if lu < L
        nx = u + n;
        if ~seen(nx), seen(nx) = true; qv(end+1) = nx; end
    end
    % same-layer bandwidth arcs
    base = (lu-1)*n;
    for w = find(A2(u, base+1:base+n) > 0)
        nx = base + w;
        if ~seen(nx), seen(nx) = true; qv(end+1) = nx; end
    end
end
end
