function p = probe2(c)
% Quantify the damage phase 1 does to phase 2's upload capacity.
% All graphs are built with Topo_opt's own helpers on the SAME B matrix.
n = c.n; L = c.L; Cloud = c.Cloud; EdgeSet = c.EdgeSet; CS = c.ClientSet;
Aux = tsmlg2adj(c.B, n, L, inf);
vs = n*L+1; vd = vs+1;

% (A) phase 1, verbatim
G = digraph(Aux);
Gv = add_vnode_vedge_v2(G, CS, EdgeSet, n, L, 1, inf);
[mf1, GF1] = maxflow(Gv, vs, vd);

% (B) residual, verbatim
GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
A_used = full(adjacency(GF2,'weighted'));
A_post = Aux - A_used;

% (C) how many relays can upload on the ORIGINAL graph, one maxflow
cur0 = []; 
for j = 1:numel(EdgeSet)
    l = bestLayer(c.B, EdgeSet(j), Cloud, n, L);
    if l > 0, cur0(end+1) = l; end
end
mf0 = 0; mf1r = 0;
if ~isempty(cur0)
    Gc0 = add_vnode_vedge_cloud(digraph(Aux), cur0, Cloud, n, L, 1, inf);
    mf0 = maxflow(Gc0, vs, vd);
    % (D) same relays, on the RESIDUAL (what the reference actually has)
    Gc1 = add_vnode_vedge_cloud(digraph(A_post), cur0, Cloud, n, L, 1, inf);
    mf1r = maxflow(Gc1, vs, vd);
end

% (E) reference's own final answer
[g, cn, ml, map] = HFL_SnF_v5(c.B, CS, EdgeSet, Cloud, n, L);

p = struct('MF1', mf1, 'RelaysOrig', mf0, 'RelaysResid', mf1r, ...
    'RefGroups', g, 'RefServed', sum(cn), 'RefClientNum', cn, ...
    'LostRelays', mf0 - mf1r, 'LostClients', mf1 - sum(cn));
end

function l = bestLayer(B, relay, cloud, n, L)
l = 0;
for ll = L:-1:1
    if reach(B, relay, ll, cloud, n, L), l = ll; return; end
end
end

function ok = reach(B, relay, layer, cloud, n, L)
F=[]; TT=[];
for l = layer:L
    for a = 1:n
        for b = 1:n
            if a==b || B(a,b,l) <= 0, continue; end
            F(end+1,1) = (l-1)*n+a; TT(end+1,1) = (l-1)*n+b;
        end
    end
end
for l = layer:L-1
    for a = 1:n, F(end+1,1) = (l-1)*n+a; TT(end+1,1) = l*n+a; end
end
ok = 0;
if isempty(F), return; end
G = digraph(F,TT);
src = (layer-1)*n+relay;
for l = layer:L
    if ~isempty(shortestpath(G, src, (l-1)*n+cloud)), ok = 1; return; end
end
end
