function p = probe_uplink(c)
% Is each relay's feasible upload-layer set the same on the ORIGINAL graph as
% on the residual left by phase 1? If yes, the coupling is inactive and one
% max-flow can decide everything.
n = c.n; L = c.L; Cloud = c.Cloud; EdgeSet = c.EdgeSet; ClientSet = c.ClientSet;
AuxTopo = tsmlg2adj(c.B, n, L, inf);

% --- feasibility on the ORIGINAL graph: relay@l -> cloud with 1 unit
S0 = zeros(numel(EdgeSet), L);
for j = 1:numel(EdgeSet)
    for l = 1:L
        S0(j,l) = reach_one(AuxTopo, EdgeSet(j), l, Cloud, n, L);
    end
end

% --- phase 1 to get the residual
G = digraph(AuxTopo);
Gv = add_vnode_vedge_v2(G, ClientSet, EdgeSet, n, L, 1, inf);
vs = n*L+1; vd = vs+1;
[mf1, GF1] = maxflow(Gv, vs, vd);
GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
A_used = full(adjacency(GF2,'weighted'));
A_Post = AuxTopo - A_used;

% --- feasibility on the RESIDUAL graph
S1 = zeros(numel(EdgeSet), L);
for j = 1:numel(EdgeSet)
    for l = 1:L
        S1(j,l) = reach_one(A_Post, EdgeSet(j), l, Cloud, n, L);
    end
end
p = struct('S0',S0,'S1',S1,'MF1',mf1, ...
    'sameFeasible', isequal(S0,S1), 'diffCount', nnz(S0~=S1));
end

function ok = reach_one(A, relay, layer, cloud, n, L)
% Can relay@layer push one unit of bandwidth to cloud, moving forward in time only?
lo = (layer-1)*n + relay;
lc = (layer-1)*n + cloud;
N = n*L;
sub = A;
% forward-in-time only: allow intra-layer moves and later layers
for l = 1:L-1
    up = l*n; low = (l-1)*n;
    sub(low+1:up, 1:low) = 0;   % block backwards in time
end
D = digraph(sub);
ok = 0;
if lo <= N && lc <= N
    [mf,~] = maxflow(D, lo, lc);
    ok = mf >= 1;
end
end
