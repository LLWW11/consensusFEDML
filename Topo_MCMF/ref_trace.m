function [group_num, client_num, max_layer, actual_c2e_map, T] = ref_trace(B, ClientSet, EdgeSet, Cloud, n, L)
% Instrumented copy of Topo_opt/HFL_SnF_v5.m. Topo_opt is never modified.
T = struct();
w_srcEdge = 1; w_dstEdge = inf; Cost_of_TemporalLinks = inf;
AuxTopo = tsmlg2adj(B, n, L, Cost_of_TemporalLinks);
G = digraph(AuxTopo);
Gv = add_vnode_vedge_v2(G, ClientSet, EdgeSet, n, L, w_srcEdge, w_dstEdge);
vs = n*L+1; vd = vs+1;
[mf1, GF1] = maxflow(Gv, vs, vd);
T.MF1 = mf1; T.NumAggClients = mf1;
c2emap = C2E_Mapping_v4(ClientSet, EdgeSet, GF1, vd, n, L);

GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
A_usedBW = full(adjacency(GF2, 'weighted'));
T.nanAfterSub = nnz(isnan(A_usedBW));
T.negAfterSub = nnz(A_usedBW < 0);
A_PostEdge = AuxTopo - A_usedBW;
T.nanPost = nnz(isnan(A_PostEdge));
T.infPost = nnz(isinf(A_PostEdge));
G_PostEdge = digraph(A_PostEdge);

[x, ~] = find(GF1.Edges.EndNodes == vd);
Edge_list = GF1.Edges.EndNodes(x, 1)';
Weight_list = GF1.Edges.Weight(x)';
T.EdgeList1 = Edge_list; T.Weight1 = Weight_list;
actual_AggEdge_list = (mod(Edge_list, n) == 0).*n + mod(Edge_list, n);
actual_AggEdge = unique(actual_AggEdge_list);
T.AggEdge1 = actual_AggEdge;
priority = cell(1, numel(actual_AggEdge));
pnum = zeros(1, numel(actual_AggEdge));
for i = 1:numel(actual_AggEdge)
    indx = find(actual_AggEdge_list == actual_AggEdge(i));
    priority{1, i} = sort(Edge_list(indx), 'descend');
    pnum(i) = numel(priority{1, i});
end
curIdx = ones(1, numel(actual_AggEdge));
Current_edge = zeros(1, numel(actual_AggEdge));
T.Iters = {};
for i = 1:max(pnum)
    for j = 1:numel(actual_AggEdge), Current_edge(j) = priority{1, j}(curIdx(j)); end
    Gc = add_vnode_vedge_cloud(G_PostEdge, Current_edge, Cloud, n, L, w_srcEdge, w_dstEdge);
    [mf2, GF2c] = maxflow(Gc, vs, vd);
    rec = struct('it', i, 'cur', Current_edge, 'mf', mf2, 'succ', []);
    if mf2 > 0
        [xs, ~] = find(GF2c.Edges.EndNodes == vs);
        succ = GF2c.Edges.EndNodes(xs, 2)';
        rec.succ = (mod(succ, n) == 0).*n + mod(succ, n);
        T.Iters{end+1} = rec;
        if numel(rec.succ) == numel(actual_AggEdge), T.breakIter = i; break; end
    else
        rec.succ = []; T.Iters{end+1} = rec; succ = [];
    end
    fail = find(ismember(actual_AggEdge, rec.succ) == 0);
    curIdx(fail) = curIdx(fail) + 1;
    for k = 1:numel(curIdx), if curIdx(k) > pnum(k), curIdx(k) = pnum(k); end, end
end
num_agg_edges = mf2; T.MF2 = mf2;

[x, ~] = find(GF2c.Edges.EndNodes == vs);
AggEdge_list = GF2c.Edges.EndNodes(x, 2)';
T.AggEdgeListFinal = AggEdge_list;
actual_AggEdge_list2 = (mod(AggEdge_list, n) == 0).*n + mod(AggEdge_list, n);
T.ActualFinal = actual_AggEdge_list2;
AggEdge = unique(actual_AggEdge_list2);
T.AggEdge = AggEdge;

client_num = zeros(1, numel(EdgeSet));
for i = 1:numel(AggEdge)
    EdgeNode = AggEdge(i);
    x = find(actual_AggEdge_list2 == EdgeNode);
    T.idxUsed{i} = x;
    actual_clients = sum(Weight_list(x));
    T.weightsUsed{i} = Weight_list(x);
    x2 = find(EdgeSet == EdgeNode);
    client_num(x2) = actual_clients;
end
group_num = numel(AggEdge);
T.ClientNum = client_num;
T.GroupNum = group_num;
[x] = find(GF2c.Edges.EndNodes(:, 2) == vd);
nodes_list = GF2c.Edges.EndNodes(x, 1);
lay = floor((nodes_list - 1)./n) + 1;
max_layer = max(lay);
T.MaxLayer = max_layer;
T.UploadNodes = nodes_list;
actual_c2e_map = cell(1, numel(EdgeSet));
for i = 1:numel(AggEdge)
    EdgeNode = AggEdge(i);
    x2 = find(EdgeSet == EdgeNode);
    x1 = find(actual_AggEdge_list2 == EdgeNode);
    mL = max(floor((AggEdge_list(x1) - 1)./n) + 1);
    tmp = [];
    for j = 1:mL, tmp = [tmp, c2emap{j, x2}]; end
    actual_c2e_map{1, x2} = tmp;
end
end
