function [g, cn, ml, map, T] = ref_trace(B, ClientSet, EdgeSet, Cloud, n, L)
% Faithful copy of Topo_opt/HFL_SnF_v5.m plus extraction of intermediates.
% Lives in exp/ so it never shadows and never modifies Topo_opt.
w_srcEdge = 1; w_dstEdge = inf; Cost_of_TemporalLinks = inf;
AuxTopo = tsmlg2adj(B, n, L, Cost_of_TemporalLinks);
g = 0; cn = zeros(1, numel(EdgeSet)); ml = 0;
map = cell(1, numel(EdgeSet)); for i = 1:numel(EdgeSet), map{1,i} = []; end
G = digraph(AuxTopo);
Gv = add_vnode_vedge_v2(G, ClientSet, EdgeSet, n, L, w_srcEdge, w_dstEdge);
vs = n*L + 1; vd = vs + 1;
[mf1, GF1] = maxflow(Gv, vs, vd);
T = struct('MF1', mf1);
if mf1 == 0, return; end
c2emap = C2E_Mapping_v4(ClientSet, EdgeSet, GF1, vd, n, L);
T.C2E = c2emap;
T.C2ECount = sum(cellfun(@numel, c2emap), 1);

GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
A_usedBW = full(adjacency(GF2, 'weighted'));
A_PostEdge = AuxTopo - A_usedBW;
G_PostEdge = digraph(A_PostEdge);
T.PostInf = nnz(isinf(A_PostEdge)); T.PostNan = nnz(isnan(A_PostEdge));
T.UsedBWsum = sum(A_usedBW(:));

[x, ~] = find(GF1.Edges.EndNodes == vd);
Edge_list = GF1.Edges.EndNodes(x,1); Weight_list = GF1.Edges.Weight(x);
Weight_list = Weight_list'; Edge_list = Edge_list';
actual_AggEdge_list = (mod(Edge_list,n)==0).*n + mod(Edge_list,n);
actual_AggEdge = unique(actual_AggEdge_list);
prio = cell(1,numel(actual_AggEdge)); pnum = zeros(1,numel(actual_AggEdge));
for i = 1:numel(actual_AggEdge)
    indx = find(actual_AggEdge_list == actual_AggEdge(i));
    prio{1,i} = sort(Edge_list(indx),'descend');
    pnum(i) = numel(prio{1,i});
end
curIdx = ones(1,numel(actual_AggEdge)); cur = zeros(1,numel(actual_AggEdge));
T.Iter = {};
for i = 1:max(pnum)
    for j = 1:numel(actual_AggEdge), cur(j) = prio{1,j}(curIdx(j)); end
    Gc = add_vnode_vedge_cloud(G_PostEdge, cur, Cloud, n, L, w_srcEdge, w_dstEdge);
    [mf2, GF2c] = maxflow(Gc, vs, vd);
    rec = struct('it', i, 'cur', cur, 'mf', mf2, 'succ', []);
    if mf2 > 0
        [xs,~] = find(GF2c.Edges.EndNodes == vs);
        succ = GF2c.Edges.EndNodes(xs,2)';
        rec.succ = (mod(succ,n)==0).*n + mod(succ,n);
        T.Iter{end+1} = rec;
        if numel(rec.succ) == numel(actual_AggEdge), T.breakIt = i; break; end
    else
        rec.succ = []; T.Iter{end+1} = rec;
    end
    fail = find(ismember(actual_AggEdge, rec.succ) == 0);
    curIdx(fail) = curIdx(fail) + 1;
    for k = 1:numel(curIdx), if curIdx(k) > pnum(k), curIdx(k) = pnum(k); end, end
end
T.MF2 = mf2;
if mf2 == 0, return; end
[x,~] = find(GF2c.Edges.EndNodes == vs);
AggEdge_list = GF2c.Edges.EndNodes(x,2)';
T.AggEdgeList = AggEdge_list;
actual2 = (mod(AggEdge_list,n)==0).*n + mod(AggEdge_list,n);
AggEdge = unique(actual2);
for i = 1:numel(AggEdge)
    x2 = find(actual2 == AggEdge(i));
    cn(find(EdgeSet == AggEdge(i))) = sum(Weight_list(x2));
end
g = numel(AggEdge);
[x] = find(GF2c.Edges.EndNodes(:,2) == vd);
nodes_list = GF2c.Edges.EndNodes(x,1);
layers = floor((nodes_list-1)./n) + 1;
ml = max(layers);
T.UploadNodes = nodes_list'; T.UploadLayers = layers'; T.UploadRelays = (mod(nodes_list,n)==0).*n + mod(nodes_list,n);
T.UploadRelays = T.UploadRelays';
for i = 1:numel(AggEdge)
    x2 = find(EdgeSet == AggEdge(i));
    x1 = find(actual2 == AggEdge(i));
    mL = max(floor((AggEdge_list(x1)-1)./n) + 1);
    tmp = [];
    for j = 1:mL, tmp = [tmp, c2emap{j,x2}]; end
    map{1,x2} = tmp;
end
T.MapFinal = map;
T.ClientNumMap = cellfun(@numel, map);
end
