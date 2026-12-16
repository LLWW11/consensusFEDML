function d = diag_phase(c)
% Replay HFL_SnF_v5's two phases with logging. Topo_opt itself is untouched:
% we only call its helpers to rebuild the very same graphs.
n = c.n; L = c.L; Cloud = c.Cloud; EdgeSet = c.EdgeSet; ClientSet = c.ClientSet;
w_srcEdge = 1; w_dstEdge = inf; Cost_of_TemporalLinks = inf;

AuxTopo = tsmlg2adj(c.B, n, L, Cost_of_TemporalLinks);
G = digraph(AuxTopo);
Gv = add_vnode_vedge_v2(G, ClientSet, EdgeSet, n, L, w_srcEdge, w_dstEdge);
vs = n*L + 1; vd = vs + 1;
[mf1, GF1] = maxflow(Gv, vs, vd);
d = struct('MF1', mf1, 'MF2', 0, 'Iter', {{}}, 'PerRelay', [], 'Map', {{}});

c2emap = C2E_Mapping_v4(ClientSet, EdgeSet, GF1, vd, n, L);
d.Map = c2emap;
d.Phase1PerRelay = cellfun(@length, c2emap);
d.Phase1Total = sum(d.Phase1PerRelay);
% arrival layers: which layer did each client actually land at, per relay
arrive = zeros(numel(ClientSet), numel(EdgeSet));
for l = 1:L
    for j = 1:numel(EdgeSet)
        cl = c2emap{l, j};
        for k = 1:numel(cl)
            idx = find(ClientSet == cl(k));
            if arrive(idx, j) == 0, arrive(idx, j) = l; end
        end
    end
end
d.Arrive = arrive;

% ---- phase 2, exactly as HFL_SnF_v5 does it, with per-iteration logging
GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
A_usedBW = full(adjacency(GF2, 'weighted'));
A_Post = AuxTopo - A_usedBW;
G_Post = digraph(A_Post);

[x, ~] = find(GF1.Edges.EndNodes == vd);
Edge_list = GF1.Edges.EndNodes(x, 1)'; Weight_list = GF1.Edges.Weight(x)';
actual_list = (mod(Edge_list, n) == 0) .* n + mod(Edge_list, n);
aggEdge = unique(actual_list);
prio = cell(1, numel(aggEdge)); prioNum = zeros(1, numel(aggEdge));
for i = 1:numel(aggEdge)
    idx = find(actual_list == aggEdge(i));
    prio{1, i} = sort(Edge_list(idx), 'descend');
    prioNum(i) = numel(prio{1, i});
end
curIdx = ones(1, numel(aggEdge));
cur = zeros(1, numel(aggEdge));
for it = 1:max(prioNum)
    for j = 1:numel(aggEdge), cur(j) = prio{1, j}(curIdx(j)); end
    Gc = add_vnode_vedge_cloud(G_Post, cur, Cloud, n, L, w_srcEdge, w_dstEdge);
    vs2 = n*L + 1; vd2 = vs2 + 1;
    [mf2, GF2c] = maxflow(Gc, vs2, vd2);
    d.Iter{end+1} = struct('it', it, 'cur', cur, 'mf', mf2, 'ok', []);
    if mf2 > 0
        [xs, ~] = find(GF2c.Edges.EndNodes == vs2);
        succ = GF2c.Edges.EndNodes(xs, 2)';
        okNodes = (mod(succ, n) == 0) .* n + mod(succ, n);
        d.Iter{end}.ok = okNodes;
        if numel(unique(okNodes)) == numel(aggEdge)
            d.MF2 = mf2; d.FinalCur = cur; d.FinalOK = okNodes; break;
        end
    else
        okNodes = [];
    end
    fail = find(ismember(aggEdge, okNodes) == 0);
    curIdx(fail) = curIdx(fail) + 1;
    for k = 1:numel(curIdx)
        if curIdx(k) > prioNum(k), curIdx(k) = prioNum(k); end
    end
    d.MF2 = mf2; d.FinalCur = cur; d.FinalOK = okNodes;
end
d.AggEdge = aggEdge;
d.EdgeListVD = Edge_list;
d.ActualListVD = actual_list;
d.WeightVD = Weight_list;
% Which relay did C2E place each client on, and at which layer?
d.ClientRelay = zeros(1, numel(ClientSet));
d.ClientLayer = zeros(1, numel(ClientSet));
for l = 1:L
    for j = 1:numel(EdgeSet)
        cl = c2emap{l, j};
        for k = 1:numel(cl)
            idx = find(ClientSet == cl(k), 1);
            d.ClientRelay(idx) = EdgeSet(j);
            d.ClientLayer(idx) = l;
        end
    end
end
d.UploadLayerOf = @(node) 0; % placeholder, filled below
d.FinalLayer = zeros(1, numel(EdgeSet));
for i = 1:numel(d.FinalCur)
    nn = d.FinalCur(i);
    ln = floor((nn - 1) / n) + 1;
    p = find(EdgeSet == mod(nn - 1, n) + 1, 1);
    if ~isempty(p), d.FinalLayer(p) = ln; end
end
d.Failed = setdiff(aggEdge, d.FinalOK);

% Replay the final bookkeeping loop of HFL_SnF_v5 verbatim, to see what it keeps.
finalMap = cell(1, numel(EdgeSet));
clientNum = zeros(1, numel(EdgeSet));
for i = 1:numel(aggEdge)
    EdgeNode = aggEdge(i);
    x0 = find(EdgeSet == EdgeNode);
    x1 = find(actual_list == EdgeNode);
    layers = floor((Edge_list(x1) - 1) / n) + 1;
    mL = max(layers);
    for j = 1:mL
        finalMap{1, x0} = [finalMap{1, x0}, c2emap{j, x0}];
    end
    clientNum(x0) = numel(finalMap{1, x0});
end
d.FinalMap = finalMap;
d.ClientNum = clientNum;
d.Served = sum(clientNum);
d.UploadLayer = zeros(1, numel(EdgeSet));
for i = 1:numel(aggEdge)
    x0 = find(EdgeSet == aggEdge(i));
    x1 = find(actual_list == aggEdge(i));
    d.UploadLayer(x0) = max(floor((Edge_list(x1) - 1) / n) + 1);
end
end
