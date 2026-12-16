function d = diag2(c)
% Per-relay upload layer in the reference, plus the retention rule test.
n = c.n; L = c.L; Cloud = c.Cloud; EdgeSet = c.EdgeSet; ClientSet = c.ClientSet;
w_src = 1; w_dst = inf;
AuxTopo = tsmlg2adj(c.B, n, L, inf);
G = digraph(AuxTopo);
Gv = add_vnode_vedge_v2(G, ClientSet, EdgeSet, n, L, w_src, w_dst);
vs = n*L+1; vd = vs+1;
[mf1, GF1] = maxflow(Gv, vs, vd);
c2emap = C2E_Mapping_v4(ClientSet, EdgeSet, GF1, vd, n, L);

GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
A_used = full(adjacency(GF2, 'weighted'));
G_Post = digraph(AuxTopo - A_used);

[x,~] = find(GF1.Edges.EndNodes == vd);
Edge_list = GF1.Edges.EndNodes(x,1); Weight_list = GF1.Edges.Weight(x);
Edge_list = Edge_list'; Weight_list = Weight_list';
actual1 = (mod(Edge_list,n)==0).*n + mod(Edge_list,n);
aggE = unique(actual1);
prio = cell(1,numel(aggE)); pnum = zeros(1,numel(aggE));
for i = 1:numel(aggE)
    idx = find(actual1 == aggE(i));
    prio{1,i} = sort(Edge_list(idx),'descend');
    pnum(i) = numel(prio{1,i});
end
ci = ones(1,numel(aggE)); cur = zeros(1,numel(aggE));
for i = 1:max(pnum)
    for j = 1:numel(aggE), cur(j) = prio{1,j}(ci(j)); end
    Gc = add_vnode_vedge_cloud(G_Post, cur, Cloud, n, L, w_src, w_dst);
    [mf2, GF2c] = maxflow(Gc, vs, vd);
    if mf2 > 0
        [xs,~] = find(GF2c.Edges.EndNodes == vs);
        succ = GF2c.Edges.EndNodes(xs,2)';
        sAct = (mod(succ,n)==0).*n + mod(succ,n);
        if numel(sAct) == numel(aggE), break; end
    else
        sAct = [];
    end
    fail = find(ismember(aggE, sAct) == 0);
    ci(fail) = ci(fail)+1;
    for k = 1:numel(ci), if ci(k) > pnum(k), ci(k) = pnum(k); end, end
end

% final vd edges -> per-relay max upload layer
[x,~] = find(GF2c.Edges.EndNodes == vs);
AggEdge_list = GF2c.Edges.EndNodes(x,2)';
act2 = (mod(AggEdge_list,n)==0).*n + mod(AggEdge_list,n);
lay2 = floor((AggEdge_list-1)./n)+1;
d.Relays = aggE;
d.UpLayer = zeros(1,numel(aggE));
d.UpCount = zeros(1,numel(aggE));
for i = 1:numel(aggE)
    m = find(act2 == aggE(i));
    d.UpLayer(i) = max(lay2(m));
    d.UpCount(i) = numel(m);
    d.UpNodes{i} = AggEdge_list(m);
end
% arrival layer per client per relay
d.Arrive = zeros(numel(ClientSet), numel(EdgeSet));
for l = 1:L
    for j = 1:numel(EdgeSet)
        for k = 1:numel(c2emap{l,j})
            idx = find(ClientSet == c2emap{l,j}(k), 1);
            if d.Arrive(idx,j)==0, d.Arrive(idx,j)=l; end
        end
    end
end
% retention test: keep clients arriving at layer <= relay's own upload layer
d.Retain = zeros(1,numel(EdgeSet)); d.KeptMap = cell(1,numel(EdgeSet));
for j = 1:numel(EdgeSet)
    lay = d.UpLayer(aggE==EdgeSet(j));
    if isempty(lay), lay = 0; end
    keep = find(d.Arrive(:,j) > 0 & d.Arrive(:,j) <= lay)';
    d.KeptMap{j} = ClientSet(keep);
    d.Retain(j) = numel(keep);
end
cc = cellfun(@numel, c2emap);
d.TotalPlace = sum(cc(:));
d.AllPlaced = c2emap;
end
