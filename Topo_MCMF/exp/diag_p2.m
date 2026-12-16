function d = diag_p2(c)
% Isolate WHERE the reference loses clients: in the greedy per-relay layer
% escalation of phase 2, or in the semantics (retention / bandwidth)?
n = c.n; L = c.L; Cloud = c.Cloud; EdgeSet = c.EdgeSet; CS = c.ClientSet;
A = tsmlg2adj(c.B, n, L, inf);
G = digraph(A);
Gv = add_vnode_vedge_v2(G, CS, EdgeSet, n, L, 1, inf);
vs = n*L+1; vd = vs+1;
[mf1, GF1] = maxflow(Gv, vs, vd);

GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
Aused = full(adjacency(GF2,'weighted'));
Gpost = digraph(A - Aused);
[x,~] = find(GF1.Edges.EndNodes == vd);
El = GF1.Edges.EndNodes(x,1)'; Wl = GF1.Edges.Weight(x)';
act1 = (mod(El,n)==0).*n + mod(El,n);
aggE = unique(act1);

% (A) reference's greedy escalation
prio = cell(1,numel(aggE));
for i=1:numel(aggE)
    idx = find(act1==aggE(i));
    prio{1,i} = sort(El(idx),'descend');
end
ci = ones(1,numel(aggE)); cur = zeros(1,numel(aggE));
for i=1:max(cellfun(@numel,prio))
    for j=1:numel(aggE), cur(j)=prio{1,j}(ci(j)); end
    Gc = add_vnode_vedge_cloud(Gpost, cur, Cloud, n, L, 1, inf);
    [mf2, GFc] = maxflow(Gc, vs, vd);
    if mf2>0
        [xs,~]=find(GFc.Edges.EndNodes==vs);
        s=(mod(GFc.Edges.EndNodes(xs,2),n)==0).*n + mod(GFc.Edges.EndNodes(xs,2),n);
        s=s';
        if numel(s)==numel(aggE), break; end
    else
        s=[];
    end
    f = find(ismember(aggE,s)==0);
    ci(f)=ci(f)+1;
    for k=1:numel(ci), if ci(k)>numel(prio{k}), ci(k)=numel(prio{k}); end, end
end
d.greedyLayer = cur;
d.greedyMF = mf2;
d.greedyOK = (mod(GFc.Edges.EndNodes(find(GFc.Edges.EndNodes(:,2)==vd),1),n)==0).*n ...
    + mod(GFc.Edges.EndNodes(find(GFc.Edges.EndNodes(:,2)==vd),1),n);
d.greedyOK = d.greedyOK';

% (B) all relays at their LATEST feasible layer, ONE maxflow
lastL = zeros(1,numel(aggE));
for i=1:numel(aggE)
    lastL(i) = max(floor((prio{1,i}-1)/n)+1);
end
curB = zeros(1,numel(aggE));
for i=1:numel(aggE), curB(i) = (lastL(i)-1)*n + aggE(i); end
GcB = add_vnode_vedge_cloud(Gpost, curB, Cloud, n, L, 1, inf);
[mfB, ~] = maxflow(GcB, vs, vd);
d.globalMF = mfB;
d.globalN = numel(aggE);
d.mf1 = mf1;
end
