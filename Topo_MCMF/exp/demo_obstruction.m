% The obstruction, demonstrated directly on the reference's own graphs.
addpath('D:/1/1myworkcode/Topo_opt');
c = make_case(struct('Util',0.60));
n=c.n; L=c.L;
A = tsmlg2adj(c.B,n,L,inf); G = digraph(A);
Gv = add_vnode_vedge_v2(G, c.ClientSet, c.EdgeSet, n, L, 1, inf);
vs = n*L+1; vd = vs+1;
[mf1, GF1] = maxflow(Gv, vs, vd);
[x,~] = find(GF1.Edges.EndNodes == vd);
w = GF1.Edges.Weight(x)';
fprintf('PHASE 1: maxflow value = %d  = number of CLIENTS aggregated\n', mf1);
fprintf('  vd-edge weights (clients per relay-layer): %s\n', mat2str(w));
fprintf('  sum of weights = %d\n', sum(w));

GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
Aused = full(adjacency(GF2,'weighted'));
Gpost = digraph(A - Aused);
[x,~] = find(GF1.Edges.EndNodes == vd);
El = GF1.Edges.EndNodes(x,1)';
act = (mod(El,n)==0).*n + mod(El,n);
agg = unique(act);
cur = zeros(1,numel(agg));
for i=1:numel(agg)
  m = find(act==agg(i));
  cur(i) = max(El(m));
end
Gc = add_vnode_vedge_cloud(Gpost, cur, c.Cloud, n, L, 1, inf);
[mf2,~] = maxflow(Gc, vs, vd);
fprintf('PHASE 2: maxflow value = %d  = number of RELAYS uploaded\n', mf2);
fprintf('  relays attempted = %d\n', numel(agg));
fprintf('\nCONCLUSION: phase 1 counts CLIENTS, phase 2 counts RELAYS.\n');
fprintf('The compression ratio (clients per relay) is %0.2f, and it is exactly\n', mf1/max(mf2,1));
fprintf('what a single conserved flow quantity cannot represent.\n');