addpath('D:/1/1myworkcode/Topo_opt');
c = make_case(struct('Util',0.60));
n=c.n; L=c.L; N=n*L;
Aux = tsmlg2adj(c.B, n, L, inf);
vs = N+1; vd = vs+1;
Gv = add_vnode_vedge_v2(digraph(Aux), c.ClientSet, c.EdgeSet, n, L, 1, inf);
[mf1, GF1] = maxflow(Gv, vs, vd);
GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
Ares = full(adjacency(GF2,'weighted'));
Apost = Aux - Ares;

fprintf('phase-1 flow = %d client units\n', mf1);
fprintf('\nsample arcs (u,v): capacity | residual(GF) | A_post=Aux-residual | flowUsedByDecomp\n');
% decompose phase-1 flow to get true arc usage
fl = GF1;
% use the residual itself: used = cap - resid on the N x N block
cap = Aux(1:N,1:N);
res = Ares(1:N,1:N);
use = cap - res;
idx = find(cap>0 & cap<inf);
sample = idx(round(linspace(1, numel(idx), 12)));
for t = sample'
  [u,v] = ind2sub([N N], t);
  fprintf('(%3d,%3d): cap=%5.0f  resid=%5.0f  A_post=%5.0f   used=%5.0f\n', u, v, cap(t), res(t), Apost(t), use(t));
end
fprintf('\nsum over finite arcs: cap=%.0f resid=%.0f A_post=%.0f\n', sum(cap(idx)), sum(res(idx)), sum(Apost(idx)));
fprintf('A_post equals USED (cap-resid)? %d\n', isequal(Apost(idx), use(idx)));
fprintf('A_post equals REMAINING (resid)? %d\n', isequal(Apost(idx), res(idx)));