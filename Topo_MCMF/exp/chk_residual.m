addpath('D:/1/1myworkcode/Topo_opt');
c = make_case(struct('Util',0.60));
n=c.n; L=c.L;
Aux = tsmlg2adj(c.B, n, L, inf);
vs = n*L+1; vd = vs+1;
Gv = add_vnode_vedge_v2(digraph(Aux), c.ClientSet, c.EdgeSet, n, L, 1, inf);
[mf1, GF1] = maxflow(Gv, vs, vd);
GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
A_usedBW = full(adjacency(GF2,'weighted'));
A_post   = Aux - A_usedBW;

% Compare three candidate interpretations on the ORIGINAL capacity matrix.
capOrig = Aux(1:n*L, 1:n*L);
resid   = A_usedBW;            % what adjacency(GF) literally is
used    = capOrig - resid;     % capacity minus residual
fprintf('\nkey statistics on off-diagonal, finite arcs:\n');
m = capOrig > 0 & capOrig < inf;
fprintf('  arcs with finite capacity      : %d\n', nnz(m));
fprintf('  A_usedBW == residual           : %d of %d\n', nnz(A_usedBW(m) == resid(m)), nnz(m));
fprintf('  A_usedBW equals capacity-orig  : %d (should be many if it were "used"=cap means saturated)\n', nnz(A_usedBW(m) == capOrig(m)));

% What does A_post hold?
ap = A_post(1:n*L, 1:n*L);
fprintf('\nA_post (= Aux - A_usedBW) equals:\n');
fprintf('  capacity  (i.e. unchanged)     : %d arcs\n', nnz(ap(m) == capOrig(m)));
fprintf('  zero      (arc disappears)     : %d arcs\n', nnz(ap(m) == 0));
fprintf('  equals used-flow value         : %d arcs\n', nnz(ap(m) == used(m) & used(m) > 0));
fprintf('  negative                       : %d arcs\n', nnz(ap(m) < 0));

% Decisive test: does A_post hold the USED amount (bug) or the REMAINING (intent)?
fprintf('\n--- decisive ---\n');
fprintf('total original finite capacity  : %d\n', sum(capOrig(m)));
fprintf('total residual after phase 1    : %d\n', sum(resid(m)));
fprintf('total A_post on those arcs      : %d\n', sum(ap(m)));
fprintf('total actually used by phase 1  : %d\n', sum(used(m)));