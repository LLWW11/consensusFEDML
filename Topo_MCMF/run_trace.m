addpath('D:/1/1myworkcode/Topo_opt');
c = make_case(struct('Util',0.6));
[g, cn, ml, map, T] = ref_trace(c.B, c.ClientSet, c.EdgeSet, c.Cloud, c.n, c.L);
fprintf('MF1=%d nanAfterSub=%d nanPost=%d infPost=%d breakIter=%d\n', T.MF1, T.nanAfterSub, T.nanPost, T.infPost, T.breakIter);
fprintf('phase1 EdgeList=%s\n', mat2str(T.EdgeList1));
fprintf('phase1 Weight  =%s\n', mat2str(T.Weight1));
for i=1:numel(T.Iters)
  it=T.Iters{i};
  fprintf(' it%d mf=%d cur=%s succ=%s\n', it.it, it.mf, mat2str(it.cur), mat2str(it.succ));
end
fprintf('final AggEdgeList=%s\n', mat2str(T.AggEdgeListFinal));
fprintf('final AggEdge=%s\n', mat2str(T.AggEdge));
fprintf('TRACE clientNum=%s group=%d served=%d maxLayer=%d\n', mat2str(cn), g, sum(cn), ml);
[g2, cn2, ml2, ~] = HFL_SnF_v5(c.B, c.ClientSet, c.EdgeSet, c.Cloud, c.n, c.L);
fprintf('REAL  clientNum=%s group=%d served=%d maxLayer=%d\n', mat2str(cn2), g2, sum(cn2), ml2);
