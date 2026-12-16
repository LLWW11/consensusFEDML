addpath('D:/1/1myworkcode/Topo_opt');
for u = [0.3 0.5 0.6 0.7]
  c = make_case(struct('Util', u));
  [g, cn, ml, map] = HFL_SnF_v5(c.B, c.ClientSet, c.EdgeSet, c.Cloud, c.n, c.L);
  fprintf('util=%.2f groups=%d served=%d maxLayer=%d clientNum=%s\n', u, g, sum(cn), ml, mat2str(cn));
  for j = 1:numel(c.EdgeSet)
    fprintf('   pos%d node%2d  n=%d  clients=%s\n', j, c.EdgeSet(j), numel(map{j}), mat2str(sort(map{j})));
  end
end
