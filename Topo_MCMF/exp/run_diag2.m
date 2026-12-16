addpath('D:/1/1myworkcode/Topo_opt');
for u = [0.30 0.50 0.60 0.70]
  c = make_case(struct('Util', u));
  [g, cn, ml, map] = HFL_SnF_v5(c.B, c.ClientSet, c.EdgeSet, c.Cloud, c.n, c.L);
  d = diag2(c);
  fprintf('=== util=%.2f  REAL g=%d served=%d ml=%d cn=%s\n', u, g, sum(cn), ml, mat2str(cn));
  fprintf('  relays=%s upLayer=%s upCount=%s\n', mat2str(d.Relays), mat2str(d.UpLayer), mat2str(d.UpCount));
  fprintf('  retainByUpLayer=%s  totalPlaced=%d\n', mat2str(d.Retain), d.TotalPlace);
  fprintf('  matchCn=%d matchRetain=%d\n', isequal(cn, d.Retain), isequal(cn, d.Retain));
  ok = true;
  for j=1:numel(c.EdgeSet)
     if ~isequal(sort(map{j}), sort(d.KeptMap{j})), ok=false; end
  end
  fprintf('  mapMatch=%d\n', ok);
end
