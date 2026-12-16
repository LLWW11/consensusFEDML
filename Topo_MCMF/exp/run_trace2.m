addpath('D:/1/1myworkcode/Topo_opt');
fprintf('resolved: %s | %s\n', which('HFL_SnF_v5'), which('gen_random_tsmlg_v3'));
for u = [0.30 0.50 0.60 0.70]
  c = make_case(struct('Util', u));
  [g1, cn1, ml1, map1] = HFL_SnF_v5(c.B, c.ClientSet, c.EdgeSet, c.Cloud, c.n, c.L);
  [g2, cn2, ml2, map2, T] = ref_trace(c.B, c.ClientSet, c.EdgeSet, c.Cloud, c.n, c.L);
  ok = isequal(cn1, cn2) && g1 == g2 && ml1 == ml2;
  fprintf('util=%.2f MATCH=%d real[g=%d served=%d ml=%d %s] trace[g=%d served=%d ml=%d %s]\n', ...
     u, ok, g1, sum(cn1), ml1, mat2str(cn1), g2, sum(cn2), ml2, mat2str(cn2));
  fprintf('   MF1=%d MF2=%d uploadRelays=%s layers=%s\n', T.MF1, T.MF2, mat2str(T.UploadRelays), mat2str(T.UploadLayers));
  fprintf('   perRelay clients: %s\n', mat2str(T.ClientNumMap));
end
