addpath('D:/1/1myworkcode/Topo_opt');
fprintf('which HFL_SnF_v5: %s\n', which('HFL_SnF_v5'));
fprintf('which gen_random: %s\n', which('gen_random_tsmlg_v3'));
fprintf('which tsmlg2adj : %s\n', which('tsmlg2adj'));
for u = [0.30 0.50 0.60 0.70]
  c = make_case(struct('Util', u));
  [g, cn, ml, map] = HFL_SnF_v5(c.B, c.ClientSet, c.EdgeSet, c.Cloud, c.n, c.L);
  fprintf('util=%.2f waves=%d B0sum=%d Bsat=%d | groups=%d served=%d maxLayer=%d clientNum=%s\n', ...
      u, c.Waves, c.B0sum, c.Bsat, g, sum(cn), ml, mat2str(cn));
end
