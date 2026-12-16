addpath('D:/1/1myworkcode/Topo_opt');
for u = [0.30 0.50 0.60 0.70]
  c = make_case(struct('Util', u));
  p = probe_uplink(c);
  fprintf('util=%.2f sameFeasible=%d diffCount=%d\n', u, p.sameFeasible, p.diffCount);
  fprintf('   S0 (original): %s\n', mat2str(p.S0));
  fprintf('   S1 (residual): %s\n', mat2str(p.S1));
end
