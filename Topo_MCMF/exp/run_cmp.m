addpath('D:/1/1myworkcode/Topo_opt');
fprintf('%-5s | %-19s | %-19s | %-5s %-5s\n','util','REF srv/cn','ONE srv/perRelay','sum','eq');
for u = [0.30 0.50 0.60 0.70 0.80]
  c = make_case(struct('Util',u));
  [g,cn,ml,~] = HFL_SnF_v5(c.B,c.ClientSet,c.EdgeSet,c.Cloud,c.n,c.L);
  r = solve_one_flow(c);
  fprintf('%-5.2f | %2d/%s | %2d/%s | %2d %2d\n', u, sum(cn), mat2str(cn), sum(r.PerRelay), mat2str(r.PerRelay), sum(r.PerRelay), isequal(sort(cn),sort(r.PerRelay)));
end