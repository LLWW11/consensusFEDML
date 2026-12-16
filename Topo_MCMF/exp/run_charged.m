addpath('D:/1/1myworkcode/Topo_opt');
fprintf('%-6s %-6s %-7s %-7s %-9s %-8s %-6s\n','seed','util','REF','ONE','feasible','overflow','setEq');
N=0; bad=0; eq=0;
for u=[0.50 0.60 0.70 0.80]
 for s=1:8
  c = make_case(struct('Util',u,'Seed',20260000+s));
  [g,cn,ml,map] = HFL_SnF_v5(c.B,c.ClientSet,c.EdgeSet,c.Cloud,c.n,c.L);
  r = solve_one_flow(c, struct('ChargeUplink',1));
  v = verify_phys(c, r);
  refSet = sort(unique([map{:}])); oneSet = sort(unique([r.Map{:}]));
  e = isequal(refSet, oneSet);
  N=N+1; if ~v.Feasible, bad=bad+1; end; eq=eq+e;
  fprintf('%-6d %-6.2f %-7d %-7d %-9d %-8d %-6d\n', s, u, numel(refSet), numel(oneSet), v.Feasible, v.Overflow, e);
 end
end
fprintf('\n=== %d cases: infeasible=%d  servedSetEq=%d ===\n', N, bad, eq);