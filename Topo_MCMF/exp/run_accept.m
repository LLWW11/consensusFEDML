addpath('D:/1/1myworkcode/Topo_opt');
% The acceptance criterion the user stated: which CLIENTS take part.
% Per-relay distribution is NOT required to match.
fprintf('%-6s %-6s %-7s %-7s %-8s %-10s\n','seed','util','REF','ONE','setEq','missing/extra');
setEqN=0; N=0;
for u=[0.50 0.60 0.70 0.80]
 for s=1:12
  c = make_case(struct('Util',u,'Seed',20260000+s));
  [g,cn,ml,map] = HFL_SnF_v5(c.B,c.ClientSet,c.EdgeSet,c.Cloud,c.n,c.L);
  r = solve_one_flow(c);
  refSet = sort(unique([map{:}]));
  oneSet = sort(unique([r.Map{:}]));
  setEq = isequal(refSet, oneSet);
  miss = setdiff(refSet, oneSet); ext = setdiff(oneSet, refSet);
  N=N+1; setEqN=setEqN+setEq;
  fprintf('%-6d %-6.2f %-7d %-7d %-8d miss=%s ext=%s\n', s, u, numel(refSet), numel(oneSet), setEq, mat2str(miss), mat2str(ext));
 end
end
fprintf('\n=== served-client SET identical: %d/%d ===\n', setEqN, N);