addpath('D:/1/1myworkcode/Topo_opt');
% Strict test: for each relay, is the SET of participating clients identical?
fprintf('%-6s %-6s %-7s %-7s %-8s %-8s\n','seed','util','REF','ONE','setEq','countEq');
setEqN=0; cntEqN=0; betterN=0; worseN=0; N=0;
for u=[0.50 0.60 0.70]
 for s=1:10
  c = make_case(struct('Util',u,'Seed',20260000+s));
  [g,cn,ml,map] = HFL_SnF_v5(c.B,c.ClientSet,c.EdgeSet,c.Cloud,c.n,c.L);
  r = solve_one_flow(c);
  setEq=1;
  for j=1:numel(c.EdgeSet)
    a=sort(map{j}); b=sort(r.Map{j});
    if ~isequal(a,b), setEq=0; end
  end
  cntEq = isequal(sort(cn), sort(r.PerRelay));
  df = sum(r.PerRelay)-sum(cn);
  N=N+1; setEqN=setEqN+setEq; cntEqN=cntEqN+cntEq;
  if df>0, betterN=betterN+1; elseif df<0, worseN=worseN+1; end
  fprintf('%-6d %-6.2f %-7d %-7d %-8d %-8d\n', s, u, sum(cn), sum(r.PerRelay), setEq, cntEq);
 end
end
fprintf('\n=== SUMMARY over %d cases ===\n', N);
fprintf('per-relay client SET identical : %d/%d\n', setEqN, N);
fprintf('per-relay client COUNT identical: %d/%d\n', cntEqN, N);
fprintf('single flow BETTER: %d   WORSE: %d\n', betterN, worseN);