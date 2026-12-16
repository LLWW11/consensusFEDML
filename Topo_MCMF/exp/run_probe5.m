addpath('D:/1/1myworkcode/Topo_opt');
% Phase 1 held fixed. Only phase 2's layer choice changed.
fprintf('%-5s %-5s %-6s %-8s %-9s %-6s\n','util','seed','MF1','refServed','bestP2','gain');
gain=0; N=0; imp=0;
for u=[0.50 0.60 0.70 0.80]
 for s=1:8
  c = make_case(struct('Util',u,'Seed',20260000+s));
  q = probe5(c);
  gain=gain+q.Gain; N=N+1; if q.Gain>0, imp=imp+1; end
  if q.Gain ~= 0
   fprintf('%-5.2f %-5d %-6d %-8d %-9d %-6d\n', u, s, q.MF1, q.RefServed, q.BestPhase2, q.Gain);
  end
 end
end
fprintf('\n=== %d cases: phase-1 fixed, only phase-2 layer choice changed ===\n', N);
fprintf('=== total extra clients available = %d, cases improved = %d ===\n', gain, imp);