addpath('D:/1/1myworkcode/Topo_opt');
% MF1 = clients aggregated in phase 1. served = clients that survived phase 2.
fprintf('%-5s %-5s %-7s %-9s %-9s %-7s %-7s %-7s\n','util','seed','MF1','upOrig','upResid','groups','served','DROP');
totMF1=0; totSrv=0; nDrop=0; N=0;
for u=[0.50 0.60 0.70 0.80]
 for s=1:8
  c = make_case(struct('Util',u,'Seed',20260000+s));
  q = probe2(c);
  fprintf('%-5.2f %-5d %-7d %-9d %-9d %-7d %-7d %-7d\n', u, s, q.MF1, q.RelaysOrig, q.RelaysResid, q.RefGroups, q.RefServed, q.MF1-q.RefServed);
  totMF1=totMF1+q.MF1; totSrv=totSrv+q.RefServed; if q.MF1>q.RefServed, nDrop=nDrop+1; end; N=N+1;
 end
end
fprintf('\n=== %d cases: total MF1=%d, total served=%d, discarded=%d (%.1f%%), cases with drop=%d ===\n', ...
  N, totMF1, totSrv, totMF1-totSrv, 100*(totMF1-totSrv)/totMF1, nDrop);