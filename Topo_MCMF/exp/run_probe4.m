addpath('D:/1/1myworkcode/Topo_opt');
fprintf('%-5s %-5s %-6s %-6s %-8s %-9s %-12s %-10s\n','util','seed','MF1','served','relays','refGroups','deadRelays','clientsOnDead');
totMF=0; totSrv=0; totDead=0; totCl=0; N=0;
for u=[0.50 0.60 0.70 0.80]
 for s=1:8
  c = make_case(struct('Util',u,'Seed',20260000+s));
  q = probe4(c);
  totMF=totMF+q.MF1; totSrv=totSrv+q.RefServed; totCl=totCl+q.ClientsOnEmpty; N=N+1;
  if q.MF1 ~= q.RefServed || ~isempty(q.EmptyFeas)
   fprintf('%-5.2f %-5d %-6d %-6d %-8d %-9d %-12s %-10d\n', u, s, q.MF1, q.RefServed, q.Relays, q.RefGroups, mat2str(q.EmptyFeas), q.ClientsOnEmpty);
   totDead = totDead + numel(q.EmptyFeas);
  end
 end
end
fprintf('\n=== %d cases: MF1=%d served=%d discarded=%d (%.1f%%) ===\n', N, totMF, totSrv, totMF-totSrv, 100*(totMF-totSrv)/totMF);
fprintf('=== relays that cannot upload at ALL on residual: %d, their clients: %d ===\n', totDead, totCl);