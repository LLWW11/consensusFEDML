addpath('D:/1/1myworkcode/Topo_opt');
fprintf('%-5s %-5s %-8s %-9s %-9s %-10s %-10s\n','util','seed','MF1','capTotal','residTot','residRelay','usedRelay');
for u=[0.50 0.60 0.70 0.80]
 for s=1:3
  c = make_case(struct('Util',u,'Seed',20260000+s));
  q = probe6(c);
  fprintf('%-5.2f %-5d %-8d %-9d %-9d %-10d %-10d\n', u, s, q.MF1, q.CapTotal, q.ResidSum, q.ResidRelays, q.UsedRelays);
 end
end