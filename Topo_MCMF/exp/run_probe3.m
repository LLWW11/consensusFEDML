addpath('D:/1/1myworkcode/Topo_opt');
% Cases where the reference dropped clients: is it capacity or the heuristic?
fprintf('%-5s %-5s %-7s %-8s %-9s %-9s %-10s\n','util','seed','MF1','refServed','bestRelay','refGroups','clientsLost');
for u=[0.60 0.70 0.80]
 for s=1:8
  c = make_case(struct('Util',u,'Seed',20260000+s));
  q = probe3(c);
  if q.MF1 == q.RefServed, continue; end
  fprintf('%-5.2f %-5d %-7d %-8d %-9d %-9d %-10d\n', u, s, q.MF1, q.RefServed, q.BestRelays, q.RefGroups, q.ClientsOnLostRelays);
 end
end