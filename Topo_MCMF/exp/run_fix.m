addpath('D:/1/1myworkcode/Topo_opt');
fprintf('%-5s %-5s %-6s %-9s %-9s %-10s %-10s\n','util','seed','MF1','refServed','fixServed','refGroups','fixGroups');
tr=0; tf=0;
for u=[0.50 0.60 0.70 0.80]
 for s=1:8
  c = make_case(struct('Util',u,'Seed',20260000+s));
  [g,cn] = HFL_SnF_v5(c.B,c.ClientSet,c.EdgeSet,c.Cloud,c.n,c.L);
  q = ref_fixed(c.B,c.ClientSet,c.EdgeSet,c.Cloud,c.n,c.L);
  tr=tr+sum(cn); tf=tf+q.ServedGood;
  fprintf('%-5.2f %-5d %-6d %-9d %-9d %-10d %-10d\n', u, s, q.MF1, sum(cn), q.ServedGood, g, q.Groups);
 end
end
fprintf('\n=== total: original=%d  one-line-fix=%d  delta=%+d ===\n', tr, tf, tf-tr);