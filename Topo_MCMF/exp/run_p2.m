addpath('D:/1/1myworkcode/Topo_opt');
fprintf('%s\n','--- where does phase 2 lose clients? ---');
fprintf('%-5s %-8s %-8s %-10s %-10s\n','util','MF1','greedy','globalAll','relays');
for u=[0.50 0.60 0.70 0.80]
  c = make_case(struct('Util',u));
  dd = diag_p2(c);
  fprintf('%-5.2f %-8d %-8d %-10d %-10d\n', u, dd.mf1, dd.greedyMF, dd.globalMF, dd.globalN);
end
fprintf('%s\n','--- multiseed: single flow vs two-phase ---');
fprintf('%-6s %-6s %-8s %-8s %-6s\n','seed','util','REF','ONE','diff');
tot=0; agree=0; better=0; worse=0;
for s=1:10
  c = make_case(struct('Util',0.60,'Seed',20260000+s));
  [g,cn] = HFL_SnF_v5(c.B,c.ClientSet,c.EdgeSet,c.Cloud,c.n,c.L);
  r = solve_one_flow(c);
  df = sum(r.PerRelay) - sum(cn);
  tot=tot+1; if df==0, agree=agree+1; elseif df>0, better=better+1; else, worse=worse+1; end
  fprintf('%-6d %-6.2f %-8d %-8d %-6d\n', s, 0.60, sum(cn), sum(r.PerRelay), df);
end
fprintf('agree=%d better=%d worse=%d of %d\n', agree, better, worse, tot);