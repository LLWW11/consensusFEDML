addpath('D:/1/1myworkcode/Topo_opt');
% With the CORRECT reading: adjacency(GF) = flow used; A_post = Aux - flow = residual.
% Re-verify the only claims that survive.
fprintf('%-5s %-5s %-6s %-8s %-9s %-9s %-7s\n','util','seed','MF1','served','capTotal','usedTot','DROP');
tmf=0; tsv=0; nd=0; N=0;
for u=[0.50 0.60 0.70 0.80]
 for s=1:8
  c = make_case(struct('Util',u,'Seed',20260000+s));
  [g,cn] = HFL_SnF_v5(c.B,c.ClientSet,c.EdgeSet,c.Cloud,c.n,c.L);
  n=c.n; L=c.L; Nn=n*L;
  Aux = tsmlg2adj(c.B,n,L,inf);
  vs=Nn+1; vd=vs+1;
  Gv = add_vnode_vedge_v2(digraph(Aux), c.ClientSet, c.EdgeSet, n, L, 1, inf);
  [mf1,GF1] = maxflow(Gv,vs,vd);
  GF2 = rmnode(GF1,vd); GF2 = rmnode(GF2,vs);
  Aflow = full(adjacency(GF2,'weighted'));
  Apost = Aux - Aflow;
  cap = Aux(1:Nn,1:Nn); m = cap>0 & cap<inf;
  used = Aflow(1:Nn,1:Nn);
  tmf=tmf+mf1; tsv=tsv+sum(cn); N=N+1; if mf1>sum(cn), nd=nd+1; end;
  if mf1 ~= sum(cn)
   fprintf('%-5.2f %-5d %-6d %-8d %-9d %-9d %-7d\n', u,s,mf1,sum(cn),sum(cap(m)),sum(used(m)),mf1-sum(cn));
  end
 end
end
fprintf('\n=== %d cases: sum MF1=%d, sum served=%d, dropped=%d (%.1f%%), cases with drop=%d ===\n', N, tmf, tsv, tmf-tsv, 100*(tmf-tsv)/tmf, nd);