addpath('D:/1/1myworkcode/Topo_opt');
% Disjoint attribution: each lost client goes to exactly one bucket.
%   bucket A = its relay never uploaded (whole group lost)
%   bucket B = relay uploaded, but client arrived after the truncation layer
fprintf('%-5s %-5s %-6s %-7s %-8s %-8s %-8s %-6s\n', ...
  'util','seed','MF1','served','lostA','lostB','total','ok');
ta=0; tb=0; N=0;
for u=[0.60 0.70 0.80]
 for s=1:8
  c = make_case(struct('Util',u,'Seed',20260000+s));
  n=c.n; L=c.L; Nn=n*L; ES=c.EdgeSet; CS=c.ClientSet;
  Aux = tsmlg2adj(c.B,n,L,inf); vs=Nn+1; vd=vs+1;
  Gv = add_vnode_vedge_v2(digraph(Aux), CS, ES, n, L, 1, inf);
  [mf1,GF1] = maxflow(Gv,vs,vd);
  c2emap = C2E_Mapping_v4(CS, ES, GF1, vd, n, L);
  arrive = zeros(numel(CS), numel(ES));
  for l=1:L
   for j=1:numel(ES)
    for k=1:numel(c2emap{l,j})
     i=find(CS==c2emap{l,j}(k),1); if arrive(i,j)==0, arrive(i,j)=l; end
    end
   end
  end
  [g,cn,ml,map] = HFL_SnF_v5(c.B,CS,ES,c.Cloud,n,L);
  lostA=0; lostB=0;
  for j=1:numel(ES)
   placed = sum(arrive(:,j)>0);
   kept   = numel(map{j});
   if kept==0
     lostA = lostA + placed;
   else
     lostB = lostB + (placed - kept);
   end
  end
  total = lostA+lostB; drop = mf1 - sum(cn);
  ta=ta+lostA; tb=tb+lostB; N=N+1;
  fprintf('%-5.2f %-5d %-6d %-7d %-8d %-8d %-8d %-6d\n', u,s,mf1,sum(cn),lostA,lostB,total,(total==drop));
 end
end
fprintf('\n=== %d cases: lostA(relay failed)=%d, lostB(truncated)=%d, total=%d ===\n', N, ta, tb, ta+tb);