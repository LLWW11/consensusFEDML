addpath('D:/1/1myworkcode/Topo_opt');
% Correct residual = Aux - flow. How many relays can still upload on it?
fprintf('%-5s %-5s %-6s %-9s %-11s %-11s %-6s\n','util','seed','MF1','refGroups','relayResid','relayOrig','served');
for u=[0.50 0.60 0.70 0.80]
 for s=1:8
  c = make_case(struct('Util',u,'Seed',20260000+s));
  n=c.n; L=c.L; Nn=n*L;
  Aux = tsmlg2adj(c.B,n,L,inf);
  vs=Nn+1; vd=vs+1;
  Gv = add_vnode_vedge_v2(digraph(Aux), c.ClientSet, c.EdgeSet, n, L, 1, inf);
  [mf1,GF1] = maxflow(Gv,vs,vd);
  GF2 = rmnode(GF1,vd); GF2 = rmnode(GF2,vs);
  Apost = Aux - full(adjacency(GF2,'weighted'));
  cap = Aux(1:Nn,1:Nn); apost = Apost(1:Nn,1:Nn);
  rr=0; ro=0;
  for j=1:numel(c.EdgeSet)
   if any(feasibleLayers(apost,c.EdgeSet(j),c.Cloud,n,L)), rr=rr+1; end
   if any(feasibleLayers(cap,c.EdgeSet(j),c.Cloud,n,L)), ro=ro+1; end
  end
  [g,cn] = HFL_SnF_v5(c.B,c.ClientSet,c.EdgeSet,c.Cloud,n,L);
  fprintf('%-5.2f %-5d %-6d %-9d %-11d %-11d %-6d\n', u,s,mf1,g,rr,ro,sum(cn));
 end
end

function ls = feasibleLayers(A2, relay, cloud, n, L)
ls = [];
for l = 1:L, if canReach(A2, relay, l, cloud, n, L), ls(end+1)=l; end, end
end

function ok = canReach(A2, relay, layer, cloud, n, L)
N = n*L; seen = false(N,1); s = (layer-1)*n + relay; seen(s) = true;
q = s; h = 1; ok = false;
while h <= numel(q)
  u = q(h); h = h + 1;
  if mod(u-1,n)+1 == cloud, ok = true; return; end
  lu = floor((u-1)/n) + 1;
  if lu < L
    nx = u + n; if ~seen(nx), seen(nx)=true; q(end+1)=nx; end
  end
  base = (lu-1)*n;
  for w = find(A2(u, base+1:base+n) > 0)
    nx = base + w; if ~seen(nx), seen(nx)=true; q(end+1)=nx; end
  end
end
end