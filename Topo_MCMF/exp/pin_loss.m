addpath('D:/1/1myworkcode/Topo_opt');
% For each case: MF1, how many clients sit on relays that failed to upload,
% and how many are cut by the j<=uploadLayer truncation rule.
fprintf('%-5s %-5s %-6s %-7s %-9s %-9s %-10s %-9s\n', ...
  'util','seed','MF1','served','onFailed','cutByLayer','checkSum','ok');
for u=[0.60 0.70 0.80]
 for s=1:8
  c = make_case(struct('Util',u,'Seed',20260000+s));
  n=c.n; L=c.L; Nn=n*L; ES=c.EdgeSet; CS=c.ClientSet;
  Aux = tsmlg2adj(c.B,n,L,inf); vs=Nn+1; vd=vs+1;
  Gv = add_vnode_vedge_v2(digraph(Aux), CS, ES, n, L, 1, inf);
  [mf1,GF1] = maxflow(Gv,vs,vd);
  c2emap = C2E_Mapping_v4(CS, ES, GF1, vd, n, L);

  % arrival layer per (client, relay)
  arrive = zeros(numel(CS), numel(ES));
  for l=1:L
   for j=1:numel(ES)
    for k=1:numel(c2emap{l,j})
     i = find(CS==c2emap{l,j}(k),1);
     if arrive(i,j)==0, arrive(i,j)=l; end
    end
   end
  end

  [g,cn,ml,map] = HFL_SnF_v5(c.B,CS,ES,c.Cloud,n,L);
  % determine each relay's upload layer from the reference map
  upL = zeros(1,numel(ES));
  for j=1:numel(ES)
   if isempty(map{j}), upL(j)=0; continue; end
   % the layer where this relay's clients were kept = deepest arrival kept
   upL(j) = max(arrive(ismember(CS,map{j}), j));
  end
  onFailed = 0; cutByLayer = 0;
  for j=1:numel(ES)
   placed = sum(arrive(:,j)>0);
   if g>0 && upL(j)==0, onFailed = onFailed + placed; end
  end
  % cut = clients placed but whose arrival layer exceeds their relay's kept max
  for j=1:numel(ES)
   kept = numel(map{j}); placed = sum(arrive(:,j)>0);
   if placed > kept, cutByLayer = cutByLayer + (placed - kept); end
  end
  fprintf('%-5.2f %-5d %-6d %-7d %-9d %-9d %-10d %-9d\n', ...
    u,s,mf1,sum(cn),onFailed,cutByLayer,mf1-sum(cn), (onFailed+cutByLayer)==(mf1-sum(cn)));
 end
end