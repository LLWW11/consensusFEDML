function p = probe3(c)
% Same relays, same residual graph. Compare the reference's greedy layer
% escalation with the BEST layer assignment, exhaustively. If the best still
% cannot upload a relay, phase 1 has destroyed the capacity (not the heuristic).
n=c.n; L=c.L; Cloud=c.Cloud; ES=c.EdgeSet; CS=c.ClientSet;
Aux = tsmlg2adj(c.B, n, L, inf);
vs = n*L+1; vd = vs+1;
Gv = add_vnode_vedge_v2(digraph(Aux), CS, ES, n, L, 1, inf);
[mf1, GF1] = maxflow(Gv, vs, vd);
GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
A_post = Aux - full(adjacency(GF2,'weighted'));

% relays used in phase 1
[x,~] = find(GF1.Edges.EndNodes == vd);
El = GF1.Edges.EndNodes(x,1)';
Wl = GF1.Edges.Weight(x)';
act = (mod(El,n)==0).*n + mod(El,n);
agg = unique(act);

% layers at which each relay can still upload on the residual
feas = cell(1,numel(agg));
for i=1:numel(agg)
    ls=[]; 
    for l=1:L
        if reach(A_post, agg(i), l, Cloud, n, L), ls(end+1)=l; end
    end
    feas{i}=ls;
end

% exhaustive best over all layer combinations (small: <=4^6)
best=-1; bestCombo=[];
nC = cellfun(@numel, feas);
if all(nC>0)
    tot = prod(nC);
    for code = 0:(tot-1)
        sel = zeros(1,numel(agg)); r = code;
        for i=1:numel(agg)
            k = mod(r, nC(i)); r = floor(r/nC(i));
            sel(i) = feas{i}(k+1);
        end
        cur = (sel-1)*n + agg;
        mf = maxflow(add_vnode_vedge_cloud(digraph(A_post), cur, Cloud, n, L, 1, inf), vs, vd);
        if mf > best, best = mf; bestCombo = sel; end
    end
end

[g, cn] = HFL_SnF_v5(c.B, CS, ES, Cloud, n, L);
p = struct('MF1', mf1, 'RelayCount', numel(agg), 'RefGroups', g, ...
    'BestRelays', best, 'RefServed', sum(cn), ...
    'ClientsOnLostRelays', 0, 'FeasPerRelay', {feas}, 'BestCombo', bestCombo);
% clients sitting on relays that cannot upload at all in the residual
lost = agg(cellfun(@numel, feas) == 0);
idx = ismember(act, lost);
p.ClientsOnLostRelays = sum(Wl(idx));
p.LostRelays = lost;
end

function ok = reach(A, relay, layer, cloud, n, L)
F=[]; TT=[];
for l=layer:L
    for a=1:n
        for b=1:n
            if a==b || A(node(a,l,n), node(b,l,n)) <= 0, continue; end
            F(end+1,1)=node(a,l,n); TT(end+1,1)=node(b,l,n);
        end
    end
end
for l=layer:L-1
    for a=1:n, F(end+1,1)=node(a,l,n); TT(end+1,1)=node(a,l+1,n); end
end
ok=0; if isempty(F), return; end
G=digraph(F,TT); src=node(relay,layer,n);
for l=layer:L
    if ~isempty(shortestpath(G,src,node(cloud,l,n))), ok=1; return; end
end
end

function id = node(v,l,n)
id = (l-1)*n + v;
end
