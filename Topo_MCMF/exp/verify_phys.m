function v = verify_phys(c, r)
% Check the single-flow schedule against the ORIGINAL bandwidth matrix.
% A schedule is feasible only if every physical arc is used no more than its
% wave capacity. This decides whether a larger served count is a real
% improvement or an artefact of an over-optimistic model.
n = c.n; L = c.L; Cloud = c.Cloud;
use = zeros(n, n, L);

for i = 1:numel(r.ClientPath)
    p = r.ClientPath{i};
    for k = 1:numel(p)-1
        u = p(k); w = p(k+1);
        if u > n*L || w > n*L, continue; end      % hub / sink arcs are virtual
        a = mod(u-1,n)+1; la = floor((u-1)/n)+1;
        b = mod(w-1,n)+1; lb = floor((w-1)/n)+1;
        if la == lb && a ~= b, use(a,b,la) = use(a,b,la) + 1; end
    end
end

% add one physical upload route per active relay
upFail = 0;
for j = 1:numel(c.EdgeSet)
    if r.UpLayer(j) == 0, continue; end
    p = uplink_route(c, c.EdgeSet(j), r.UpLayer(j));
    if isempty(p), upFail = upFail + 1; continue; end
    for k = 1:numel(p)-1
        u = p(k); w = p(k+1);
        a = mod(u-1,n)+1; la = floor((u-1)/n)+1;
        b = mod(w-1,n)+1; lb = floor((w-1)/n)+1;
        if la == lb && a ~= b, use(a,b,la) = use(a,b,la) + 1; end
    end
end

over = use - c.B;
v = struct('Feasible', all(over(:) <= 0), 'Overflow', max(over(:)), ...
    'NumOverflowArcs', nnz(over > 0), 'UpRouteFail', upFail, ...
    'Served', numel(r.ClientPath));
if ~v.Feasible
    [a,b,l] = ind2sub(size(over), find(over > 0, 5));
    v.Worst = [a b l over(sub2ind(size(over),a,b,l))];
end
end

function p = uplink_route(c, relay, layer)
n = c.n; L = c.L; Cloud = c.Cloud; F=[]; TT=[]; W=[];
for l = layer:L
    for a = 1:n
        for b = 1:n
            if a == b || c.B(a,b,l) <= 0, continue; end
            F(end+1,1)=(l-1)*n+a; TT(end+1,1)=(l-1)*n+b; W(end+1,1)=1;
        end
    end
end
for l = layer:L-1
    for a = 1:n, F(end+1,1)=(l-1)*n+a; TT(end+1,1)=l*n+a; W(end+1,1)=2; end
end
p = [];
if isempty(F), return; end
G = digraph(F,TT,W); src = (layer-1)*n+relay;
for l = layer:L
    q = shortestpath(G, src, (l-1)*n+Cloud);
    if ~isempty(q), p = q; return; end
end
end
