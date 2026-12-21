function G = te_graph(B, n, L, commCost, waitCost, waitCap, cloud)
%TE_GRAPH 构造同层通信弧与跨层等待弧，记录容量和费用。
% Time-expanded communication + waiting graph.
% Node id = (layer-1)*n + physical node.
% The cloud node is absorbing: it has no outgoing arc, because arriving at the
% cloud IS delivery. Letting it transit would let a token steal another's slot.
if nargin < 7, cloud = 0; end
cF = []; cT = []; cC = []; cW = [];
for l = 1:L
    A = B(:,:,l);
    [a, b] = find(A > 0);
    if isempty(a), continue; end
    keep = a ~= b;
    if cloud > 0, keep = keep & (a ~= cloud); end
    a = a(keep); b = b(keep);
    if isempty(a), continue; end
    w = A(sub2ind([n n], a, b));
    cF = [cF; (l-1)*n + a];
    cT = [cT; (l-1)*n + b];
    cC = [cC; w];
    cW = [cW; repmat(commCost, numel(a), 1)];
end
wF = []; wT = []; wC = []; wW = [];
if L > 1
    vv = (1:n)';
    if cloud > 0, vv(vv == cloud) = []; end
    for l = 1:L-1
        wF = [wF; (l-1)*n + vv];
        wT = [wT; l*n + vv];
        wC = [wC; repmat(waitCap, numel(vv), 1)];
        wW = [wW; repmat(waitCost, numel(vv), 1)];
    end
end
G.From = [cF; wF]; G.To = [cT; wT];
G.Cap = [cC; wC]; G.Cost = [cW; wW];
G.n = n; G.L = L; G.NT = n*L; G.Cloud = cloud;
end
