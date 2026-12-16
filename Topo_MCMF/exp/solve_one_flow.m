function r = solve_one_flow(c, opt)
% ONE min-cost flow per aggregation round. No phase 1 / phase 2 split.
%
% How the reference's "compression" becomes a flow object:
%   The reference lets a relay gather a whole group and then spend ONE unit of
%   uplink bandwidth for that group. As a flow, that is an arc whose capacity is
%   the group size -- the outlet. Giving each relay ONE hub node with capacity
%   Cout reproduces "a relay absorbs at most Cout clients in total".
%
% How the reference's retention rule becomes a flow object:
%   The reference keeps a client only if it reached the relay no later than the
%   layer at which the relay uploads. Arcs only run forward in time, so a client
%   that reaches (relay,l) can only leave through outlets at layer >= l. The
%   rule is therefore structural, not an extra constraint.
if nargin < 2, opt = struct(); end
d = struct('Cout', numel(c.ClientSet), 'LatencyCost', 1, 'ChargeUplink', 0);
fn = fieldnames(d);
for k = 1:numel(fn)
    if ~isfield(opt, fn{k}), opt.(fn{k}) = d.(fn{k}); end
end

n = c.n; L = c.L; Cloud = c.Cloud; EdgeSet = c.EdgeSet; CS = c.ClientSet;
N = n * L; S = N + 1; T = N + 2;

Buse = c.B;
if opt.ChargeUplink
    Buse = charge_uplinks(c);
end

F = []; TT = []; CP = []; CT = [];
for l = 1:L
    for a = 1:n
        for b = 1:n
            if a == b || Buse(a, b, l) <= 0, continue; end
            F(end+1,1) = (l-1)*n + a; TT(end+1,1) = (l-1)*n + b;
            CP(end+1,1) = Buse(a, b, l); CT(end+1,1) = 0;
        end
    end
end
for l = 1:L-1
    for a = 1:n
        F(end+1,1) = (l-1)*n + a; TT(end+1,1) = l*n + a;
        CP(end+1,1) = 1e6; CT(end+1,1) = opt.LatencyCost;
    end
end

nC = numel(CS);
clientArc = zeros(1, nC);
for i = 1:nC
    F(end+1,1) = S; TT(end+1,1) = CS(i); CP(end+1,1) = 1; CT(end+1,1) = 0;
    clientArc(i) = numel(F);
end

Feas = uplink_feasible(c);
hub = zeros(1, numel(EdgeSet));
nh = 0;
hubArcs = []; hubOfArc = [];
hubArcLayer = [];
for j = 1:numel(EdgeSet)
    if ~any(Feas(j,:)), continue; end
    nh = nh + 1; hub(j) = N + 2 + nh;
    for l = find(Feas(j,:))
        F(end+1,1) = (l-1)*n + EdgeSet(j); TT(end+1,1) = hub(j);
        CP(end+1,1) = opt.Cout; CT(end+1,1) = 0;
        hubArcs(end+1) = numel(F); hubOfArc(end+1) = j; hubArcLayer(end+1) = l;
    end
    F(end+1,1) = hub(j); TT(end+1,1) = T; CP(end+1,1) = opt.Cout; CT(end+1,1) = 0;
end

[flow, fval] = mcmf_ssp(F, TT, CP, CT, S, T, nC);

r = struct('Covered', fval, 'PerRelay', zeros(1, numel(EdgeSet)), ...
    'Map', {cell(1, numel(EdgeSet))}, 'MaxLayer', 0, ...
    'Hubs', hub, 'Feas', Feas, 'ClientArc', clientArc, 'TotalArcs', numel(F), ...
    'ClientPath', {{}}, 'ClientRelay', [], 'UpLayer', zeros(1, numel(EdgeSet)));

% Exact flow decomposition: peel one source->sink path at a time by BFS on the
% positive-flow subgraph, and read the outlet off the path.
fl = flow;
M = max([F; TT; S; T]) + 2;
for iter = 1:nC
    src = find(clientArc > 0 & fl(clientArc)' > 0, 1);
    if isempty(src), break; end
    chip = TT(clientArc(src));
    prevNode = -ones(1, M); prevNode(chip + 1) = 0;
    queue = chip; found = false;
    while ~isempty(queue) && ~found
        nq = [];
        for q = queue
            for e = find(F == q)'
                if fl(e) <= 0 || prevNode(TT(e) + 1) ~= -1, continue; end
                prevNode(TT(e) + 1) = q;
                if TT(e) == T, found = true; break; end
                nq(end+1) = TT(e);
            end
            if found, break; end
        end
        queue = nq;
    end
    if ~found, break; end
    fl(clientArc(src)) = fl(clientArc(src)) - 1;
    v = T; hitJ = 0; hitL = 0;
    while v ~= chip
        p = prevNode(v + 1);
        if p == -1, break; end
        e = find(F == p & TT == v & fl > 0, 1);
        if isempty(e), break; end
        k = find(hubArcs == e, 1);
        if ~isempty(k), hitJ = hubOfArc(k); hitL = hubArcLayer(k); end
        fl(e) = fl(e) - 1;
        v = p;
    end
    if v ~= chip, break; end
    if hitJ > 0
        r.Map{hitJ} = [r.Map{hitJ}, chip];
        r.PerRelay(hitJ) = r.PerRelay(hitJ) + 1;
        r.MaxLayer = max(r.MaxLayer, hitL);
        r.ClientPath{end+1} = nodeTrace(chip, prevNode, T);
        r.ClientRelay(end+1) = hitJ;
        r.UpLayer(hitJ) = max(r.UpLayer(hitJ), hitL);
    end
end
end

function p = nodeTrace(start, prevNode, sink)
p = sink;
while p(end) ~= start
    q = prevNode(p(end) + 1);
    if q == -1, break; end
    p(end+1) = q;
end
p = fliplr(p);
end

function Feas = uplink_feasible(c)
n = c.n; L = c.L; Feas = zeros(numel(c.EdgeSet), L);
for j = 1:numel(c.EdgeSet)
    for l = 1:L
        Feas(j,l) = reach_cloud(c, c.EdgeSet(j), l);
    end
end
end

function ok = reach_cloud(c, relay, layer)
n = c.n; L = c.L; Cloud = c.Cloud; F = []; TT = [];
for l = layer:L
    for a = 1:n
        for b = 1:n
            if a == b || c.B(a,b,l) <= 0, continue; end
            F(end+1,1) = (l-1)*n + a; TT(end+1,1) = (l-1)*n + b;
        end
    end
end
for l = layer:L-1
    for a = 1:n
        F(end+1,1) = (l-1)*n + a; TT(end+1,1) = l*n + a;
    end
end
ok = 0;
if isempty(F), return; end
G = digraph(F, TT);
src = (layer-1)*n + relay;
for l = layer:L
    if ~isempty(shortestpath(G, src, (l-1)*n + Cloud)), ok = 1; return; end
end
end

function B2 = charge_uplinks(c)
% ONE unit per relay for its upload path -- never one unit per client.
n = c.n; L = c.L; B2 = c.B;
Feas = uplink_feasible(c);
for j = 1:numel(c.EdgeSet)
    layers = find(Feas(j,:));
    if isempty(layers), continue; end
    p = uplink_route(c, c.EdgeSet(j), layers(end));
    if isempty(p), continue; end
    for s2 = 1:numel(p)-1
        a = mod(p(s2)-1,n)+1; la = floor((p(s2)-1)/n)+1;
        b = mod(p(s2+1)-1,n)+1; lb = floor((p(s2+1)-1)/n)+1;
        if la == lb && a ~= b, B2(a,b,la) = max(0, B2(a,b,la) - 1); end
    end
end
end

function p = uplink_route(c, relay, layer)
n = c.n; L = c.L; Cloud = c.Cloud; F = []; TT = []; W = [];
for l = layer:L
    for a = 1:n
        for b = 1:n
            if a == b || c.B(a,b,l) <= 0, continue; end
            F(end+1,1) = (l-1)*n + a; TT(end+1,1) = (l-1)*n + b; W(end+1,1) = 1;
        end
    end
end
for l = layer:L-1
    for a = 1:n
        F(end+1,1) = (l-1)*n + a; TT(end+1,1) = l*n + a; W(end+1,1) = 2;
    end
end
p = [];
if isempty(F), return; end
G = digraph(F, TT, W);
src = (layer-1)*n + relay;
for l = layer:L
    q = shortestpath(G, src, (l-1)*n + Cloud);
    if ~isempty(q), p = q; return; end
end
end
