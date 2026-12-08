function out = solve_fixed_relay_mcmf(B, clients, relays, cloud, clientLimit)
%SOLVE_FIXED_RELAY_MCMF 在固定候选边缘集合上用一次最小费用最大流调度。
%   先用最短路为每个有潜在输入的边缘预约一股上云路径，再在剩余图
%   接入客户端。允许同层先收后发及候选边缘空闲，禁止客户端直达。
%   clientLimit 可用于已知人数配额的独立重放，默认尽量覆盖客户端。

n = size(B, 1);
L = size(B, 3);
clients = clients(:)';
relays = relays(:)';
M = numel(clients);
if nargin < 5 || isempty(clientLimit), clientLimit = M; end
validateattributes(clientLimit, {'numeric'}, {'scalar','integer','>=',0,'<=',M});
validateattributes(B, {'numeric'}, {'real','finite','nonnegative','integer'});
assert(size(B, 2) == n && isscalar(cloud) && ismember(cloud, 1:n));
assert(all(ismember([clients relays], 1:n)) && ~ismember(cloud, [clients relays]));
assert(numel(unique(clients)) == M && numel(unique(relays)) == numel(relays));

% 旧方法允许充足的跨层存储。有限的等效上界包含客户端和预约流。
G = te_graph(B, n, L, 1, 1, M + numel(relays), cloud);
plan = reserve_uplinks(G, clients, relays, cloud);
activePlan = find(plan.ReadyNode > 0);
source = G.NT + 1;
sink = source + 1;
E = numel(G.From);
from = [G.From; repmat(source, M, 1); plan.ReadyNode(activePlan)'];
to = [G.To; clients'; repmat(sink, numel(activePlan), 1)];
cap = [plan.Residual; ones(M, 1); repmat(M, numel(activePlan), 1)];
cost = [G.Cost; zeros(M + numel(activePlan), 1)];
[flow, served, ingressCost] = mcmf_ssp(from, to, cap, cost, source, sink, clientLimit);
outlets = E + M + (1:numel(activePlan));
counts = zeros(size(relays));
counts(activePlan) = flow(outlets);
used = find(counts > 0);

% 未接入任何客户端的预约不计入实际上云流。两类流共同校验物理容量。
uplinkFlow = zeros(E, 1);
for j = used
    uplinkFlow(plan.PathEdges{j}) = uplinkFlow(plan.PathEdges{j}) + 1;
end
assert(all(flow(1:E) + uplinkFlow <= G.Cap), 'MetroMCMF:Capacity', '端到端链路容量超限。');
assert(served == sum(counts), 'MetroMCMF:Count', '客户端流量与分组人数不一致。');
map = decompose_clients(from, to, flow, clients, source, sink, outlets, activePlan, numel(relays));
assert(isequal(cellfun(@numel, map), counts), 'MetroMCMF:Mapping', '客户端回溯与分组人数不一致。');

out = struct('Served', served, 'Counts', counts, 'ClientMap', {map}, ...
    'ActiveRelays', relays(used), 'GroupCount', numel(used), ...
    'ReadyLayer', ceil(plan.ReadyNode / n), 'ArrivalLayer', plan.ArrivalLayer, ...
    'MaxLayer', max([0 plan.ArrivalLayer(used)]), ...
    'MCMFCalls', 1, 'Cost', ingressCost + G.Cost' * uplinkFlow, ...
    'UplinkPathEdges', {plan.PathEdges}, 'IngressFlow', flow(1:E), 'UplinkFlow', uplinkFlow);
end

function plan = reserve_uplinks(G, clients, relays, cloud)
%RESERVE_UPLINKS 用残余图最短路和客户端可达性确定每组的上云预约。
%   每次优先保留更多仍能接入的客户端，随后比较新边缘可接入人数、
%   实际到云层和路径费用。所有预约都从原图扣除该路径的一股容量。

Q = numel(relays);
n = G.n;
cloudNodes = cloud + (0:G.L-1) * n;
terminal = G.NT + 1;
plan = struct('ReadyNode', zeros(1, Q), 'ArrivalLayer', zeros(1, Q), ...
    'PathEdges', {cell(1, Q)}, 'Residual', G.Cap);
arcId = sparse(G.From, G.To, (1:numel(G.From))', G.NT, G.NT);
remaining = 1:Q;
while ~isempty(remaining) && ~isempty(clients)
    available = plan.Residual > 0;
    uplinks = digraph([G.From(available); cloudNodes'], ...
        [G.To(available); repmat(terminal, G.L, 1)], ...
        [G.Cost(available); zeros(G.L, 1)], terminal);
    bestScore = [];
    best = struct();
    for j = remaining
        for layer = 1:G.L
            node = (layer-1)*n + relays(j);
            [path, distance] = shortestpath(uplinks, node, terminal);
            if isempty(path), continue; end
            path = path(1:end-1);
            edges = full(arcId(sub2ind([G.NT G.NT], path(1:end-1), path(2:end))));
            residual = plan.Residual;
            residual(edges) = residual(edges) - 1;
            hasCapacity = residual > 0;
            reverse = digraph(G.To(hasCapacity), G.From(hasCapacity), [], G.NT);
            outlets = [plan.ReadyNode(plan.ReadyNode > 0), node];
            reach = isfinite(distances(reverse, outlets, clients));
            if ~any(reach(end, :)), continue; end
            arrival = ceil(path(end)/n);
            score = [nnz(any(reach, 1)), nnz(reach(end, :)), -arrival, -distance, -layer];
            if ~isempty(bestScore)
                firstDifference = find(score ~= bestScore, 1);
                if isempty(firstDifference) || score(firstDifference) < bestScore(firstDifference), continue; end
            end
            bestScore = score;
            best = struct('RelayIndex', j, 'Node', node, 'Arrival', arrival, ...
                'PathEdges', edges, 'Residual', residual);
        end
    end
    if isempty(bestScore), break; end
    j = best.RelayIndex;
    plan.ReadyNode(j) = best.Node;
    plan.ArrivalLayer(j) = best.Arrival;
    plan.PathEdges{j} = best.PathEdges;
    plan.Residual = best.Residual;
    remaining(remaining == j) = [];
end
end

function map = decompose_clients(from, to, flow, clients, source, sink, outlets, plan, count)
%DECOMPOSE_CLIENTS 用共享剩余流分解各客户端路径并记录所属边缘。

map = cell(1, count);
for client = clients
    ingress = find(from == source & to == client, 1);
    if flow(ingress) == 0, continue; end
    positive = find(flow > 0);
    graph = digraph(from(positive), to(positive), [], sink);
    path = shortestpath(graph, client, sink);
    assert(~isempty(path), 'MetroMCMF:Path', '已接入客户端缺少到边缘的流路径。');
    flow(ingress) = flow(ingress) - 1;
    for i = 1:numel(path)-1
        arc = find(from == path(i) & to == path(i+1) & flow > 0, 1);
        assert(~isempty(arc), 'MetroMCMF:Path', '路径分解超过边流量。');
        flow(arc) = flow(arc) - 1;
    end
    j = plan(outlets == arc);
    assert(isscalar(j), 'MetroMCMF:Outlet', '客户端路径缺少唯一边缘出口。');
    map{j}(end+1) = client;
end
end
