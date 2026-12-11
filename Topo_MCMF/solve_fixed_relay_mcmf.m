function out = solve_fixed_relay_mcmf(B, clients, relays, cloud, clientLimit, searchOptions)
%SOLVE_FIXED_RELAY_MCMF 在固定候选边缘集合上用一次最小费用最大流调度。
%   先用最短路为每个有潜在输入的边缘预约一股上云路径，再在剩余图
%   接入客户端。允许同层先收后发及候选边缘空闲，禁止客户端直达。
%   clientLimit 可用于已知人数配额的独立重放，默认尽量覆盖客户端。
%   提供 searchOptions 时，先比较多套上云预约，再为最终方案求一次最小费用流。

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

% 接入阶段沿用旧图的云端中转语义。上云预留仍在首次到达云时终止。
% 旧图的无限存储用足够承载客户端与预约流的有限容量替代。
G = te_graph(B, n, L, 1, 1, M + numel(relays), 0);
plan = reserve_uplinks(G, clients, relays, cloud);
useSearch = nargin >= 6 && ~isempty(searchOptions);
if useSearch
    [plan, search] = search_relay_reservations(G, clients, relays, cloud, ...
        clientLimit, plan, searchOptions);
end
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
if useSearch
    assert(served == search.WinningClients, 'MetroMCMF:SearchCount', ...
        '最终最小费用流与预约搜索的人数不一致。');
    out.Search = search;
end
end

function plan = reserve_uplinks(G, clients, relays, cloud)
%RESERVE_UPLINKS 用最短路与接入容量上界选取各组的上云预约。
%   预约前比较共享链路割的容量。容量与可达性相同时优先延长收集窗口，
%   再比较到云层与上云费用。每条预约路径扣除一股物理容量。

Q = numel(relays);
n = G.n;
cloudNodes = cloud + (0:G.L-1) * n;
terminal = G.NT + 1;
plan = struct('ReadyNode', zeros(1, Q), 'ArrivalLayer', zeros(1, Q), ...
    'PathEdges', {cell(1, Q)}, 'Residual', G.Cap);
arcId = sparse(G.From, G.To, (1:numel(G.From))', G.NT, G.NT);
remaining = 1:Q;
while ~isempty(remaining) && ~isempty(clients)
    available = plan.Residual > 0 & ~ismember(G.From, cloudNodes);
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
            hops = distances(reverse, outlets, 1:G.NT);
            reach = isfinite(hops(:, clients));
            if ~any(reach(end, :)), continue; end
            reachable = nnz(any(reach, 1));
            cutBound = access_cut_bound(G, residual, clients, min(hops, [], 1), reachable);
            arrival = ceil(path(end)/n);
            score = [cutBound, reachable, nnz(reach(end, :)), layer, -arrival, -distance];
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

function bound = access_cut_bound(G, residual, clients, hops, reachable)
%ACCESS_CUT_BOUND 用到最近接收口的跳数分层，估计并发接入量的上界。
%   每层割都把全部接收口放在汇侧。割容量包括进入汇侧的物理弧，
%   以及本身位于汇侧的客户端各自的一股虚拟源流量。

bound = reachable;
finite = hops(isfinite(hops));
for radius = 0:max(finite)
    sinkSide = hops <= radius;
    crossing = ~sinkSide(G.From(:)) & sinkSide(G.To(:));
    cutCapacity = nnz(sinkSide(clients)) + sum(residual(crossing));
    bound = min(bound, cutCapacity);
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
