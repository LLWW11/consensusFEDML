function out = solve_fixed_relay_mcmf(B, clients, relays, cloud, clientLimit, searchOptions)
%SOLVE_FIXED_RELAY_MCMF 在固定候选边缘集合上预约回云路径并调度客户端。
%   先用最短路为每个有潜在输入的边缘预约一股上云路径，再在剩余图
%   接入客户端。允许同层先收后发及候选边缘空闲，禁止客户端直达。
%   独立消融仅求全时间窗口。两个开关均关闭时复现原 A4 的决策。
n = size(B, 1);
L = size(B, 3);
clients = clients(:)';
relays = relays(:)';
M = numel(clients);
if nargin < 5 || isempty(clientLimit), clientLimit = M; end
assert(nargin == 6 && isstruct(searchOptions) && ~searchOptions.MinimizeMaxLayer, ...
    'A68:ExplicitDeadline','实验只支持关闭显式提前到云的配置。');
validateattributes(clientLimit, {'numeric'}, {'scalar','integer','>=',0,'<=',M});
validateattributes(B, {'numeric'}, {'real','finite','nonnegative','integer'});
assert(size(B, 2) == n && isscalar(cloud) && ismember(cloud, 1:n));
assert(all(ismember([clients relays], 1:n)) && ~ismember(cloud, [clients relays]));
assert(numel(unique(clients)) == M && numel(unique(relays)) == numel(relays));

% 接入阶段沿用旧图的云端中转语义。上云预留仍在首次到达云时终止。
% 旧图的无限存储用足够承载客户端与预约流的有限容量替代。
G = a68.te_graph(B, n, L, 1, 1, M + numel(relays), 0);
plan = reserve_uplinks(G, clients, relays, cloud, searchOptions.GreedyTimeAware);
[plan, search] = a68.search_relay_reservations(G, clients, relays, cloud, clientLimit, plan, searchOptions);

% 仅对获胜预约执行一次原接入 MCMF，不试探其他窗口或分组下限。
E = numel(G.From);
activePlan = find(plan.ReadyNode > 0);
[from, to, cap, source, sink, outlets] = a68.relay_access_graph(G, clients, ...
    plan.Residual, plan.ReadyNode(activePlan), 0);
cost = [G.Cost; zeros(numel(from) - E, 1)];
[flow, served, ingressCost] = a68.mcmf_ssp(from, to, cap, cost, source, sink, clientLimit);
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
out.ReservedMaxLayer = max([0 plan.ArrivalLayer]);
out.Search = search;
assert(served == search.WinningClients && out.MaxLayer <= out.ReservedMaxLayer, ...
    'A68:Mismatch','预约搜索人数或最晚到云层不一致。');
end

function plan = reserve_uplinks(G, clients, relays, cloud, timeAware)
%RESERVE_UPLINKS 贪心试扣一股回云容量，按开关选择原评分或时间评分。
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
            residual(edges) = residual(edges) - 1;  % 试扣当前候选路径 1 股
            hasCapacity = residual > 0;             % 只留还有容量的弧
            % 每条弧 u→v 反成 v→u,且不带权重
            reverse = digraph(G.To(hasCapacity), G.From(hasCapacity), [], G.NT);

            outlets = [plan.ReadyNode(plan.ReadyNode > 0), node];% 从 outlet 出发做 BFS
            hops = distances(reverse, outlets, 1:G.NT);
            reach = isfinite(hops(:, clients));
            if ~any(reach(end, :)), continue; end
            reachable = nnz(any(reach, 1));
            cutBound = access_cut_bound(G, residual, clients, min(hops, [], 1), reachable);
            arrival = ceil(path(end)/n);
            if timeAware
                % 保留前三项，先比较预约最晚到云层，再比较当前路径到云层。
                newMaxLayer = max([plan.ArrivalLayer, arrival]);
                score = [cutBound, reachable, nnz(reach(end,:)), ...
                    -newMaxLayer, -arrival, layer, -distance];
            else
                score = [cutBound, reachable, nnz(reach(end,:)), layer, -arrival, -distance];
            end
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
    plan.ReadyNode(j) = best.Node;          % 边缘聚合对应的时空节点
    plan.ArrivalLayer(j) = best.Arrival;    % 首次到达云端的时间层
    plan.PathEdges{j} = best.PathEdges;     % 经过的时空弧编号
    plan.Residual = best.Residual;          % 扣除已预约容量后的剩余容量
    remaining(remaining == j) = [];
end
end

function bound = access_cut_bound(G, residual, clients, hops, reachable)
%ACCESS_CUT_BOUND 用到最近接收口的跳数分层，估计并发接入量的上界。
%   每层割都把全部接收口放在汇侧。割容量包括进入汇侧的物理弧，
%   以及本身位于汇侧的客户端各自的一股虚拟源流量。

bound = reachable; % 初始上界 = 可达客户端数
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
