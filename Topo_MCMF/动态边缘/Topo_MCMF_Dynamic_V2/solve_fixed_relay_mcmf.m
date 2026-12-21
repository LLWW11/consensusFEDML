function out = solve_fixed_relay_mcmf(B, clients, relays, cloud, clientLimit, searchOptions, acceptedPlan)
%SOLVE_FIXED_RELAY_MCMF 在固定候选边缘集合上预约回云路径并调度客户端。
%   先用最短路为每个有潜在输入的边缘预约一股上云路径，再在剩余图
%   接入客户端。允许同层先收后发及候选边缘空闲，禁止客户端直达。
%   clientLimit 可用于已知人数配额的独立重放，默认尽量覆盖客户端。
%   searchOptions.MinimizeMaxLayer 开启后，允许重新分组以提前最晚到云层。
%   省略该字段、单层输入或指定部分人数配额时，沿用一次接入求解。
%   动态搜索内部可传入已评分的完整预约，直接求接入流并复用保名单提前流程。

n = size(B, 1);
L = size(B, 3);
clients = clients(:)';
relays = relays(:)';
M = numel(clients);
if nargin < 5 || isempty(clientLimit), clientLimit = M; end
if nargin < 6, searchOptions = []; end
validateattributes(clientLimit, {'numeric'}, {'scalar','integer','>=',0,'<=',M});
validateattributes(B, {'numeric'}, {'real','finite','nonnegative','integer'});
assert(size(B, 2) == n && isscalar(cloud) && ismember(cloud, 1:n));
assert(all(ismember([clients relays], 1:n)) && ~ismember(cloud, [clients relays]));
assert(numel(unique(clients)) == M && numel(unique(relays)) == numel(relays));

% 接入阶段沿用旧图的云端中转语义。上云预留仍在首次到达云时终止。
% 旧图的无限存储用足够承载客户端与预约流的有限容量替代。
G = te_graph(B, n, L, 1, 1, M + numel(relays), 0);
optimize = isfield(searchOptions, 'MinimizeMaxLayer') && searchOptions.MinimizeMaxLayer;
replay = nargin >= 7 && ~isempty(acceptedPlan);
if replay
    assert(clientLimit == M && ~isempty(searchOptions),'动态预约需要完整客户端集合和搜索配置。');
    plan = check_plan(G,relays,cloud,acceptedPlan);
    search = struct('WinningClients',plan.Served,'UpperBound',plan.UpperBound, ...
        'OptimalCertified',plan.Served==plan.UpperBound,'MaxFlowCalls',0, ...
        'UplinkCandidates',0,'BeamTruncated',false);
    out = solve_ingress(G,clients,relays,clientLimit,plan,search,0);
    if ~optimize || L<=1 || out.Served==0, return; end
elseif ~optimize || L <= 1 || clientLimit < M || M == 0 || isempty(relays)
    out = solve_window(G, clients, relays, cloud, clientLimit, searchOptions, 0);
    return;
end

% 第 1 层若已交付全体客户端及最多的有效组，三个目标都已到达理论界。
maxGroups = min(M, numel(relays));
work = struct('MaxFlowCalls', 0, 'UplinkCandidates', 0, 'BeamTruncated', false);
if ~replay
    [out, work] = try_deadline(G, clients, relays, cloud, 1, maxGroups, searchOptions, work);
end
if replay || isempty(out)
    % 全时域排程给出可行的客户端名单、组数下限和截止层上限。
    if ~replay
        out = solve_window(G, clients, relays, cloud, clientLimit, searchOptions, 0);
    end
    work = add_search_work(work, out.Search);
    target = clients(ismember(clients, [out.ClientMap{:}]));
    first = 1;
    if ~replay && out.Served == M && out.GroupCount == maxGroups
        first = 2; % 同样的目标已经在第 1 层试过。
    end
    for deadline = first:out.MaxLayer-1
        [trial, work] = try_deadline(G, target, relays, cloud, deadline, ...
            out.GroupCount, searchOptions, work);
        if isempty(trial), continue; end
        % 短窗口全员可达只证明原名单可行。人数上界与证书沿用全时域结果。
        trial.Search.UpperBound = out.Search.UpperBound;
        trial.Search.OptimalCertified = out.Search.OptimalCertified;
        trial.MCMFCalls = trial.MCMFCalls + out.MCMFCalls;
        out = trial;
        break;
    end
end
out.Search.MaxFlowCalls = work.MaxFlowCalls;
out.Search.UplinkCandidates = work.UplinkCandidates;
out.Search.BeamTruncated = work.BeamTruncated;
end

function plan = check_plan(G,relays,cloud,plan)
%CHECK_PLAN 按物理弧编号重建容量，防止替换边缘后沿用旧索引或错误扣量。
assert(numel(plan.ReadyNode)==numel(relays) && numel(plan.PathEdges)==numel(relays));
plan.Residual = G.Cap;
for k=1:numel(relays)
    p = plan.PathEdges{k}(:);
    if isempty(p)
        assert(plan.ReadyNode(k)==0 && plan.ArrivalLayer(k)==0);
        continue
    end
    assert(numel(unique(p))==numel(p) && G.From(p(1))==plan.ReadyNode(k));
    assert(mod(plan.ReadyNode(k)-1,G.n)+1==relays(k));
    assert(all(G.To(p(1:end-1))==G.From(p(2:end))));
    assert(all(mod(G.From(p)-1,G.n)+1~=cloud) && mod(G.To(p(end))-1,G.n)+1==cloud);
    assert(ceil(G.To(p(end))/G.n)==plan.ArrivalLayer(k));
    plan.Residual(p)=plan.Residual(p)-1;
end
assert(all(plan.Residual>=0),'动态回云预约超过容量。');
end

function work = add_search_work(work, search)
%ADD_SEARCH_WORK 累计所有尝试的实际搜索开销，包括未成功的短窗口。
work.MaxFlowCalls = work.MaxFlowCalls + search.MaxFlowCalls;
work.UplinkCandidates = work.UplinkCandidates + search.UplinkCandidates;
work.BeamTruncated = work.BeamTruncated || search.BeamTruncated;
end

function [trial, work] = try_deadline(fullGraph, clients, relays, cloud, deadline, minGroups, options, work)
%TRY_DEADLINE 在已生成的容量图上试探一个到云截止层，允许边缘异步收口。
%   两类流分别独占网络时若仍无法达到配额，可以跳过本层的预约搜索。
trial = [];
G = fullGraph;
G.L = deadline;
G.NT = G.n * deadline;
% 时空弧只在同层或指向下一层。通信弧和等待弧分段编号，须保留原下标。
arcIds = find(fullGraph.To <= G.NT);
G.From = fullGraph.From(arcIds);
G.To = fullGraph.To(arcIds);
G.Cap = fullGraph.Cap(arcIds);
G.Cost = fullGraph.Cost(arcIds);

% 代表从各物理边缘第 1 层起可一直等待，故独立的回云流给出组数上界。
cloudNodes = cloud + (0:deadline-1) * G.n;
work.MaxFlowCalls = work.MaxFlowCalls + 1;
if relay_access_count(G, relays, G.Cap, cloudNodes, minGroups, 0) < minGroups
    return;
end
% 接入独占网络时，已到边缘的客户端均可等到截止层再进入收集口。
lastRelays = relays + (deadline-1) * G.n;
M = numel(clients);
work.MaxFlowCalls = work.MaxFlowCalls + 1;
if relay_access_count(G, clients, G.Cap, lastRelays, M, minGroups) < M
    return;
end

[trial, search] = solve_window(G, clients, relays, cloud, M, options, minGroups);
work = add_search_work(work, search);
if isempty(trial), return; end
assert(trial.Served == M && trial.GroupCount >= minGroups && trial.MaxLayer <= deadline, ...
    'MetroMCMF:Deadline', '提前排程未满足交付要求。');

% 返回的流和预约路径统一对应调用方的完整图，包括未实际启用的预约。
ingress = zeros(size(fullGraph.Cap));
uplink = zeros(size(fullGraph.Cap));
ingress(arcIds) = trial.IngressFlow;
uplink(arcIds) = trial.UplinkFlow;
trial.IngressFlow = ingress;
trial.UplinkFlow = uplink;
for j = 1:numel(relays)
    trial.UplinkPathEdges{j} = arcIds(trial.UplinkPathEdges{j});
end
end

function [out, search] = solve_window(G, clients, relays, cloud, clientLimit, searchOptions, minGroups)
%SOLVE_WINDOW 先搜索预约，只对满足本窗口交付要求的方案求一次最小费用流。
M = numel(clients);
plan = reserve_uplinks(G, clients, relays, cloud);
search = [];
useSearch = ~isempty(searchOptions);
if useSearch
    [plan, search] = search_relay_reservations(G, clients, relays, cloud, clientLimit, plan, searchOptions, minGroups);
    if minGroups > 0 && search.WinningClients < M
        out = [];
        return;
    end
end
out = solve_ingress(G,clients,relays,clientLimit,plan,search,minGroups);
end

function out = solve_ingress(G,clients,relays,clientLimit,plan,search,minGroups)
%SOLVE_INGRESS 共用固定与动态预约的接入求解、物理容量检查及名单回溯。
n = G.n;
M = numel(clients);
useSearch = ~isempty(search);
activePlan = find(plan.ReadyNode > 0);
E = numel(G.From);
[from, to, cap, source, sink, outlets] = relay_access_graph(G, clients, ...
    plan.Residual, plan.ReadyNode(activePlan), minGroups);
cost = [G.Cost; zeros(numel(from) - E, 1)];
[flow, served, ingressCost] = mcmf_ssp(from, to, cap, cost, source, sink, clientLimit);
if minGroups > 0
    % 将每个收集口的两条逻辑出弧合并，复用原来逐客户端的路径回溯。
    flow(outlets) = flow(outlets) + flow(outlets + numel(outlets));
    flow(E + M + numel(outlets) + 1:end) = 0;
end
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
            % 打分标准：字典序最大化
            %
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
