function [bestPlan, stats] = search_relay_reservations(G, clients, relays, cloud, clientLimit, greedy, options)
%SEARCH_RELAY_RESERVATIONS 用束搜索比较可行的异步回云预约。
%   每个完整预约都以剩余图上的客户端最大流计分，只把赢家交给最小费用流。
%   部分预约放宽尚未决定的边缘和回云占用，用所得人数上界剪枝。

validateattributes(options, {'struct'}, {'scalar'});
validateattributes(options.BeamWidth, {'numeric'}, {'scalar','integer','positive','finite'});
validateattributes(options.PathsPerLayer, {'numeric'}, {'scalar','integer','positive','finite'});

numRelays = numel(relays);
cloudNodes = cloud + (0:G.L-1) * G.n;
terminal = G.NT + 1;
uplinkArcs = ~ismember(G.From, cloudNodes);
uplinks = digraph([G.From(uplinkArcs); cloudNodes'], ...
    [G.To(uplinkArcs); repmat(terminal, G.L, 1)], ...
    [G.Cost(uplinkArcs); zeros(G.L, 1)], terminal);
canUpload = isfinite(distances(flipedge(uplinks), terminal));
viable = cell(1, numRelays);
for relay = 1:numRelays
    nodes = relays(relay) + (0:G.L-1) * G.n;
    viable{relay} = nodes(canUpload(nodes));
end

% 放宽每边缘仅一次聚合及上云容量占用，得到未截断候选全集的上界。
upper = access_count(G, clients, G.Cap, [viable{:}], clientLimit);
bestPlan = greedy;
best = access_count(G, clients, greedy.Residual, greedy.ReadyNode, clientLimit);
stats = struct('GreedyClients', best, 'WinningClients', best, 'UpperBound', upper, ...
    'OptimalCertified', best == upper, 'MaxFlowCalls', 2, 'BeamTruncated', false, ...
    'UplinkCandidates', 0);
assert(best <= upper, 'MetroMCMF:SearchBound', '贪心预约人数超过了全局放宽上界。');
if best == upper
    return;
end

optionsByRelay = build_candidates(G, uplinks, terminal, viable, greedy, options.PathsPerLayer);
stats.UplinkCandidates = sum(cellfun(@numel, optionsByRelay)) - numRelays;
[~, order] = sort(cellfun(@numel, optionsByRelay));

% 收集口的原图可达客户端数仅用于同上界排序，不参与剪枝。
potentialNodes = [viable{:}];
reverseIngress = digraph(G.To, G.From, [], G.NT);
potential = false(G.NT, numel(clients));
potential(potentialNodes, :) = isfinite(distances(reverseIngress, potentialNodes, clients));
emptyPlan = struct('ReadyNode', zeros(1, numRelays), 'ArrivalLayer', zeros(1, numRelays), ...
    'PathEdges', {cell(1, numRelays)}, 'Residual', G.Cap);
initial = struct('Plan', emptyPlan, 'Covered', false(1, numel(clients)), 'Cost', 0);
beam = initial;

for depth = 1:numRelays
    relay = order(depth);
    future = [viable{order(depth+1:end)}];
    choices = optionsByRelay{relay};
    successors = repmat(initial, 1, numel(beam) * numel(choices));
    scores = zeros(numel(successors), 3);
    count = 0;
    for state = beam
        for choice = choices
            path = choice.PathEdges;
            if any(state.Plan.Residual(path) < 1)
                continue;
            end
            next = state;
            next.Plan.ReadyNode(relay) = choice.ReadyNode;
            next.Plan.ArrivalLayer(relay) = choice.ArrivalLayer;
            next.Plan.PathEdges{relay} = path;
            next.Plan.Residual(path) = next.Plan.Residual(path) - 1;
            bound = access_count(G, clients, next.Plan.Residual, ...
                [next.Plan.ReadyNode, future], clientLimit);
            stats.MaxFlowCalls = stats.MaxFlowCalls + 1;
            if bound <= best
                continue;
            end
            if depth == numRelays
                best = bound;
                bestPlan = next.Plan;
                if best == upper
                    break;
                end
                continue;
            end
            if choice.ReadyNode > 0
                next.Covered = next.Covered | potential(choice.ReadyNode, :);
            end
            next.Cost = state.Cost + sum(G.Cost(path));
            count = count + 1;
            successors(count) = next;
            scores(count, :) = [bound, nnz(next.Covered), -next.Cost];
        end
        if best == upper
            break;
        end
    end
    if depth == numRelays || count == 0
        break;
    end
    [~, ranked] = sortrows(scores(1:count, :), [-1 -2 -3]);
    stats.BeamTruncated = stats.BeamTruncated || count > options.BeamWidth;
    beam = successors(ranked(1:min(count, options.BeamWidth)));
end

stats.WinningClients = best;
stats.OptimalCertified = best == upper;
end

function byRelay = build_candidates(G, uplinks, terminal, viable, greedy, pathsPerLayer)
%BUILD_CANDIDATES 为每层保留最短路及绕开其单弧的替代路，并保留贪心预约。
empty = struct('ReadyNode', 0, 'ArrivalLayer', 0, 'PathEdges', []);
byRelay = cell(size(viable));
arcId = sparse(G.From, G.To, (1:numel(G.From))', G.NT, G.NT);
for relay = 1:numel(viable)
    choices = empty;
    for ready = viable{relay}
        nodes = shortestpath(uplinks, ready, terminal);
        primary = path_choice(nodes, arcId, G.n);
        routes = primary;
        if pathsPerLayer > 1
            alternatives = repmat(empty, 1, 0);
            for arc = primary.PathEdges(:)'
                withoutArc = rmedge(uplinks, G.From(arc), G.To(arc));
                nodes = shortestpath(withoutArc, ready, terminal);
                if ~isempty(nodes)
                    alternatives = include_choice(alternatives, path_choice(nodes, arcId, G.n));
                end
            end
            costs = arrayfun(@(route) sum(G.Cost(route.PathEdges)), alternatives);
            [~, ranked] = sort(costs);
            routes = [primary, alternatives(ranked(1:min(pathsPerLayer-1, numel(ranked))))];
        end
        choices = [choices, routes]; %#ok<AGROW>
    end
    if greedy.ReadyNode(relay) > 0
        original = struct('ReadyNode', greedy.ReadyNode(relay), ...
            'ArrivalLayer', greedy.ArrivalLayer(relay), 'PathEdges', greedy.PathEdges{relay}(:));
        choices = include_choice(choices, original);
    end
    byRelay{relay} = choices;
end
end

function choice = path_choice(nodes, arcId, n)
%PATH_CHOICE 移除逻辑汇点，提取物理时空弧及首次到云层。
nodes = nodes(1:end-1);
path = full(arcId(sub2ind(size(arcId), nodes(1:end-1), nodes(2:end))));
choice = struct('ReadyNode', nodes(1), 'ArrivalLayer', ceil(nodes(end) / n), ...
    'PathEdges', path(:));
end

function choices = include_choice(choices, option)
%INCLUDE_CHOICE 路径与收集口均一致时去重。
present = arrayfun(@(item) item.ReadyNode == option.ReadyNode && ...
    isequal(item.PathEdges, option.PathEdges), choices);
if ~any(present)
    choices(end+1) = option;
end
end

function count = access_count(G, clients, capacity, outlets, clientLimit)
%ACCESS_COUNT 计算该预约或放宽状态下能抵达收集口的最大客户端数。
source = G.NT + 1;
sink = G.NT + 2;
outlets = unique(outlets(outlets > 0));
arcs = capacity > 0;
network = digraph([G.From(arcs); repmat(source, numel(clients), 1); outlets(:)], ...
    [G.To(arcs); clients(:); repmat(sink, numel(outlets), 1)], ...
    [capacity(arcs); ones(numel(clients), 1); repmat(numel(clients), numel(outlets), 1)], sink);
count = min(clientLimit, maxflow(network, source, sink));
end
