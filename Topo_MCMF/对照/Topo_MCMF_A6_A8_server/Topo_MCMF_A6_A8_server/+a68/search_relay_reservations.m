function [bestPlan, stats] = search_relay_reservations(G, clients, relays, cloud, clientLimit, greedy, options)
%SEARCH_RELAY_RESERVATIONS 以人数为首要目标，可选按预约最晚到云层破同分。
% 非空组在接入求解后才确定，不能用预约时间给实际到云时间作最优性证明。
timeAware = options.BeamTimeAware;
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
upper = a68.relay_access_count(G, clients, G.Cap, [viable{:}], clientLimit, 0);
bestPlan = greedy;
best = a68.relay_access_count(G, clients, greedy.Residual, greedy.ReadyNode, clientLimit, 0);
bestLayer = max([0 greedy.ArrivalLayer]);
stats = struct('GreedyClients',best,'WinningClients',best,'UpperBound',upper, ...
    'OptimalCertified',best==upper,'MaxFlowCalls',2,'BeamTruncated',false, ...
    'UplinkCandidates',0,'GreedyMaxLayer',bestLayer,'TimePrunes',0, ...
    'TieImprovements',0,'ContinuedAtBound',false);
assert(best <= upper,'贪心人数超过全局上界。');
if upper == 0 || (best == upper && (~timeAware || bestLayer == 1))
    return;
end
stats.ContinuedAtBound = best == upper;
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
    scores = zeros(numel(successors), 3 + double(timeAware));
    count = 0;
    for state = beam
        for choice = choices
            path = choice.PathEdges;
            if any(state.Plan.Residual(path) < 1)
                continue;
            end
            if timeAware
                reservedMaxLayer = max([state.Plan.ArrivalLayer, choice.ArrivalLayer]);
            end
            % 已达全局人数上界时，任何分支均无法增员，可以先按时间剪枝。
            if timeAware && best == upper && reservedMaxLayer >= bestLayer
                stats.TimePrunes = stats.TimePrunes + 1;
                continue;
            end
            next = state;
            next.Plan.ReadyNode(relay) = choice.ReadyNode;
            next.Plan.ArrivalLayer(relay) = choice.ArrivalLayer;
            next.Plan.PathEdges{relay} = path;
            next.Plan.Residual(path) = next.Plan.Residual(path) - 1;
            bound = a68.relay_access_count(G, clients, next.Plan.Residual, ...
                [next.Plan.ReadyNode, future], clientLimit, 0);
            stats.MaxFlowCalls = stats.MaxFlowCalls + 1;
            if bound < best || (~timeAware && bound == best)
                continue;
            end
            % 后续只能追加预约，已选路径的最晚预约层不会降低。
            if timeAware && bound == best && reservedMaxLayer >= bestLayer
                stats.TimePrunes = stats.TimePrunes + 1;
                continue;
            end
            if depth == numRelays
                stats.TieImprovements = stats.TieImprovements + (bound == best);
                best = bound;
                bestPlan = next.Plan;
                if timeAware, bestLayer = reservedMaxLayer; end
                if best == upper && (~timeAware || bestLayer == 1)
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
            if timeAware
                scores(count,:) = [bound, nnz(next.Covered), -reservedMaxLayer, -next.Cost];
            else
                scores(count,:) = [bound, nnz(next.Covered), -next.Cost];
            end
        end
        if best == upper && (~timeAware || bestLayer == 1)
            break;
        end
    end
    if depth == numRelays || count == 0
        break;
    end
    [~, ranked] = sortrows(scores(1:count,:), -(1:size(scores,2)));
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
