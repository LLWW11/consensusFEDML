function out = replay_fixed_relay_maxflow(B, clients, relays, cloud, plan)
%REPLAY_FIXED_RELAY_MAXFLOW 给定历史上云路径和分组配额，只用一次最大流重放。
%   plan.Counts 与候选边缘一一对应。plan.UplinkNodes 保存时空节点路径，
%   路径首点是收集截止层的边缘，末点是首次到达的云。旧调度存在可行的
%   客户端接入流时，最大流恰好达到各组配额之和。

n = size(B, 1);
L = size(B, 3);
clients = clients(:);
relays = relays(:);
quota = plan.Counts(:);
M = numel(clients);
validateattributes(B, {'numeric'}, {'real','finite','nonnegative','integer'});
validateattributes(quota, {'numeric'}, {'real','finite','nonnegative','integer','numel',numel(relays)});
assert(size(B, 2) == n && isscalar(cloud) && ismember(cloud, 1:n));
assert(sum(quota) <= M && iscell(plan.UplinkNodes) && numel(plan.UplinkNodes) == numel(relays));
assert(all(ismember([clients; relays], 1:n)) && ~ismember(cloud, [clients; relays]));
assert(numel(unique(clients)) == M && numel(unique(relays)) == numel(relays));

% 两阶段共用物理容量。只预扣历史上成功聚合组的一股上云流量。
G = te_graph(B, n, L, 1, 1, M + numel(relays), 0);
edgeIndex = sparse(G.From, G.To, (1:numel(G.From))', G.NT, G.NT);
reserved = zeros(numel(G.From), 1);
used = find(quota > 0);
starts = zeros(numel(used), 1);
for k = 1:numel(used)
    relay = used(k);
    path = plan.UplinkNodes{relay};
    validateattributes(path, {'numeric'}, {'vector','integer','>=',1,'<=',G.NT});
    physical = mod(path-1, n)+1;
    assert(numel(path) >= 2 && physical(1) == relays(relay) && ...
        physical(end) == cloud && ~ismember(cloud, physical(1:end-1)), ...
        'MetroMCMF:ReplayPath', '参考路径必须从所属边缘出发并在首次到达云时结束。');
    edges = full(edgeIndex(sub2ind([G.NT G.NT], path(1:end-1), path(2:end))));
    assert(all(edges > 0), 'MetroMCMF:ReplayPath', '参考路径包含网络中不存在的弧。');
    reserved = reserved + accumarray(edges(:), 1, size(reserved));
    starts(k) = path(1);
end
remaining = G.Cap - reserved;
assert(all(remaining >= 0), 'MetroMCMF:ReplayCapacity', '参考上云流超出当轮物理容量。');

source = G.NT + 1;
sink = source + 1;
network = digraph([G.From; repmat(source, M, 1); starts], ...
    [G.To; clients; repmat(sink, numel(used), 1)], ...
    [remaining; ones(M, 1); quota(used)], sink);
[served, routed] = maxflow(network, source, sink);

% 各组出口的流量由求解结果读取，未满足的配额明确保留为缺口。
counts = zeros(size(relays));
for k = 1:numel(used)
    index = findedge(routed, starts(k), sink);
    if index > 0, counts(used(k)) = routed.Edges.Weight(index); end
end
assert(sum(counts) == served, 'MetroMCMF:ReplayCount', '分组流与源端最大流不一致。');
out = struct('Served', served, 'Expected', sum(quota), 'Counts', counts', ...
    'ExactMatch', served == sum(quota), 'MaxFlowCalls', 1, 'UplinkFlow', reserved);
end
