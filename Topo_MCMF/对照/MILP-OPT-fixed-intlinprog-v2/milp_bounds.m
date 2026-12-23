function [upper,canReturn] = milp_bounds(s,k)
%MILP_BOUNDS 用放宽的接入最大流计算各截止片人数上界，独立于两种基线。
% 删除代表流，不再占用容量。允许每个能按时回云的边缘端口分别收集。
% 原调度的接入部分在这张图上仍可行，因此最大流只会高估可交付人数。
T = s.num_layers;
N = s.num_of_nodes*T;
M = numel(k.clients);
src = N+1;
sink = N+2;
% 反向传播同片多跳和跨片等待的可达性，直至不动点。云节点是终点。
adj = sparse(k.from,k.to,1,N,N);
upper = zeros(T,1);
canReturn = false(N,1);
for d=1:T
    canReturn(k.cloud(d)) = true;
    while true
        next = canReturn | (adj*double(canReturn)>0);
        if isequal(next,canReturn), break; end
        canReturn = next;
    end
    ports = k.ready(canReturn(k.ready));
    if isempty(ports), continue; end
    % 一旦全员可达，后续上界也为全员，仍更新可达性供完整模型使用。
    if d>1 && upper(d-1)==M
        upper(d) = M;
        continue
    end
    active = k.to<=d*s.num_of_nodes;
    graph = digraph([repmat(src,M,1);k.from(active);ports],...
        [k.clients;k.to(active);repmat(sink,numel(ports),1)],...
        [ones(M,1);k.cap(active);M*ones(numel(ports),1)],sink);
    upper(d) = maxflow(graph,src,sink);
end
assert(all(diff(upper)>=0) && upper(end)<=M && all(upper==round(upper)),'人数上界异常。');
end
