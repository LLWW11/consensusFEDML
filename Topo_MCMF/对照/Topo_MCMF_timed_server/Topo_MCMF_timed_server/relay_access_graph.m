function [from, to, cap, source, sink, outlets] = relay_access_graph(G, clients, capacity, ready, minGroups)
%RELAY_ACCESS_GRAPH 构造预约搜索与最终接入共用的网络，保留物理弧编号。
%   每个客户端只注入一股。要求全员交付且至少有 minGroups 个非空组时，
%   每个收集口最多有一股直接入汇，所有额外流量共用 M-minGroups 的额度。

M = numel(clients);
Q = numel(ready);
source = G.NT + 1;
sink = source + 1;
outlets = numel(G.From) + M + (1:Q);
from = [G.From; repmat(source, M, 1); ready(:)];
to = [G.To; clients(:); repmat(sink, Q, 1)];
cap = [capacity; ones(M, 1); repmat(M, Q, 1)];
if minGroups > 0
    overflow = sink + 1;
    cap(outlets) = 1;
    from = [from; ready(:); overflow];
    to = [to; repmat(overflow, Q, 1); sink];
    cap = [cap; repmat(M, Q, 1); M - minGroups];
end
end
