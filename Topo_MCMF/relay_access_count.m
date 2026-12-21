function [count,sourceSide] = relay_access_count(G, clients, capacity, outlets, clientLimit, minGroups)
%RELAY_ACCESS_COUNT 用普通最大流检验指定收集口的接入人数上界。
%   部分预约允许同一边缘在多个时隙接收，完整预约每个边缘仅有一个出口。
%   仅在动态选边请求第二个输出时，取得放宽网络最小割源侧的时空节点。
outlets = unique(outlets(outlets > 0));
[from, to, cap, source, sink] = relay_access_graph(G, clients, capacity, outlets, minGroups);
arcs = cap > 0;
network = digraph(from(arcs), to(arcs), cap(arcs), max([sink; from]));
if nargout>1
    [value,~,cs,~] = maxflow(network,source,sink);
    sourceSide = false(G.NT,1);
    sourceSide(cs(cs<=G.NT)) = true;
    count = min(clientLimit,value);
else
    count = min(clientLimit, maxflow(network, source, sink));
end
end
