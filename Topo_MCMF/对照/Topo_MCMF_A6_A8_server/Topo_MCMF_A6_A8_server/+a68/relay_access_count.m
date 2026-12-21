function count = relay_access_count(G, clients, capacity, outlets, clientLimit, minGroups)
%RELAY_ACCESS_COUNT 用普通最大流检验指定收集口的接入人数上界。
%   部分预约允许同一边缘在多个时隙接收，完整预约每个边缘仅有一个出口。
outlets = unique(outlets(outlets > 0));
[from, to, cap, source, sink] = a68.relay_access_graph(G, clients, capacity, outlets, minGroups);
arcs = cap > 0;
network = digraph(from(arcs), to(arcs), cap(arcs), max([sink; from]));
count = min(clientLimit, maxflow(network, source, sink));
end
