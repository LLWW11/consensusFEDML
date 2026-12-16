function [group_num, client_num, max_layer, actual_c2e_map] = ref_copy(TSML_BdwMat, ClientSet, EdgeSet, Cloud, num_of_nodes, num_layers)
% Verbatim copy of Topo_opt/HFL_SnF_v5.m with fprintf probes added.
% Topo_opt is not modified; this file only exists to expose intermediates.
w_srcEdge = 1; w_dstEdge = inf; Cost_of_TemporalLinks = inf;
AuxTopo = tsmlg2adj(TSML_BdwMat, num_of_nodes, num_layers, Cost_of_TemporalLinks);
group_num = 0; client_num = zeros(1, length(EdgeSet)); max_layer = 0;
actual_c2e_map = cell(1, length(EdgeSet));
for i = 1:length(EdgeSet), actual_c2e_map{1,i} = []; end
G = digraph(AuxTopo);
[G_vC2E] = add_vnode_vedge_v2(G, ClientSet, EdgeSet, num_of_nodes, num_layers, w_srcEdge, w_dstEdge);
virtual_src_id = num_of_nodes.*num_layers + 1;
virtual_dst_id = virtual_src_id + 1;
[mf_vC2E, GF_vC2E] = maxflow(G_vC2E, virtual_src_id, virtual_dst_id);
num_aggregated_clients = mf_vC2E;
fprintf('[P1] mf=%d\n', mf_vC2E);
if num_aggregated_clients == 0, group_num_HFLSnF = group_num; return; end
[c2emap] = C2E_Mapping_v4(ClientSet, EdgeSet, GF_vC2E, virtual_dst_id, num_of_nodes, num_layers);

GF2 = GF_vC2E;
GF2 = rmnode(GF2, virtual_dst_id);
GF2 = rmnode(GF2, virtual_src_id);
A_usedBW = full(adjacency(GF2, 'weighted'));
A_PostEdge = AuxTopo - A_usedBW;
G_PostEdge = digraph(A_PostEdge);

[x, ~] = find(GF_vC2E.Edges.EndNodes == virtual_dst_id);
Edge_list = GF_vC2E.Edges.EndNodes(x, 1);
Weight_list = GF_vC2E.Edges.Weight(x);
Weight_list = Weight_list';
Edge_list = Edge_list';
fprintf('[P1] Edge_list=%s\n', mat2str(Edge_list));
fprintf('[P1] Weight_list=%s\n', mat2str(Weight_list));
actual_AggEdge_list = (mod(Edge_list, num_of_nodes) == 0).*num_of_nodes + mod(Edge_list, num_of_nodes);
actual_AggEdge = unique(actual_AggEdge_list);
priority_AggEdge_list = cell(1, length(actual_AggEdge));
priority_AggEdge_num = zeros(1, length(actual_AggEdge));
for i = 1:length(actual_AggEdge)
    indx = find(actual_AggEdge_list == actual_AggEdge(i));
    priority_AggEdge_list{1,i} = sort(Edge_list(indx), 'descend');
    priority_AggEdge_num(i) = length(priority_AggEdge_list{1,i});
end
fprintf('[P1] aggEdge=%s pnum=%s\n', mat2str(actual_AggEdge), mat2str(priority_AggEdge_num));
Current_edge_indx = ones(1, length(actual_AggEdge));
Current_edge = zeros(1, length(actual_AggEdge));
for i = 1:max(priority_AggEdge_num)
    for j = 1:length(actual_AggEdge), Current_edge(j) = priority_AggEdge_list{1,j}(Current_edge_indx(j)); end
    [G_vE2C] = add_vnode_vedge_cloud(G_PostEdge, Current_edge, Cloud, num_of_nodes, num_layers, w_srcEdge, w_dstEdge);
    virtual_src_id = num_of_nodes.*num_layers + 1;
    virtual_dst_id = virtual_src_id + 1;
    [mf_vE2C, GF_vE2C] = maxflow(G_vE2C, virtual_src_id, virtual_dst_id);
    if mf_vE2C > 0
        [x, ~] = find(GF_vE2C.Edges.EndNodes == virtual_src_id);
        SuccEdge_list = GF_vE2C.Edges.EndNodes(x, 2)';
        actual_SuccEdge_list = (mod(SuccEdge_list, num_of_nodes) == 0).*num_of_nodes + mod(SuccEdge_list, num_of_nodes);
        fprintf('[P2] it=%d cur=%s mf=%d succ=%s\n', i, mat2str(Current_edge), mf_vE2C, mat2str(actual_SuccEdge_list));
        if length(actual_SuccEdge_list) == length(actual_AggEdge), fprintf('[P2] BREAK at it=%d\n', i); break; end
    else
        actual_SuccEdge_list = [];
        fprintf('[P2] it=%d cur=%s mf=0\n', i, mat2str(Current_edge));
    end
    fail_indx = find((ismember(actual_AggEdge, actual_SuccEdge_list)) == 0);
    Current_edge_indx(fail_indx) = Current_edge_indx(fail_indx) + 1;
    for k = 1:length(Current_edge_indx)
        if Current_edge_indx(k) > priority_AggEdge_num(k), Current_edge_indx(k) = priority_AggEdge_num(k); end
    end
end
num_aggregated_edges = mf_vE2C;
if num_aggregated_edges == 0, group_num_HFLSnF = group_num; return; end
[x, ~] = find(GF_vE2C.Edges.EndNodes == virtual_src_id);
AggEdge_list = GF_vE2C.Edges.EndNodes(x, 2)';
fprintf('[P2] AggEdge_list=%s\n', mat2str(AggEdge_list));
actual_AggEdge_list = (mod(AggEdge_list, num_of_nodes) == 0).*num_of_nodes + mod(AggEdge_list, num_of_nodes);
AggEdge = unique(actual_AggEdge_list);
fprintf('[P2] actualAggEdge_list=%s  AggEdge=%s\n', mat2str(actual_AggEdge_list), mat2str(AggEdge));
for i = 1:length(AggEdge)
    EdgeNode = AggEdge(i);
    x = find(actual_AggEdge_list == EdgeNode);
    actual_clients = sum(Weight_list(x));
    x2 = find(EdgeSet == EdgeNode);
    client_num(x2) = actual_clients;
    fprintf('[SUM] node%d x=%s Weight_list(x)=%s -> %d\n', EdgeNode, mat2str(x), mat2str(Weight_list(x)), actual_clients);
end
group_num = length(AggEdge);
[x] = find(GF_vE2C.Edges.EndNodes(:, 2) == virtual_dst_id);
nodes_list = GF_vE2C.Edges.EndNodes(x, 1);
actual_AggLayer_list = floor((nodes_list - 1)./num_of_nodes) + 1;
max_layer = max(actual_AggLayer_list);
fprintf('[P2] uploadNodes=%s layers=%s maxLayer=%d\n', mat2str(nodes_list'), mat2str(actual_AggLayer_list'), max_layer);
group_num_HFLSnF = group_num;
end
