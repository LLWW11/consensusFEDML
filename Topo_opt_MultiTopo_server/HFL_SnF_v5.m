function [group_num_HFLSnF, client_num_HFLSnF, max_layer, actual_c2e_map] = HFL_SnF_v5(TSML_BdwMat, ClientSet, EdgeSet, Cloud,...
    num_of_nodes, num_layers)
%HFL_SNF_V5 先求客户端接入最大流，再在剩余容量图上求边缘回云最大流。

% =========Phase 1: client to edge=========
w_srcEdge = 1;
w_dstEdge = inf;
Cost_of_TemporalLinks = inf;
%
AuxTopo = tsmlg2adj(TSML_BdwMat, num_of_nodes, num_layers, Cost_of_TemporalLinks);


group_num = 0;
client_num = zeros(1, length(EdgeSet));
% 保留所有固定边缘的位置，末尾边缘未回云时人数也应显式为零。
client_num_HFLSnF = client_num;
max_layer = 0;
actual_c2e_map = cell(1,length(EdgeSet));
for i=1:length(EdgeSet)
    actual_c2e_map{1,i}=[];
end

G = digraph(AuxTopo);

[G_vC2E] =  add_vnode_vedge_v2(G, ClientSet, EdgeSet, ...
    num_of_nodes, num_layers, w_srcEdge, w_dstEdge);
% figure(2)
% plot(G_vC2E,'EdgeLabel',G_vC2E.Edges.Weight,'Layout','layered')

virtual_src_id = num_of_nodes.*num_layers+1;
virtual_dst_id = virtual_src_id+1;
% use max net alg to find the client-edge paths
[mf_vC2E,GF_vC2E] = maxflow(G_vC2E,virtual_src_id,virtual_dst_id);

num_aggregated_clients = mf_vC2E;

if num_aggregated_clients == 0
    group_num_HFLSnF = group_num;
    client_num_HFLSnF = client_num;
    return;
end

% identify client-edge mapping
[c2emap] = C2E_Mapping_v4(ClientSet, EdgeSet, GF_vC2E, virtual_dst_id, num_of_nodes, num_layers);

client_tmp=sum(cellfun(@length, c2emap));
% client_tmp=0;
% for k=1:length(EdgeSet)
%     client_tmp(k) = length(c2emap{1,k});
% end
if sum(client_tmp)~=(num_aggregated_clients)
    error('client_tmp~=num_aggregated_clients!')
end


%%
% =========Phase 2: edge to cloud=========
% remove the virtual src and the virtual dst
GF2 = GF_vC2E;
GF2 = rmnode(GF2,virtual_dst_id);
GF2 = rmnode(GF2,virtual_src_id);
A_usedBW = full(adjacency(GF2,'weighted'));% only available in Matlab2022
% remove the bandwidth used by the client-edge communications from AuxTopo
A_PostEdge = AuxTopo - A_usedBW;
G_PostEdge = digraph(A_PostEdge);
% figure(4)
% plot(G_PostEdge,'EdgeLabel',G_PostEdge.Edges.Weight,'Layout','layered')

% find used edge nodes
[x,~] = find(GF_vC2E.Edges.EndNodes == virtual_dst_id);

Edge_list = GF_vC2E.Edges.EndNodes(x,1);
Weight_list = GF_vC2E.Edges.Weight(x);
Weight_list = Weight_list';
Edge_list = Edge_list';
% create a priority connecting list for each edge, edges on bottommost
% layers are first to be connected
actual_AggEdge_list = (mod(Edge_list,num_of_nodes)==0).*num_of_nodes + mod(Edge_list,num_of_nodes);
actual_AggEdge = unique(actual_AggEdge_list);
priority_AggEdge_list = cell(1,length(actual_AggEdge));
priority_AggEdge_num = zeros(1,length(actual_AggEdge));
for i=1:length(actual_AggEdge)
    indx = find(actual_AggEdge_list == actual_AggEdge(i));
    priority_AggEdge_list{1,i} = sort(Edge_list(indx),'descend');
    priority_AggEdge_num(i) = length(priority_AggEdge_list{1,i});
end
Current_edge_indx = ones(1,length(actual_AggEdge));
Current_edge = zeros(1,length(actual_AggEdge));
for i=1:max(priority_AggEdge_num)
    for j = 1:length(actual_AggEdge)
        Current_edge(j) = priority_AggEdge_list{1,j}(Current_edge_indx(j));
    end
    
    [G_vE2C] =  add_vnode_vedge_cloud(G_PostEdge, Current_edge, Cloud,...
        num_of_nodes, num_layers, w_srcEdge, w_dstEdge);
    % figure(5)
    % plot(G_vE2C,'EdgeLabel',G_vE2C.Edges.Weight,'Layout','layered')
    % [G_vNodeEdge] =  add_vnode_vedge_cloud(G, EdgeSet, Cloud,...
    %     num_of_nodes, num_layers, w_srcEdge, w_dstEdge);
    % figure(2)
    % plot(G_vNodeEdge,'EdgeLabel',G_vNodeEdge.Edges.Weight,'Layout','layered')
    %
    virtual_src_id = num_of_nodes.*num_layers+1;
    virtual_dst_id = virtual_src_id+1;
    % use max net alg to find the edge-cloud paths
    [mf_vE2C,GF_vE2C] = maxflow(G_vE2C,virtual_src_id,virtual_dst_id);
    
    if mf_vE2C>0
        [x,~] = find(GF_vE2C.Edges.EndNodes == virtual_src_id);
        SuccEdge_list = GF_vE2C.Edges.EndNodes(x,2)';
        actual_SuccEdge_list = (mod(SuccEdge_list,num_of_nodes)==0).*num_of_nodes + mod(SuccEdge_list,num_of_nodes);
        if length(actual_SuccEdge_list) > length(unique(actual_SuccEdge_list))
            error('length(actual_SuccEdge_list) > length(unique(actual_SuccEdge_list))');
        end
        if length(actual_SuccEdge_list) == length(actual_AggEdge)
            break;
        end
    else
        actual_SuccEdge_list = [];
    end
    fail_indx = find((ismember(actual_AggEdge,actual_SuccEdge_list)) == 0);
    Current_edge_indx(fail_indx) = Current_edge_indx(fail_indx)+1;
    for k=1:length(Current_edge_indx)
        if Current_edge_indx(k) > priority_AggEdge_num(k)
            Current_edge_indx(k) = priority_AggEdge_num(k);
        end
    end
end
% figure(6)
% plot(GF_vE2C,'EdgeLabel',GF_vE2C.Edges.Weight,'Layout','layered')
num_aggregated_edges = mf_vE2C;

if num_aggregated_edges == 0
    group_num_HFLSnF = group_num;
    client_num_HFLSnF = client_num;
    return;
end


%%
% find aggregated edge nodes by finding how many edges are connected to
% virtual src
[x,~] = find(GF_vE2C.Edges.EndNodes == virtual_src_id);
AggEdge_list = GF_vE2C.Edges.EndNodes(x,2)';% AggEdge_list should be equal to Current_edge?

% actual_AggEdge_list = mod(AggEdge_list,num_of_nodes);
actual_AggEdge_list = (mod(AggEdge_list,num_of_nodes)==0).*num_of_nodes + mod(AggEdge_list,num_of_nodes);
actual_AggEdge_layer_list= ((AggEdge_list - mod(AggEdge_list,num_of_nodes))./num_of_nodes +1).*...
    (mod(AggEdge_list,num_of_nodes)~=0) + (mod(AggEdge_list,num_of_nodes)==0).*AggEdge_list./num_of_nodes;


% remove the same nodes in different layers
AggEdge = unique(actual_AggEdge_list);


% actual_client_list = zeros(1,length(AggEdge));
for i=1:length(AggEdge)
    EdgeNode = AggEdge(i);
    x = find(actual_AggEdge_list == EdgeNode);
    actual_clients = sum(Weight_list(x));
    x2 = find(EdgeSet == EdgeNode);
    client_num(x2)= actual_clients;
end
group_num = length(AggEdge);
if length(client_num) < length(EdgeSet)
    disp('1');
end
% client_num = actual_client_list;

if num_aggregated_clients < sum(client_num)
    error('num_aggregated_clients ~= client_num');
end
if num_aggregated_edges < group_num
    error('num_aggregated_edges < group_num');
end

group_num_HFLSnF = group_num;
% client_num_HFLSnF = client_num;

% find the max aggregated layer
[x] = find(GF_vE2C.Edges.EndNodes(:,2) == virtual_dst_id);
nodes_list = GF_vE2C.Edges.EndNodes(x,1);
% actual_AggLayer_list=(nodes_list - mod(nodes_list,num_of_nodes))./num_of_nodes + 1;
actual_AggLayer_list= ((nodes_list - mod(nodes_list,num_of_nodes))./num_of_nodes +1).*...
    (mod(nodes_list,num_of_nodes)~=0) + (mod(nodes_list,num_of_nodes)==0).*nodes_list./num_of_nodes;
max_layer = max(actual_AggLayer_list);

% identify the actual client-edge mapping
for i=1:length(AggEdge)
    EdgeNode = AggEdge(i);
    x = find(EdgeSet == EdgeNode);
    x1 = find(actual_AggEdge_list == EdgeNode);
    max_layer_AggEdge = max(actual_AggEdge_layer_list(x1));
    for j=1:max_layer_AggEdge
        actual_c2e_map{1,x} = [actual_c2e_map{1,x},c2emap{j,x}];
    end
    client_num_HFLSnF(x)= length(actual_c2e_map{1,x});
    %     if client_num(x) ~= length(actual_c2e_map{1,x})
    %         error('client_num(x) ~= length(actual_c2e_map{1,x}) !!!')
    %     end
    
end
