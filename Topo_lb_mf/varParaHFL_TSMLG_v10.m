function [group_num_HFLSnF, client_num_HFLSnF, max_layer, actual_c2e_map, DynEdgeSet,...
     client_num_FLnoSnF, max_layer_FLnoSnF, c2cmap_FLnoSnF, client_num_FLSnF, max_layer_FLSnF, c2cmap_FLSnF,...
     group_num_HFLnoSnF, client_num_HFLnoSnF, max_layer_HFLnoSnF, actual_c2e_map_HFLnoSnF] = varParaHFL_TSMLG_v10(TopoOption, ...
    num_layers, num_of_nodes, num_wave, util, EdgeSet_fixed, Cloud, mean_time_interval, duration, options )

if nargin<10, options=struct(); end
Cost_of_TemporalLinks = inf;
% TopoOption = '6node';
% num_layers = 2;
% num_of_nodes = 6;
% num_wave = 5;
% util = 0.8;
MinHop=1; 
MaxHop=4;
TargetHop=2;

percent = 1- util;
% Cost_of_TemporalLinks = inf;

[TSML_BdwMat_orig, adj_mat, num_of_nodes] = gen_random_tsmlg_v3(TopoOption,num_of_nodes, num_layers, num_wave, percent);
% Cloud node cannot be a client or edge node
% The other nodes can be a client and an edge node simultaneously
ClientSet = 1:num_of_nodes;
x=find(ClientSet == Cloud);
ClientSet(x) = [];

[time]= gen_tsmlg_time_axis_v1(num_layers, mean_time_interval); %exprnd(mean_time_interval),time(1)=1;

total_TSML_BdwMat = zeros (num_of_nodes,num_of_nodes,num_layers);
deadline=time(end) - time(1);
while  ~all(TSML_BdwMat_orig(:) == 0)
        tmp_TSML_BdwMat_orig = double(TSML_BdwMat_orig >= 1);
        [TSML_IdleTime] = UpdataIdleTime_v3(tmp_TSML_BdwMat_orig, time, num_of_nodes, deadline, num_layers);
        AuxTSML = TSML_IdleTime>=duration;

        %[AuxTopo] = tsmlg2adj(AuxTSML, num_of_nodes, num_layers, Cost_of_TemporalLinks);
        TSML_BdwMat = double(AuxTSML);
        total_TSML_BdwMat = total_TSML_BdwMat + TSML_BdwMat;
        TSML_BdwMat_orig = TSML_BdwMat_orig - tmp_TSML_BdwMat_orig;
end




%%
% =========Phase 0: Baselines =========
% Baseline 1: FL without SnF
num_layers_FLnoSnF=1;
Cost_of_TemporalLinks1=0;
[client_num_FLnoSnF, max_layer_FLnoSnF, c2cmap_FLnoSnF] = CommonFL_v3(total_TSML_BdwMat, ...
    num_layers_FLnoSnF, num_of_nodes, Cost_of_TemporalLinks1, util, Cloud);

% Baseline 2: FL with SnF
num_layers_FLSnF=num_layers;
Cost_of_TemporalLinks2=Cost_of_TemporalLinks;
[client_num_FLSnF, max_layer_FLSnF, c2cmap_FLSnF] = CommonFL_v3(total_TSML_BdwMat, ...
    num_layers_FLSnF, num_of_nodes, Cost_of_TemporalLinks2, util, Cloud);

% Baseline 3: HFL without SnF fixed EdgeSet
num_layers_HFLnoSnF = 1;
[group_num_HFLnoSnF_fix, client_num_HFLnoSnF_fix, ...
    max_layer_HFLnoSnF_fix, actual_c2e_map_HFLnoSnF] = evaluate_unified(total_TSML_BdwMat, ClientSet, EdgeSet_fixed, Cloud,...
    num_of_nodes, num_layers_HFLnoSnF, options);

% Baseline 4: HFL without SnF with Los Dyn Edge Election
num_layers_HFLnoSnF_los = 1;
[OptimEdgeSet,~] = LocalSearch_EdgeSet_v4(total_TSML_BdwMat, adj_mat, Cloud, ClientSet,...
    num_of_nodes, num_layers_HFLnoSnF, MinHop, MaxHop, TargetHop, options);
[group_num_HFLnoSnF_los, client_num_HFLnoSnF_los, ...
    max_layer_HFLnoSnF_los, ~] = evaluate_unified(total_TSML_BdwMat, ClientSet, OptimEdgeSet, Cloud,...
    num_of_nodes, num_layers_HFLnoSnF_los, options);

% HFL-SnF with Los Dyn Edge Election
[OptimEdgeSet,~] = LocalSearch_EdgeSet_v4(total_TSML_BdwMat, adj_mat, Cloud, ClientSet,...
    num_of_nodes, num_layers, MinHop, MaxHop, TargetHop, options);
[group_num_HFLSnF_los, client_num_HFLSnF_los, ...
    max_layer_los, actual_c2e_map_los] = evaluate_unified(total_TSML_BdwMat, ClientSet, OptimEdgeSet, Cloud,...
    num_of_nodes, num_layers, options);
%
% % HFL-SnF with Los Dyn Edge Election
% [OptimEdgeSet1,~] = LocalSearch_EdgeSet_v2(TSML_BdwMat, adj_mat, Cloud, ClientSet,...
%     num_of_nodes, num_layers, MinHop, MaxHop, TargetHop, options);
% [group_num_HFLSnF_los1, client_num_HFLSnF_los1, ...
%     max_layer_los1, actual_c2e_map_los1] = HFL_SnF_v3(TSML_BdwMat, ClientSet, OptimEdgeSet1, Cloud,...
%     num_of_nodes, num_layers, options);
%
% % HFL-SnF with Multicast Tree Election (Policy 2)
% SelPolicy = 2;
% EdgeDynEnable = 1;
% FirstEdges = 5; 
% alpha = 0.5; beta=0.5;
% [group_num_HFLSnF_P2, client_num_HFLSnF_P2, ...
%     max_layer_P2, actual_c2e_map_P2, DynEdgeSet_P2] = HFL_SnF_v1(TSML_BdwMat, AuxTopo, ClientSet, EdgeSet_fixed, Cloud,...
%     num_of_nodes, num_layers, EdgeDynEnable, SelPolicy, FirstEdges, alpha, beta);
% 

% HFL-SnF with Fixed EdgeSet
[group_num_HFLSnF_fixed, client_num_HFLSnF_fixed, ...
    max_layer_fixed, actual_c2e_map_fixed] = evaluate_unified(total_TSML_BdwMat, ClientSet, EdgeSet_fixed, Cloud,...
    num_of_nodes, num_layers, options);

group_num_HFLnoSnF{1,1} = group_num_HFLnoSnF_los;
% group_num_HFLSnF{1,2} = group_num_HFLSnF_los1;
group_num_HFLnoSnF{1,3} = group_num_HFLnoSnF_fix;

client_num_HFLnoSnF{1,1} = client_num_HFLnoSnF_los;
% client_num_HFLSnF{1,2} = client_num_HFLSnF_los1;
client_num_HFLnoSnF{1,3} = client_num_HFLnoSnF_fix;

group_num_HFLSnF{1,1} = group_num_HFLSnF_los;
% group_num_HFLSnF{1,2} = group_num_HFLSnF_los1;
group_num_HFLSnF{1,3} = group_num_HFLSnF_fixed;
% group_num_HFLSnF{1,4} = group_num_HFLSnF_P4;
% group_num_HFLSnF{1,5} = group_num_HFLSnF_P5;

client_num_HFLSnF{1,1} = client_num_HFLSnF_los;
% client_num_HFLSnF{1,2} = client_num_HFLSnF_los1;
client_num_HFLSnF{1,3} = client_num_HFLSnF_fixed;
% client_num_HFLSnF{1,4} = client_num_HFLSnF_P4;
% client_num_HFLSnF{1,5} = client_num_HFLSnF_P5;

max_layer{1,1} = max_layer_los;
% max_layer{1,2} = max_layer_los1;
max_layer{1,3} = max_layer_fixed;
% max_layer{1,4} = max_layer_P4;

% max_layer{1,5} = max_layer_P5;
max_layer_HFLnoSnF{1,1} = max_layer_HFLnoSnF_los;
% max_layer{1,2} = max_layer_los1;
max_layer_HFLnoSnF{1,3} = max_layer_HFLnoSnF_fix;

actual_c2e_map{1,1} = actual_c2e_map_los;
% actual_c2e_map{1,2} = actual_c2e_map_los1;
actual_c2e_map{1,3} = actual_c2e_map_fixed;
% actual_c2e_map{1,4} = actual_c2e_map_P4;
% actual_c2e_map{1,5} = actual_c2e_map_P5;

DynEdgeSet{1,1} = [OptimEdgeSet Cloud]; % final entry is direct-cloud group
% DynEdgeSet{1,2} = OptimEdgeSet1;
DynEdgeSet{1,3} = [EdgeSet_fixed Cloud];
% DynEdgeSet{1,4} = DynEdgeSet_P4;
% DynEdgeSet{1,5} = DynEdgeSet_P5;



end

function [groups,counts,layer,map]=evaluate_unified(B,clients,edges,cloud,n,L,options)
% Experiment totals include the direct-cloud group in the final entry.
% Pure maxflow invalidity must not silently become a successful experiment.
[groups,counts,layer,map,d]=HFL_SnF_v5(B,clients,edges,cloud,n,L,options);
assert(d.Valid,'HFL:InvalidExperiment', ...
    'Pure maxflow produced invalid aggregation; inspect with compare_single_solve.');
counts=[counts numel(d.DirectClients)]; map=[map {d.DirectClients}];
groups=groups+double(~isempty(d.DirectClients));
end
