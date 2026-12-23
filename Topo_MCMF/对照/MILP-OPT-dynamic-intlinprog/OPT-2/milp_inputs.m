function [s,cap] = milp_inputs(name)
%MILP_INPUTS 校验归档形状、参数和固定基线，分离大矩阵便于按批并行。
path = fullfile(fileparts(mfilename('fullpath')),'inputs',[char(name) '.mat']);
a = load(path);
cap = a.link_capacity;
n = a.num_of_nodes;
assert(strcmp(a.TopoOption,name) && a.num_layers==8 && a.duration==200 && a.num_wave==5);
assert(a.base_round_time==100 && a.transport_time_per_layer==16 && a.agg_time_per_clients==2);
assert(isequal(a.total_util,(1:8)/10) && isequal(a.topology_seed_matrix,repmat((20260711:20261710)',1,8)));
assert(isequal(size(a.time_axis),[10 1000 8]) && all(diff(a.time_axis,1,1)>=0,'all'));
assert(issorted(a.link_indices,'strictascend') && all(ismember(a.link_indices,1:n^2)));
assert(isequal(size(cap),[numel(a.link_indices) 8 1000 8]) && isa(cap,'uint8') && max(cap(:))<=5);
nodes = [a.EdgeSet(:);a.Cloud];
assert(all(ismember(nodes,1:n)) && numel(unique(nodes))==numel(nodes));
adj=zeros(n);adj(a.link_indices)=1;
hop=distances(digraph(adj),a.Cloud);
assert(isequal(a.EdgeSet,union(a.FixedSet,find(hop>=1 & hop<=4))),'候选池与物理拓扑不一致。');
a.Budget=milp_budget();
assert(all(a.V2.NewCount<=2,'all') && all(a.FixedOpt.Served<=a.UpperAll,'all'));
for key = {'TwoStage','A5','V2','DynamicTwo','FixedOpt'}
    v = a.(key{1});
    assert(isequal(size(v.Served),[1000 8]) && all(v.Served(:)>=0 & v.Served(:)<n));
    assert(isequal(v.Transport,100+16*v.Last) && all((v.Served(:)==0)==(v.Last(:)==0)));
end
s = rmfield(a,'link_capacity');
end
