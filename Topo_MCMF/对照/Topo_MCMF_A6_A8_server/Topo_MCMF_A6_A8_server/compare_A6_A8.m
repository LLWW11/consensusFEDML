function [paired,runtime] = compare_A6_A8(newFile,baseline)
%COMPARE_A6_A8 本地逐轮对照。第二参数可指定旧消融 results.mat 或固定四臂计时 MAT。
%   默认从原项目相对位置查找。仅向新归档同目录写入两张对比表。
here = fileparts(mfilename('fullpath'));
if nargin<1 || isempty(newFile)
    newFile = fullfile(here,'Results','Metro','epoch1000','results.mat');
end
d = load(newFile,'s','snapshots');
s = d.s;
assert(isequal(s.ID,["A6","A7","A8"]) && ~s.MinimizeMaxLayer ...
    && isequal(s.GreedyTimeAware,logical([1 0 1])) && isequal(s.BeamTimeAware,logical([0 1 1])));
if nargin<2
    parent = fileparts(here);
    metro = fullfile(fileparts(parent),'Results','机制消融','Ablation','epoch1000','results.mat');
    if strcmp(s.Topology,'Metro') && isfile(metro)
        baseline = metro;
    else
        name = [s.Topology '_fixed_four_arms_util_L8_duration200_epoch1000_early_timed.mat'];
        baseline = fullfile(parent,'Topo_MCMF_timed_server','Topo_MCMF_timed_server', ...
            'Results','Topo_L8_Dura200_U_timed',['Topo_' s.Topology],name);
    end
end
history = struct();
if ~isempty(baseline) && isfile(baseline)
    old = load(baseline);
    if isfield(old,'snapshots')
        history = from_ablation(d,old);
    else
        history.A5 = from_timed(d,old);
    end
    fprintf('历史数据 %s\n',baseline);
end
for id = ["A4","A5"]
    if ~isfield(history,id), fprintf('缺少 %s，跳过相关比较。\n',id); end
end
% 两批真实耗时分开报告，绝不将旧归档的聚合时间计入传输时间。
[~,paired,runtime] = a68.summarize(s,d.snapshots,fileparts(newFile),history);
fprintf('历史和本批的服务器环境可能不同，实际求解秒数按批次分别展示。\n');
end

function history = from_ablation(d,old)
%FROM_ABLATION 校验消融配置、快照种子与全部时间轴，允许小样本匹配历史子集。
s = d.s; b = old.s;
assert(strcmp(b.Name,'Ablation'),'需要机制消融归档。');
for f = ["Topology","NumNodes","EdgeSet","Cloud","TraceLayers","NumLayers","NumWaves", ...
        "MeanInterval","ModelDuration","BaseRoundTime","LayerTime","BaseSeed","AggregationTimePerModel"]
    assert(isequal(b.(f),s.(f)),'A68:BaselineMismatch','历史参数 %s 不匹配。',f);
end
[rows,cols] = matching_indices(s,b.Seeds,b.Util);
r = vertcat(d.snapshots{:});
matched = old.snapshots(rows,cols);
ref = vertcat(matched{:});
assert(isequal([ref.Seed],[r.Seed]) && isequal([ref.Util],[r.Util]) && ...
    isequal({ref.Time},{r.Time}),'A68:BaselineMismatch','消融快照种子、利用率或时间轴不匹配。');
history = struct();
for id = ["A4","A5"]
    k = find(string(b.ID)==id);
    if isempty(k), continue; end
    assert(isscalar(k) && b.Width(k)==s.BeamWidth && b.Paths(k)==s.PathsPerLayer ...
        && b.Early(k)==(id=="A5"),'A68:BaselineMismatch','历史搜索参数不匹配。');
    items = cell(numel(ref),1);
    for i=1:numel(ref)
        m = ref(i).Metrics(k);
        items{i} = record(s,m.ClientMap,m.Served,m.GroupCount,m.MaxLayer,m.TransportTime,m.SolverRuntime);
    end
    history.(id) = vertcat(items{:});
end
end

function a = from_timed(d,b)
%FROM_TIMED 只读取同拓扑、同配置的固定多层 HFLSnF，作为历史 A5。
s = d.s;
opt = b.hfl_search_options;
assert(strcmp(s.Topology,b.TopoOption) && s.NumNodes==b.num_of_nodes && ...
    isequal(s.EdgeSet,b.EdgeSet) && s.Cloud==b.Cloud && s.TraceLayers==b.trace_num_layers ...
    && s.NumLayers==b.num_layers && s.NumWaves==b.num_wave && s.MeanInterval==b.mean_time_interval ...
    && s.ModelDuration==b.duration && s.BaseSeed==b.base_seed && s.LayerTime==b.transport_time_per_layer ...
    && s.BaseRoundTime==b.base_round_time && opt.BeamWidth==s.BeamWidth ...
    && opt.PathsPerLayer==s.PathsPerLayer && opt.MinimizeMaxLayer, ...
    'A68:BaselineMismatch','四臂历史归档的拓扑、时间或搜索参数不匹配。');
[rows,cols] = matching_indices(s,b.topology_seed_matrix(:,1),b.total_util);
assert(isequal(b.topology_seed_matrix(rows,cols),repmat(s.Seeds(:),1,numel(cols))), ...
    'A68:BaselineMismatch','历史种子矩阵不匹配。');
items = cell(size(d.snapshots));
for u=1:numel(cols)
    for i=1:numel(rows)
        k = sub2ind(size(b.topology_seed_matrix),rows(i),cols(u));
        items{i,u} = record(s,b.actual_c2e_map_HFLSnF_fix{k},b.client_num_HFLSnF_fix(k), ...
            b.group_num_HFLSnF_fix(k),b.max_layer_HFLSnF_fix(k), ...
            b.transport_time_HFLSnF_fix(k),b.solver_seconds_HFLSnF_fix(k));
    end
end
a = vertcat(items{:});
end

function [rows,cols] = matching_indices(s,seeds,util)
%MATCHING_INDICES 按种子、利用率匹配，拒绝有歧义或覆盖不全的历史索引。
[ok,rows] = ismember(s.Seeds,seeds);
[found,cols] = ismember(s.Util,util);
assert(all(ok) && all(found) && numel(unique(seeds))==numel(seeds) && ...
    numel(unique(util))==numel(util),'A68:BaselineMismatch','历史种子或利用率缺失或重复。');
end

function m = record(s,map,served,groups,last,time,seconds)
%RECORD 统一两类历史归档中的交付字段，重新核对非空组和时间公式。
clients = sort([map{:}]);
assert(numel(map)==numel(s.EdgeSet) && nnz(~cellfun(@isempty,map))==groups ...
    && numel(clients)==served && numel(unique(clients))==served ...
    && all(ismember(clients,setdiff(1:s.NumNodes,s.Cloud))) ...
    && last>=0 && last<=s.NumLayers && (last==0)==(served==0) ...
    && time==s.BaseRoundTime+s.LayerTime*last,'历史交付名单、组数或传输时间异常。');
m = struct('Clients',clients,'Served',served,'FullRate',served==s.NumNodes-1, ...
    'GroupCount',groups,'MaxLayer',last,'TransportTime',time,'SolverRuntime',seconds);
end
