function summary = compare_solver_times(timedRoot,baselineRoot)
%COMPARE_SOLVER_TIMES 配对两种四臂归档并导出计算开销，默认读本地五拓扑正式目录。
%   第一个目录含 Topo_拓扑名 子目录。第二个目录为对应的两阶段结果根目录。
project = fileparts(mfilename('fullpath'));
if nargin<1, timedRoot = fullfile(project,'Results','Topo_L8_Dura200_U_timed'); end
if nargin<2
    baselineRoot = fullfile(fileparts(project),'Topo_opt_MultiTopo_server','Results','Topo_L8_Dura200_U');
end
files = dir(fullfile(timedRoot,'Topo_*','*four_arms_util_*_timed.mat'));
assert(~isempty(files),'未找到计时版利用率扫描归档。');
rows = {};
for file = files'
    a = load(fullfile(file.folder,file.name));
    name = a.TopoOption;
    baseName = sprintf('%s_two_stage_fixed_four_arms_util_L%d_duration%d_epoch%d.mat',...
        name,a.num_layers,a.duration,a.epoch_num);
    b = load(fullfile(baselineRoot,['Topo_' name],baseName));
    check_pair(a,b);
    sameVersion = strcmp(a.matlab_version,b.matlab_version);
    if ~sameVersion || numel(unique(a.pool_size))>1
        warning('Topo:RuntimeEnvironment','%s 的 MATLAB 版本不同或并行池规模有变化，请核查运行条件。',name);
    end
    for key = ["HFLSnF_fix","HFLnoSnF_fix","FLSnF","FLnoSnF"]
        % 保留配对差值及两侧分位数，耗时比采用均值之比。
        m = a.("solver_seconds_"+key)*1000;
        f = b.("solver_seconds_"+key)*1000;
        assert(isequal(size(m),size(f),size(a.topology_seed_matrix)) && ...
            all(isfinite(m(:)) & m(:)>0 & isfinite(f(:)) & f(:)>0),'耗时矩阵不匹配或包含无效值。');
        for j = 1:numel(a.total_util)
            x = m(:,j); y = f(:,j);
            rows(end+1,:) = {name,key,a.total_util(j),numel(x),mean(x),mean(y),...
                median(x),median(y),prctile(x,95),prctile(y,95),mean(x-y),mean(x)/mean(y),...
                mean(x<y),mean(a.("maxflow_calls_"+key)(:,j)),mean(a.("mcmf_calls_"+key)(:,j)),...
                sameVersion,a.pool_size(j)}; %#ok<AGROW>
        end
    end
end
summary = cell2table(rows,'VariableNames',{'Topology','Arm','Util','N','MCMFMeanMs','TwoStageMeanMs',...
    'MCMFMedianMs','TwoStageMedianMs','MCMFP95Ms','TwoStageP95Ms','MeanDeltaMs','MeanRatio',...
    'MCMFFasterRate','MeanMaxflowCallsInMCMFArchive','MeanSSPCalls','SameVersion','MCMFPoolSize'});
writetable(summary,fullfile(timedRoot,'paired_solver_times.csv'));
end

function check_pair(a,b)
%CHECK_PAIR 防止种子、节点、传输参数或两组普通 FL 对照错配。
assert(strcmp(a.timing_scope,'solver_call_wall_seconds') && ~b.dynamic_edge_search && ...
    strcmp(b.hfl_solver,'HFL_SnF_v5') && strcmp(b.variance_control_mode,'legacy'));
fields = {'TopoOption','num_of_nodes','EdgeSet','Cloud','total_util','epoch_num','num_layers',...
    'trace_num_layers','duration','num_wave','mean_time_interval','base_seed','topology_seed_matrix',...
    'base_round_time','transport_time_per_layer','agg_time_per_clients','arm_names','arm_layers',...
    'client_num_FLSnF','client_num_FLnoSnF','max_layer_FLSnF','max_layer_FLnoSnF'};
for field = fields
    assert(isequal(a.(field{1}),b.(field{1})),'%s 归档不匹配，字段 %s。',a.TopoOption,field{1});
end
end
