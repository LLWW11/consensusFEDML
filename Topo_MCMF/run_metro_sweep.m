function run_metro_sweep(settings, parameter, sourceScript)
%RUN_METRO_SWEEP 按入口指定的拓扑与参数运行四臂实验，归档后绘图。
% 同一轮的各档参数与四个实验臂共用随机轨迹，noSnF 仅使用第一层。
projectDir = fileparts(mfilename('fullpath'));
startDir = pwd;
restoreDirectory = onCleanup(@() cd(startDir));
cd(projectDir); % 固定解析本目录的拓扑生成和 FL 函数

% 沿用 Topo_other 各拓扑 test1 的节点编号和固定边缘集合。
if ~isfield(settings,'Topology'), settings.Topology = 'Metro'; end
names = {'Metro','OPEN','USNET9','USNET','Germany50','TA2'};
idx = find(strcmpi(strtrim(settings.Topology),names),1);
assert(~isempty(idx),'Topo:UnknownName','未知拓扑，请选择 %s。',strjoin(names,', '));
settings.Topology = names{idx};
switch settings.Topology
    case 'Metro'
        settings.NumNodes = 38;
        settings.Cloud = 18;
        settings.EdgeSet = [7 8 9 12 20 27];
    case 'OPEN'
        settings.NumNodes = 19;
        settings.Cloud = 18;
        settings.EdgeSet = [2 10 13 16];
    case {'USNET9','USNET'}
        settings.NumNodes = 24;
        settings.Cloud = 9;
        settings.EdgeSet = [2 14 15 16];
    case 'Germany50'
        settings.NumNodes = 50;
        settings.Cloud = 26;
        settings.EdgeSet = [5 9 12 15 17 22 23 32 33 36 45 50];
    case 'TA2'
        settings.NumNodes = 65;
        settings.Cloud = 30;
        settings.EdgeSet = [2 6 7 13 16 20 21 25 27 31 32 38 39 42 46 47 50 53 55 59];
end
% 三个入口都生成至少 10 层，确保默认交点的时间轴和链路状态一致。
settings.TraceLayers = max([10, settings.NumLayers]);
settings.NumWaves = 5;
settings.MeanInterval = 100;
settings.BaseSeed = 20260711;
settings.LayerTime = 16;
settings.BaseRoundTime = 100;
settings.AggregationTimePerModel = 2;
settings.Arms = ["HFLSnF-fixed", "HFLnoSnF-fixed", "FLSnF", "FLnoSnF"];
settings.ArmKeys = {'HFLSnF_fix', 'HFLnoSnF_fix', 'FLSnF', 'FLnoSnF'};
settings.UseSnF = [true, false, true, false];
settings.Hierarchical = [true, true, false, false];
% 多层 HFL 在保住交付名单和有效组数的前提下提前到云。单层直接沿用原求解。
settings.SearchOptions = struct('BeamWidth', 12, 'PathsPerLayer', 2, 'MinimizeMaxLayer', true);

switch parameter
    case 'util'
        values = settings.Util;
        label = '网络利用率';
        tag = sprintf('util_L%d_duration%d', settings.NumLayers, settings.ModelDuration);
    case 'num_layers'
        values = settings.NumLayers;
        label = '时空图层数 L';
        utilTag = strrep(num2str(settings.Util), '.', 'p');
        tag = sprintf('util%s_layers_duration%d', utilTag, settings.ModelDuration);
    case 'duration'
        values = settings.ModelDuration;
        label = '模型传输时长 duration';
        utilTag = strrep(num2str(settings.Util), '.', 'p');
        tag = sprintf('util%s_duration_L%d', utilTag, settings.NumLayers);
    otherwise
        error('MetroMCMF:UnknownSweep', '未知扫描参数 %s。', parameter);
end
% 将两个固定参数扩展到每个扫描档位，按档位、轮次、实验臂展开。
utils = settings.Util .* ones(size(values));
layers = settings.NumLayers .* ones(size(values));
durations = settings.ModelDuration .* ones(size(values));
snapshotShape = [settings.EpochCount, numel(values)];
snapshotCount = prod(snapshotShape);
epochSeeds = settings.BaseSeed + (0:settings.EpochCount-1)';
topologySeeds = repmat(epochSeeds, 1, numel(values));
armCount = numel(settings.Arms);
taskCount = armCount * snapshotCount;
taskSeeds = repelem(topologySeeds(:), armCount);
taskUtils = repelem(utils(:), armCount * settings.EpochCount);
taskLayers = repelem(layers(:), armCount * settings.EpochCount);
taskDurations = repelem(durations(:), armCount * settings.EpochCount);
metrics = zeros(taskCount, 4);
clientMaps = cell(taskCount, 1);

% 同一快照的四臂任务交错排列，每次迭代独立求解一个实验臂
fprintf('开始 %s 扫描，共 %d 档，每档 %d 轮。\n', ...
    parameter, numel(values), settings.EpochCount);
parfor index = 1:taskCount
    armIndex = mod(index-1, armCount) + 1;
    [armMetrics, armMap] = evaluate_arm(settings, armIndex, taskUtils(index), ...
        taskLayers(index), taskDurations(index), taskSeeds(index));
    metrics(index,:) = armMetrics;
    clientMaps{index} = armMap;
end

outputDir = fullfile(projectDir, 'Results');
if ~isfolder(outputDir), mkdir(outputDir); end
% 新旧策略分开归档，沿用原有绘图脚本的文件匹配规则。
suffix = '';
if settings.SearchOptions.MinimizeMaxLayer, suffix = '_early'; end
outputFile = fullfile(outputDir, sprintf('%s_fixed_four_arms_%s_epoch%d%s.mat', ...
    settings.Topology, tag, settings.EpochCount, suffix));
payload = build_archive(settings, topologySeeds, metrics, clientMaps, sourceScript);
payload.sweep_parameter = parameter;
payload.sweep_values = values;
payload.sweep_label = label;
% 每一行对应一个扫描档位，每一列依照 arm_names 排列。
payload.arm_layers = ones(numel(values), armCount);
payload.arm_layers(:, settings.UseSnF) = repmat(layers(:), 1, nnz(settings.UseSnF));
save(outputFile, '-struct', 'payload', '-v7');
fprintf('四臂逐轮结果已保存到 %s\n', outputFile);
plot_summary(payload, settings);
end

function [metrics, map] = evaluate_arm(settings, armIndex, util, numLayers, modelDuration, seed)
%EVALUATE_ARM 按快照种子重建容量，执行一个实验臂并返回可直接汇总的指标
startRng = rng;
restoreRng = onCleanup(@() rng(startRng));
rng(seed, 'twister');

% 固定生成长度，避免 L 改变时拓扑消耗的随机数个数改变后续时间轴。
[raw, ~, n] = gen_random_tsmlg_v3(settings.Topology, settings.NumNodes, ...
    settings.TraceLayers, settings.NumWaves, 1-util);
time = gen_tsmlg_time_axis_v1(settings.TraceLayers, settings.MeanInterval);
% 先截取该档的原始轨迹，再按本档末时刻判断连续空闲窗口。
raw = raw(:,:,1:numLayers);
time = time(1:numLayers);
deadline = time(end) - time(1);
B = zeros(n, n, numLayers);
% 只累计从当前层起、连续空闲时长足以传完一份模型的波长
while any(raw(:) > 0)
    wave = double(raw >= 1);
    idle = UpdataIdleTime_v3(wave, time, n, deadline, numLayers);
    B = B + double(idle >= modelDuration);
    raw = raw - wave;
end

% 先按完整时域判定波长窗口，随后 noSnF 只截取第一层
if ~settings.UseSnF(armIndex), B = B(:,:,1); end
layers = size(B, 3);
% 四列依次为到云人数、有效边缘组数、最晚到云层、聚合时间
timePerModel = settings.AggregationTimePerModel;
if settings.Hierarchical(armIndex)
    clients = setdiff(1:n, settings.Cloud);
    hfl = solve_fixed_relay_mcmf(B, clients, settings.EdgeSet, ...
        settings.Cloud, [], settings.SearchOptions);
    metrics = [hfl.Served, hfl.GroupCount, hfl.MaxLayer, ...
        (max([0 hfl.Counts]) + hfl.GroupCount) * timePerModel];
    map = hfl.ClientMap;
else
    waitCapacity = 0;
    if layers > 1, waitCapacity = inf; end
    [count, lastLayer, map] = CommonFL_v3(B, layers, n, waitCapacity, util, settings.Cloud);
    metrics = [count, 0, lastLayer, count * timePerModel];
end
end

function payload = build_archive(settings, topologySeeds, metrics, clientMaps, sourceScript)
%BUILD_ARCHIVE 将交错任务恢复为各臂矩阵，供 save -struct 保存为 MAT 顶层变量
payload = struct();
payload.schema_version = 'fixed-four-arms-v4';
payload.source_script = sourceScript;
payload.created_at = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));
payload.TopoOption = settings.Topology;
payload.epoch_num = settings.EpochCount;
payload.total_util = settings.Util;
payload.trace_num_layers = settings.TraceLayers;
payload.num_of_nodes = settings.NumNodes;
payload.num_layers = settings.NumLayers;
payload.num_wave = settings.NumWaves;
payload.mean_time_interval = settings.MeanInterval;
payload.duration = settings.ModelDuration;
payload.EdgeSet = settings.EdgeSet;
payload.Cloud = settings.Cloud;
payload.base_seed = settings.BaseSeed;
payload.agg_time_per_clients = settings.AggregationTimePerModel;
payload.topology_seed_matrix = topologySeeds;
payload.arm_names = cellstr(settings.Arms);
payload.base_round_time = settings.BaseRoundTime;
payload.transport_time_per_layer = settings.LayerTime;
payload.hfl_search_options = settings.SearchOptions;

% 每个实验臂的逐轮矩阵均为「轮次 × 扫描档位」。
shape = size(topologySeeds);
armCount = numel(settings.Arms);
for index = 1:armCount
    key = settings.ArmKeys{index};
    rows = index:armCount:size(metrics, 1);
    counts = reshape(metrics(rows,1), shape);
    groups = reshape(metrics(rows,2), shape);
    maxLayers = reshape(metrics(rows,3), shape);
    aggTimes = reshape(metrics(rows,4), shape);
    transportTimes = settings.BaseRoundTime + settings.LayerTime * maxLayers;
    totalTimes = transportTimes + aggTimes;
    payload.(['client_num_' key]) = counts;
    payload.(['group_num_' key]) = groups;
    payload.(['max_layer_' key]) = maxLayers;
    payload.(['time_agg_' key]) = aggTimes;
    payload.(['transport_time_' key]) = transportTimes;
    payload.(['total_time_' key]) = totalTimes;
    payload.(['cnum_' key]) = mean(counts, 1);
    payload.(['enum_' key]) = mean(groups, 1);
    payload.(['mlayer_' key]) = mean(maxLayers, 1);
    payload.(['aver_time_agg_' key]) = mean(aggTimes, 1);
    payload.(['time_' key]) = mean(transportTimes, 1);
    payload.(['toall_time_' key]) = mean(totalTimes, 1);
    if settings.Hierarchical(index)
        % 每个快照的组内映射按固定 EdgeSet 的位置排列
        payload.(['actual_c2e_map_' key]) = reshape(clientMaps(rows), shape);
    else
        payload.(['c2cmap_' key '_all']) = reshape(clientMaps(rows), shape);
    end
end
end

function plot_summary(payload, settings)
%PLOT_SUMMARY 分别绘制人数、聚合时间和传输时间的四臂对照图
metrics = {'client_num_', 'time_agg_', 'transport_time_'};
labels = {'平均到云客户端数', '平均聚合时间', '平均传输时间'};
for i = 1:numel(metrics)
    plotFigure = figure('Name', [settings.Topology ' ' payload.sweep_label ' - ' labels{i}]);
    axesHandle = axes('Parent', plotFigure);
    hold(axesHandle, 'on');
    for armIndex = 1:numel(settings.Arms)
        key = [metrics{i} settings.ArmKeys{armIndex}];
        plot(axesHandle, payload.sweep_values, mean(payload.(key), 1), '-o', ...
            'DisplayName', settings.Arms(armIndex));
    end
    xlabel(axesHandle, payload.sweep_label);
    xticks(axesHandle, payload.sweep_values);
    ylabel(axesHandle, labels{i});
    legend(axesHandle, 'Location', 'best', 'Interpreter', 'none');
    grid(axesHandle, 'on');
end
end
