% TEST1 一键运行 Metro 固定边缘和直达云的四个配对实验臂
% 一个并行循环调度各臂的任务同一快照使用同一种子，noSnF 只取第一层
clear;clc;
settings = struct();
settings.Topology = 'Metro';
settings.EpochCount = 1000;
settings.UtilValues = 0.1:0.1:0.8;
settings.NumNodes = 38;
settings.NumLayers = 8;
settings.NumWaves = 5;
settings.MeanInterval = 100;
settings.ModelDuration = 200;
settings.EdgeSet = [7 8 9 12 20 27];
settings.Cloud = 18;
settings.BaseSeed = 20260711;
settings.LayerTime = 16;
settings.BaseRoundTime = 100;
settings.AggregationTimePerModel = 2;
settings.Arms = ["HFLSnF-fixed", "HFLnoSnF-fixed", "FLSnF", "FLnoSnF"];
settings.ArmKeys = {'HFLSnF_fix', 'HFLnoSnF_fix', 'FLSnF', 'FLnoSnF'};
settings.ArmLayers = [settings.NumLayers, 1, settings.NumLayers, 1];
settings.Hierarchical = [true, true, false, false];
% 多层 HFL 在保住交付名单和有效组数的前提下提前到云。单层直接沿用原求解。
settings.SearchOptions = struct('BeamWidth', 12, 'PathsPerLayer', 2, 'MinimizeMaxLayer', true);

projectDir = fileparts(mfilename('fullpath'));
run_fixed_suite(settings, projectDir);

function run_fixed_suite(settings, projectDir)
%RUN_FIXED_SUITE 生成配对快照、汇总逐轮四臂指标并保存结果
startDir = pwd;
restoreDirectory = onCleanup(@() cd(startDir));
cd(projectDir); % 固定解析本目录的拓扑生成和 FL 函数

snapshotShape = [settings.EpochCount, numel(settings.UtilValues)];
snapshotCount = prod(snapshotShape);
topologySeeds = reshape(settings.BaseSeed + (0:snapshotCount-1), snapshotShape);
armCount = numel(settings.Arms);
taskCount = armCount * snapshotCount;
taskSeeds = repelem(topologySeeds(:), armCount);
taskUtils = repelem(settings.UtilValues(:), armCount * settings.EpochCount);
metrics = zeros(taskCount, 4);
clientMaps = cell(taskCount, 1);

% 同一快照的四臂任务交错排列，每次迭代独立求解一个实验臂
parfor index = 1:taskCount
    armIndex = mod(index-1, armCount) + 1;
    [armMetrics, armMap] = evaluate_arm(settings, armIndex, taskUtils(index), taskSeeds(index));
    metrics(index,:) = armMetrics;
    clientMaps{index} = armMap;
end

outputDir = fullfile(projectDir, 'Results');
if ~isfolder(outputDir), mkdir(outputDir); end
% 新旧策略分开归档，沿用原有绘图脚本的文件匹配规则。
suffix = '';
if settings.SearchOptions.MinimizeMaxLayer, suffix = '_early'; end
outputFile = fullfile(outputDir, ...
    sprintf('metro_fixed_four_arms_epoch%d%s.mat', settings.EpochCount, suffix));
payload = build_archive(settings, topologySeeds, metrics, clientMaps, projectDir);
save(outputFile, '-struct', 'payload', '-v7');
fprintf('四臂逐轮结果已保存到 %s\n', outputFile);
plot_summary(payload, settings);
end

function [metrics, map] = evaluate_arm(settings, armIndex, util, seed)
%EVALUATE_ARM 按快照种子重建容量，执行一个实验臂并返回可直接汇总的指标
startRng = rng;
restoreRng = onCleanup(@() rng(startRng));
rng(seed, 'twister');

[raw, ~, n] = gen_random_tsmlg_v3(settings.Topology, settings.NumNodes, ...
    settings.NumLayers, settings.NumWaves, 1-util);
time = gen_tsmlg_time_axis_v1(settings.NumLayers, settings.MeanInterval);
deadline = time(end) - time(1);
B = zeros(n, n, settings.NumLayers);
% 只累计从当前层起、连续空闲时长足以传完一份模型的波长
while any(raw(:) > 0)
    wave = double(raw >= 1);
    idle = UpdataIdleTime_v3(wave, time, n, deadline, settings.NumLayers);
    B = B + double(idle >= settings.ModelDuration);
    raw = raw - wave;
end

% 先按完整时域判定波长窗口，随后 noSnF 只截取第一层
layers = settings.ArmLayers(armIndex);
B = B(:,:,1:layers);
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

function payload = build_archive(settings, topologySeeds, metrics, clientMaps, projectDir)
%BUILD_ARCHIVE 将交错任务恢复为各臂矩阵，供 save -struct 保存为 MAT 顶层变量
payload = struct();
payload.schema_version = 'fixed-four-arms-v3';
payload.source_script = fullfile(projectDir, 'test1.m');
payload.created_at = char(datetime('now', 'Format', 'yyyy-MM-dd HH:mm:ss'));
payload.TopoOption = settings.Topology;
payload.epoch_num = settings.EpochCount;
payload.total_util = settings.UtilValues;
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
payload.arm_layers = settings.ArmLayers;
payload.base_round_time = settings.BaseRoundTime;
payload.transport_time_per_layer = settings.LayerTime;
payload.hfl_search_options = settings.SearchOptions;

% 与 Topo_opt 的绘图格式一致，逐轮矩阵均为「轮次 × 利用率」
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
    plotFigure = figure('Name', ['Metro 四臂对照 - ' labels{i}]);
    axesHandle = axes('Parent', plotFigure);
    hold(axesHandle, 'on');
    for armIndex = 1:numel(settings.Arms)
        key = [metrics{i} settings.ArmKeys{armIndex}];
        plot(axesHandle, payload.total_util, mean(payload.(key), 1), '-o', ...
            'DisplayName', settings.Arms(armIndex));
    end
    xlabel(axesHandle, '网络利用率');
    ylabel(axesHandle, labels{i});
    legend(axesHandle, 'Location', 'best', 'Interpreter', 'none');
    grid(axesHandle, 'on');
end
end
