function [results, summary] = run_metro_fixed_reference(rounds, referenceFile, outputFile, mode)
%RUN_METRO_FIXED_REFERENCE 用归档的 Metro 种子逐轮比较固定边缘调度。
%   默认运行归档前十轮的 util 0.4、0.6、0.8。传入 1:200 可运行全量。
%   independent 独立追求最大覆盖，archive-quota 用已保存的旧人数设上限。
%   两种模式分别运行，每个模式的每轮都只调用一次最小费用最大流。

projectDir = fileparts(mfilename('fullpath'));
root = fileparts(projectDir);
baselineDir = fullfile(root, 'Topo_opt');
if nargin < 1 || isempty(rounds), rounds = 1:10; end
if nargin < 2 || isempty(referenceFile), referenceFile = fullfile(root, 'result-U-6fixedge_epoch200.mat'); end
if nargin < 4 || isempty(mode), mode = 'independent'; end
mode = validatestring(mode, {'independent','archive-quota'});
if nargin < 3 || isempty(outputFile)
    filename = 'metro_fixed_util_capacity_aware.mat';
    if strcmp(mode, 'archive-quota'), filename = 'metro_fixed_util_capacity_aware_quota.mat'; end
    outputFile = fullfile(projectDir, filename);
end
reference = load(referenceFile, 'TopoOption', 'Cloud', 'EdgeSet', 'total_util', ...
    'topology_seed_matrix', 'client_num_HFLSnF_fix', 'num_of_nodes', 'num_layers', ...
    'num_wave', 'mean_time_interval', 'duration');
assert(strcmp(reference.TopoOption, 'Metro'), 'MetroMCMF:Topology', '参考文件必须是 Metro 拓扑。');
validateattributes(rounds, {'numeric'}, {'vector','integer','positive', ...
    '<=',size(reference.topology_seed_matrix, 1)});
assert(numel(unique(rounds)) == numel(rounds), 'MetroMCMF:Rounds', '轮次索引不得重复。');

utilValues = [0.4 0.6 0.8];
relays = reference.EdgeSet(:)';
cloud = reference.Cloud;
clients = setdiff(1:reference.num_of_nodes, cloud, 'stable');
capacitySnapshots = cell(numel(rounds), numel(utilValues));
dispatches = cell(size(capacitySnapshots));
rowCount = numel(rounds) * numel(utilValues);
data = zeros(rowCount, 11);
row = 0;
startingDir = pwd;
startingRng = rng;
restoreDirectory = onCleanup(@() cd(startingDir)); %#ok<NASGU>
restoreRng = onCleanup(@() rng(startingRng)); %#ok<NASGU>

% 当前目录优先解析同名函数。每轮检查实际调用的是原始实现。
for u = 1:numel(utilValues)
    util = utilValues(u);
    column = find(abs(reference.total_util - util) < 1e-12, 1);
    assert(~isempty(column), 'MetroMCMF:Util', '归档里没有请求的 util。');
    for k = 1:numel(rounds)
        epoch = rounds(k);
        seed = reference.topology_seed_matrix(epoch, column);
        cd(baselineDir);
        assert(strcmpi(which('HFL_SnF_v5'), fullfile(baselineDir, 'HFL_SnF_v5.m')), ...
            'MetroMCMF:BaselinePath', '未解析到 Topo_opt 的原始 HFL_SnF_v5。');
        [B, time] = replay_capacity(reference, util, seed);
        [groups, counts, legacyLayer] = HFL_SnF_v5(B, clients, relays, cloud, ...
            reference.num_of_nodes, reference.num_layers);
        legacy = sum(counts);
        archived = reference.client_num_HFLSnF_fix(epoch, column);

        cd(projectDir);
        clientLimit = numel(clients);
        if strcmp(mode, 'archive-quota')
            assert(legacy == archived, 'MetroMCMF:ArchiveDrift', '原方法复跑人数与归档不一致。');
            clientLimit = archived;
        end
        ev = solve_fixed_relay_mcmf(B, clients, relays, cloud, clientLimit);
        capacitySnapshots{k, u} = struct('B', B, 'TimeAxis', time, 'Seed', seed);
        dispatches{k, u} = ev;
        row = row + 1;
        data(row, :) = [util, epoch, seed, sum(B(:)), archived, legacy, ev.Served, ...
            groups, ev.GroupCount, legacyLayer, ev.MaxLayer];
        assert(ev.MCMFCalls == 1, 'MetroMCMF:Calls', '固定边缘方案应仅求解一次。');
        fprintf('util=%.1f  round=%3d  seed=%d  archive=%2d  twoStage=%2d  oneMCMF=%2d  delta=%+d\n', ...
            util, epoch, seed, archived, legacy, ev.Served, ev.Served-legacy);
    end
end

results = array2table(data, 'VariableNames', {'Util','Round','Seed','TotalCapacity', ...
    'ArchivedClients','TwoStageClients','MCMFClients','TwoStageGroups','MCMFGroups', ...
    'TwoStageMaxLayer','MCMFMaxLayer'});
results.Difference = results.MCMFClients - results.TwoStageClients;
results.ArchiveMatch = results.ArchivedClients == results.TwoStageClients;
results.MCMFCalls = ones(height(results), 1);
stats = zeros(numel(utilValues), 9);
for u = 1:numel(utilValues)
    current = results(results.Util == utilValues(u), :);
    d = current.Difference;
    positive = current.TwoStageClients > 0;
    stats(u, :) = [utilValues(u), height(current), mean(current.TwoStageClients), ...
        mean(current.MCMFClients), nnz(d == 0), nnz(d == 0 & positive), ...
        nnz(positive), mean(abs(d)), nnz(current.ArchiveMatch)];
end
summary = array2table(stats, 'VariableNames', {'Util','Rounds','TwoStageMean','MCMFMean', ...
    'EqualRounds','PositiveEqualRounds','PositiveLegacyRounds','MeanAbsoluteDifference','ArchiveMatches'});
settings = struct('TopoOption', reference.TopoOption, 'Cloud', cloud, 'EdgeSet', relays, ...
    'ClientSet', clients, 'NumLayers', reference.num_layers, 'NumWaves', reference.num_wave, ...
    'MeanTimeInterval', reference.mean_time_interval, 'Duration', reference.duration, ...
    'Rounds', rounds, 'UtilValues', utilValues, 'ReferenceFile', referenceFile, 'Mode', mode, ...
    'BaselineFile', fullfile(baselineDir, 'HFL_SnF_v5.m'));
cd(startingDir);
save(outputFile, 'settings', 'results', 'summary', 'capacitySnapshots', 'dispatches');
disp(summary);
fprintf('Saved %s\n', outputFile);
end

function [B, time] = replay_capacity(reference, util, seed)
%REPLAY_CAPACITY 按归档种子和原始固定边缘实验口径重建链路容量。

rng(double(seed), 'twister');
n = reference.num_of_nodes;
L = reference.num_layers;
raw = gen_random_tsmlg_v3(reference.TopoOption, n, L, reference.num_wave, 1-util, 'legacy', false, 1);
time = gen_tsmlg_time_axis_v1(L, reference.mean_time_interval);
deadline = time(end)-time(1);
B = zeros(n,n,L);
% 每次折叠一条波形在全部链路时隙上的可传输机会。
while any(raw(:) > 0)
    wave = double(raw >= 1);
    idle = UpdataIdleTime_v3(wave, time, n, deadline, L);
    B = B + double(idle >= reference.duration);
    raw = raw - wave;
end
end
