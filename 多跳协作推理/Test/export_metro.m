function export_metro()
%EXPORT_METRO 按被冻结的 Metro 场景种子重生成原始有向链路与时间轴。
here = fileparts(mfilename('fullpath'));
root = fileparts(fileparts(here));
addpath(fullfile(root, 'Topo_opt'));
source = load(fullfile(root, 'HFLSnF_KG_v6', 'assets', 'topologies', 'metro.mat'));
index = find(abs(source.total_util - 0.6) < 1e-9, 1);
rounds = [1, 6, 12, 19, 33, 47, 61, 88, 113, 139, 150, 4, 25, 75];
snapshots = struct([]);
for i = 1:numel(rounds)
    roundNumber = rounds(i);
    seed = double(source.topology_seed_matrix(roundNumber, index));
    rng(seed, 'twister');
    % test1.m 使用 paired_exact，且未开启链路容量方差收缩。
    [capacity, adjacency] = gen_random_tsmlg_v3('Metro', double(source.num_of_nodes), ...
        double(source.num_layers), double(source.num_wave), 0.4, 'paired_exact', false, 1);
    time = gen_tsmlg_time_axis_v1(double(source.num_layers), double(source.mean_time_interval));
    windows = [];
    for layer = 1:numel(time)-1
        [origin, destination, count] = find(capacity(:, :, layer));
        if time(layer+1) > time(layer)
            timeFrom = repmat(time(layer) - time(1), size(count));
            timeTo = repmat(time(layer+1) - time(1), size(count));
            windows = [windows; origin, destination, timeFrom, timeTo, count]; %#ok<AGROW>
        end
    end
    snapshots(i).round = roundNumber;
    snapshots(i).seed = seed;
    snapshots(i).horizon = time(end) - time(1);
    snapshots(i).windows = windows;
    snapshots(i).adjacency = adjacency;
end
export = struct('util', 0.6, 'mode', 'paired_exact_uncontrolled', 'snapshots', snapshots);
out = fullfile(here, 'metro_windows.json');
file = fopen(out, 'w', 'n', 'UTF-8');
assert(file >= 0, '无法打开链路输出文件');
cleanup = onCleanup(@() fclose(file)); %#ok<NASGU>
fprintf(file, '%s\n', jsonencode(export));
fprintf('导出了 %d 份 Metro 快照\n', numel(rounds));
end
