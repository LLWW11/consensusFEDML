function export_linksnapshot(out_dir, topo_option, num_nodes, num_layers, num_wave, ...
    mean_time_interval, duration, utiles, epochs, base_seed, is_control, var_alpha)
%EXPORT_LINKSNAPSHOT 导出时隙多层图链路容量快照为 JSON，供 Python 事件回放使用。
%   mhcr 需要的是“物理链路轨迹”：每层每条有向链路可用波长槽位数 + 层时间轴。
%   生成顺序与 varParaHFL_TSMLG_v10 完全一致：rng(seed,'twister') ->
%   gen_random_tsmlg_v3 -> gen_tsmlg_time_axis_v1，保证同一 seed 可复现。
%
%   示例：
%   export_linksnapshot('D:/1/1myworkcode/多跳协作推理/data/snapshots', 'Metro', ...
%       38, 8, 5, 100, 200, [0.4 0.6 0.8], 1:20, 20260711, true, 0.1)

if nargin < 11 || isempty(is_control)
    is_control = true;
end
if nargin < 12 || isempty(var_alpha)
    var_alpha = 0.1;
end

out_dir = char(out_dir);
if exist(out_dir, 'dir') ~= 7
    mkdir(out_dir);
end

manifest = struct('schema', 'mhcr.linksnapshot.manifest/1', ...
    'topology', topo_option, 'num_nodes', num_nodes, 'num_layers', num_layers, ...
    'num_wave', num_wave, 'mean_time_interval', mean_time_interval, ...
    'duration', duration, 'base_seed', base_seed, ...
    'is_variance_control', logical(is_control), 'var_alpha', var_alpha, ...
    'utiles', utiles, 'epochs', epochs, 'snapshots', {{}});

fprintf('export_linksnapshot: %d utiles x %d epochs\n', numel(utiles), numel(epochs));

for util_index = 1:numel(utiles)
    util = utiles(util_index);
    percent = 1 - util;
    for epoch_index = 1:numel(epochs)
        epoch = epochs(epoch_index);
        seed = double(base_seed) + double(epoch) - 1;
        rng(seed, 'twister');
        [TSML_BdwMat, adj_mat, nodes_out, sampling_info] = gen_random_tsmlg_v3( ...
            topo_option, num_nodes, num_layers, num_wave, percent, ...
            'paired_exact', is_control, var_alpha);
        [time] = gen_tsmlg_time_axis_v1(num_layers, mean_time_interval);

        [rows, cols] = find(adj_mat > 0);
        edge_count = numel(rows);
        slots_by_layer = zeros(num_layers, edge_count);
        for layer_index = 1:num_layers
            layer_matrix = TSML_BdwMat(:, :, layer_index);
            linear = sub2ind(size(layer_matrix), rows, cols);
            slots_by_layer(layer_index, :) = reshape(layer_matrix(linear), 1, edge_count);
        end

        snapshot = struct();
        snapshot.schema = 'mhcr.linksnapshot/1';
        snapshot.topology = topo_option;
        snapshot.num_nodes = nodes_out;
        snapshot.num_layers = num_layers;
        snapshot.num_wave = num_wave;
        snapshot.mean_time_interval = mean_time_interval;
        snapshot.duration = duration;
        snapshot.util = util;
        snapshot.percent = percent;
        snapshot.seed = seed;
        snapshot.epoch = epoch;
        snapshot.is_variance_control = logical(is_control);
        snapshot.var_alpha = var_alpha;
        snapshot.time = reshape(time, 1, []);
        snapshot.edge_src = reshape(rows, 1, []);
        snapshot.edge_dst = reshape(cols, 1, []);
        snapshot.slots_by_layer = slots_by_layer;
        snapshot.slot_count_per_layer = edge_count * num_wave;
        snapshot.active_slot_count_by_layer = reshape(sum(slots_by_layer, 2), 1, []);
        snapshot.actual_available_fraction_by_layer = ...
            reshape(sampling_info.actual_available_fraction_by_layer, 1, []);

        file_name = sprintf('%s_u%02d_epoch%03d_seed%d.json', topo_option, ...
            round(util * 10), epoch, seed);
        payload = jsonencode(snapshot);
        fid = fopen(fullfile(out_dir, file_name), 'w');
        if fid < 0
            error('export_linksnapshot:WriteFailed', '无法写入 %s', file_name);
        end
        fwrite(fid, payload, 'char');
        fclose(fid);

        manifest.snapshots{end+1} = struct('file', file_name, 'util', util, ...
            'epoch', epoch, 'seed', seed, 'edge_count', edge_count, ...
            'slot_sum', sum(slots_by_layer(:)));
        fprintf('  wrote %s edges=%d slots=%d t_last=%d\n', ...
            file_name, edge_count, sum(slots_by_layer(:)), time(end));
    end
end

fid = fopen(fullfile(out_dir, 'manifest.json'), 'w');
fwrite(fid, jsonencode(manifest), 'char');
fclose(fid);
fprintf('export_linksnapshot: manifest -> %s\n', fullfile(out_dir, 'manifest.json'));
end
