% check_clientonly_noagg.m
%   回归校验：同一批种子、同一 configured 拓扑下，只改优化目标和时间口径时，
%   不参与局部搜索的部分（FLnoSnF / FLSnF / HFLnoSnF-fix）必须逐元素相同；
%   HFL 动态选边部分允许不同（这正是本次实验要观察的变化）。
clear; clc;

new_file = 'smoke-result-U-6fixedge_epoch3_clientonly_noagg.mat';   % clientonly + 不含聚合时间
ref_file = 'smoke-result-U-6fixedge_epoch3_combine_smoke.mat';      % 原 combine 目标 + 含聚合时间

N = load(new_file);
R = load(ref_file);

fprintf('new: obj_mode=%s, include_agg_time=%d, tag=%s\n', ...
    N.obj_mode, N.include_agg_time, N.result_tag);
fprintf('ref: obj_mode=%s, include_agg_time=%d, tag=%s\n', ...
    R.obj_mode, R.include_agg_time, R.result_tag);
fprintf('util = %s, seeds = %s\n', mat2str(N.total_util), mat2str(N.topology_seed_matrix(:, 1)'));

compare_fields = {'client_num_FLnoSnF', 'max_layer_FLnoSnF', ...
    'client_num_FLSnF', 'max_layer_FLSnF', ...
    'client_num_HFLnoSnF_fix', 'group_num_HFLnoSnF_fix', 'max_layer_HFLnoSnF_fix'};
fprintf('\n--- 与优化目标无关的量（必须完全一致）---\n');
all_same = true;
for k = 1:numel(compare_fields)
    name = compare_fields{k};
    same = isequal(N.(name), R.(name));
    all_same = all_same && same;
    fprintf('%-24s identical=%d   new=%s   ref=%s\n', name, same, ...
        mat2str(N.(name)), mat2str(R.(name)));
end
fprintf('全部一致: %d\n', all_same);

fprintf('\n--- 时间口径 ---\n');
fprintf('new toall_time_FLnoSnF = %s   (time=%s, 应为 16*mlayer+100)\n', ...
    mat2str(N.toall_time_FLnoSnF), mat2str(N.time_FLnoSnF));
fprintf('ref toall_time_FLnoSnF = %s   (time=%s, agg=%s)\n', ...
    mat2str(R.toall_time_FLnoSnF), mat2str(R.time_FLnoSnF), ...
    mat2str(R.aver_time_agg_FLnoSnF));
fprintf('new toall - time 全零: %d\n', ...
    isequal(N.toall_time_FLnoSnF, N.time_FLnoSnF) && ...
    isequal(N.toall_time_HFLSnF_los, N.time_HFLSnF_los) && ...
    isequal(N.toall_time_HFLnoSnF_los, N.time_HFLnoSnF_los));

fprintf('\n--- HFL 动态选边（目标不同，允许不同）---\n');
fprintf('%-26s %-22s %-22s\n', 'field', 'clientonly/noagg', 'combine/agg');
fprintf('%-26s %-22s %-22s\n', 'cnum_HFLSnF_los', mat2str(N.cnum_HFLSnF_los), mat2str(R.cnum_HFLSnF_los));
fprintf('%-26s %-22s %-22s\n', 'mlayer_HFLSnF_los', mat2str(N.mlayer_HFLSnF_los), mat2str(R.mlayer_HFLSnF_los));
fprintf('%-26s %-22s %-22s\n', 'enum_HFLSnF_los', mat2str(N.enum_HFLSnF_los), mat2str(R.enum_HFLSnF_los));
fprintf('%-26s %-22s %-22s\n', 'cnum_HFLnoSnF_los', mat2str(N.cnum_HFLnoSnF_los), mat2str(R.cnum_HFLnoSnF_los));
fprintf('%-26s %-22s %-22s\n', 'mlayer_HFLnoSnF_los', mat2str(N.mlayer_HFLnoSnF_los), mat2str(R.mlayer_HFLnoSnF_los));

png_files = dir('fig-U-*_cnum_time.png');
fprintf('\n生成的图片: %s\n', strjoin({png_files.name}, ', '));