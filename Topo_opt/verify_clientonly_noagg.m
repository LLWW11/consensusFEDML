% verify_clientonly_noagg.m —— 正式结果的数据自检
clear; clc;
mat_file = 'result-U-6fixedge_epoch200_clientonly_noagg.mat';
S = load(mat_file);

fprintf('file      : %s\n', mat_file);
fprintf('created_at: %s\n', S.created_at);
fprintf('obj_mode=%s, include_agg_time=%d, epoch_num=%d\n', ...
    S.obj_mode, S.include_agg_time, S.epoch_num);
fprintf('util      : %s\n', mat2str(S.total_util));
fprintf('schema    : %s\n', S.schema_version);

% ---- 时间口径校验：toall_time 必须恰好等于 mean(16*max_layer+100)，不含聚合时间 ----
schemes = {'HFLSnF_los', 'HFLnoSnF_los', 'FLnoSnF', 'FLSnF'};
time_mean_all = {S.time_HFLSnF_los, S.time_HFLnoSnF_los, S.time_FLnoSnF, S.time_FLSnF};
toall_mean_all = {S.toall_time_HFLSnF_los, S.toall_time_HFLnoSnF_los, ...
                  S.toall_time_FLnoSnF, S.toall_time_FLSnF};
layer_all = {S.max_layer_HFLSnF_los, S.max_layer_HFLnoSnF_los, ...
             S.max_layer_FLnoSnF, S.max_layer_FLSnF};
num_all = {S.client_num_HFLSnF_los, S.client_num_HFLnoSnF_los, ...
           S.client_num_FLnoSnF, S.client_num_FLSnF};

fprintf('\n时间口径校验 (toall_time == mean(max_layer)*16+100 == time_*, 不含聚合时间):\n');
for k = 1:numel(schemes)
    expect_from_layer = mean(layer_all{k}, 1) * 16 + 100;   % 1 x 8
    d1 = max(abs(toall_mean_all{k} - expect_from_layer));
    d2 = max(abs(toall_mean_all{k} - time_mean_all{k}));
    fprintf('  %-14s max|toall-16mlayer-100|=%g  max|toall-time|=%g\n', ...
        schemes{k}, d1, d2);
    assert(isscalar(d1) && d1 < 1e-9, '%s 总时间与 16*max_layer+100 不一致', schemes{k});
    assert(isscalar(d2) && d2 < 1e-9, '%s 总时间仍包含聚合时间', schemes{k});
end

fprintf('\n零参与人数(异常)快照统计 —— cnum == 0 的个数 / 总数:\n');
fprintf('  %-6s %-12s %-12s %-12s %-12s\n', 'u', schemes{:});
zero_count = zeros(numel(schemes), numel(S.total_util));
for j = 1:numel(S.total_util)
    fprintf('  %-6.1f', S.total_util(j));
    for k = 1:numel(schemes)
        d = num_all{k}(:, j);
        zero_count(k, j) = nnz(d == 0);
        fprintf(' %-12s', sprintf('%d/%d', zero_count(k, j), numel(d)));
    end
    fprintf('\n');
end

fprintf('\n各方案按 u 的零层(max_layer==0)快照数:\n');
fprintf('  %-6s %-12s %-12s %-12s %-12s\n', 'u', schemes{:});
for j = 1:numel(S.total_util)
    fprintf('  %-6.1f', S.total_util(j));
    for k = 1:numel(schemes)
        fprintf(' %-12s', sprintf('%d', nnz(layer_all{k}(:, j) == 0)));
    end
    fprintf('\n');
end

fprintf('\n参与人数均值(原始, 含零值快照):\n');
fprintf('  %-6s %-10s %-10s %-10s %-10s\n', 'u', schemes{:});
for j = 1:numel(S.total_util)
    fprintf('  %-6.1f %-10.2f %-10.2f %-10.2f %-10.2f\n', S.total_util(j), ...
        mean(num_all{1}(:, j)), mean(num_all{2}(:, j)), ...
        mean(num_all{3}(:, j)), mean(num_all{4}(:, j)));
end

fprintf('\n总时间均值 (16*max_layer+100):\n');
fprintf('  %-6s %-10s %-10s %-10s %-10s\n', 'u', schemes{:});
for j = 1:numel(S.total_util)
    fprintf('  %-6.1f %-10.2f %-10.2f %-10.2f %-10.2f\n', S.total_util(j), ...
        mean(toall_mean_all{1}(:, j)), mean(toall_mean_all{2}(:, j)), ...
        mean(toall_mean_all{3}(:, j)), mean(toall_mean_all{4}(:, j)));
end

fprintf('\n固定 6 边缘节点策略的分组数范围: HFLSnF_fix %d~%d, HFLnoSnF_fix %d~%d\n', ...
    min(S.group_num_HFLSnF_fix(:)), max(S.group_num_HFLSnF_fix(:)), ...
    min(S.group_num_HFLnoSnF_fix(:)), max(S.group_num_HFLnoSnF_fix(:)));
fprintf('\n自检完成。\n');