function plot_clientonly_noagg(mat_file)
%PLOT_CLIENTONLY_NOAGG 画三种方案（HFLSnF-adapt / HFLnoSnF-adapt / FLnoSnF）在
%   “优化目标只看参与人数、总时间不含聚合时间（16*max_layer+100）”设定下的
%   参与人数与总时间随利用率 u 的变化。
%
%   用法：
%       plot_clientonly_noagg                      % 默认读取本目录下的正式结果
%       plot_clientonly_noagg('xxx.mat')           % 指定结果文件
%
%   曲线为 200 次 epoch 的均值，阴影为 ±1 标准差。

if nargin < 1 || isempty(mat_file)
    mat_file = 'result-U-6fixedge_epoch200_clientonly_noagg.mat';
end
if ~isfile(mat_file)
    error('plot_clientonly_noagg:missingFile', '找不到结果文件: %s', mat_file);
end

S = load(mat_file);
util = S.total_util(:)';

% ---- 三种方案 ----
scheme_names = {'HFLSnF-adapt', 'HFLnoSnF-adapt', 'FLnoSnF'};
cnum_all = {S.client_num_HFLSnF_los, S.client_num_HFLnoSnF_los, S.client_num_FLnoSnF};
% 总时间统一按 16*max_layer + 100 重新计算，保证与计入聚合时间的旧口径无关。
time_all = {S.max_layer_HFLSnF_los * 16 + 100, ...
            S.max_layer_HFLnoSnF_los * 16 + 100, ...
            S.max_layer_FLnoSnF * 16 + 100};

colors = {[0.85 0.33 0.10], [0.00 0.45 0.74], [0.47 0.67 0.19]};
markers = {'s', '^', 'o'};

fprintf('结果文件: %s\n', mat_file);
if isfield(S, 'obj_mode')
    fprintf('  obj_mode=%s, include_agg_time=%d, created_at=%s\n', ...
        S.obj_mode, S.include_agg_time, S.created_at);
end
fprintf('  epoch_num=%d, util=%s\n', S.epoch_num, mat2str(util));

fig = figure('Name', 'clientonly-noagg three schemes', 'Color', 'w', ...
    'Position', [80 80 1000 400]);

panel_specs = {cnum_all, 'Number of participating clients', '(a) Participating clients vs u', 'southwest'; ...
               time_all, 'Total time / s', '(b) Total time = 16\cdotmax\_layer + 100', 'northwest'};

for p = 1:2
    subplot(1, 2, p);
    curves = panel_specs{p, 1};
    hold on;
    legend_handles = gobjects(1, numel(scheme_names));
    for k = 1:numel(scheme_names)
        data = curves{k};
        mu = mean(data, 1);
        sd = std(data, 0, 1);
        % ±1 标准差阴影
        x_poly = [util, fliplr(util)];
        y_poly = [mu + sd, fliplr(mu - sd)];
        fill(x_poly, y_poly, colors{k}, 'FaceAlpha', 0.12, 'EdgeColor', 'none');
        legend_handles(k) = plot(util, mu, ['-' markers{k}], 'Color', colors{k}, ...
            'LineWidth', 1.8, 'MarkerSize', 7, 'MarkerFaceColor', 'w');
    end
    hold off;
    grid on; box on;
    set(gca, 'FontSize', 11);
    xlabel('Utilization u');
    ylabel(panel_specs{p, 2});
    title(panel_specs{p, 3});
    legend(legend_handles, scheme_names, 'Location', panel_specs{p, 4});
    xlim([min(util) - 0.05, max(util) + 0.05]);
end

png_name = 'fig-clientonly_noagg_three_schemes.png';
try
    exportgraphics(fig, png_name, 'Resolution', 300);
catch
    print(fig, png_name, '-dpng', '-r300');
end
fig_name = 'fig-clientonly_noagg_three_schemes.fig';
savefig(fig, fig_name);
fprintf('\n已保存图片: %s\n已保存图窗: %s\n', png_name, fig_name);

% ---- 数值表格 ----
fprintf('\n%-6s | %-28s | %-28s | %-28s\n', 'u', ...
    'HFLSnF-adapt cnum/time', 'HFLnoSnF-adapt cnum/time', 'FLnoSnF cnum/time');
for j = 1:numel(util)
    fprintf('%-6.1f | %8.2f / %8.2f (%6.2f) | %8.2f / %8.2f (%6.2f) | %8.2f / %8.2f (%6.2f)\n', ...
        util(j), ...
        mean(cnum_all{1}(:, j)), mean(time_all{1}(:, j)), std(time_all{1}(:, j)), ...
        mean(cnum_all{2}(:, j)), mean(time_all{2}(:, j)), std(time_all{2}(:, j)), ...
        mean(cnum_all{3}(:, j)), mean(time_all{3}(:, j)), std(time_all{3}(:, j)));
end

summary = table(util(:), ...
    mean(cnum_all{1}, 1)', std(cnum_all{1}, 0, 1)', mean(time_all{1}, 1)', std(time_all{1}, 0, 1)', ...
    mean(cnum_all{2}, 1)', std(cnum_all{2}, 0, 1)', mean(time_all{2}, 1)', std(time_all{2}, 0, 1)', ...
    mean(cnum_all{3}, 1)', std(cnum_all{3}, 0, 1)', mean(time_all{3}, 1)', std(time_all{3}, 0, 1)', ...
    'VariableNames', {'u', ...
    'HFLSnF_cnum_mean', 'HFLSnF_cnum_std', 'HFLSnF_time_mean', 'HFLSnF_time_std', ...
    'HFLnoSnF_cnum_mean', 'HFLnoSnF_cnum_std', 'HFLnoSnF_time_mean', 'HFLnoSnF_time_std', ...
    'FLnoSnF_cnum_mean', 'FLnoSnF_cnum_std', 'FLnoSnF_time_mean', 'FLnoSnF_time_std'});
csv_name = 'clientonly_noagg_three_schemes_summary.csv';
writetable(summary, csv_name);
fprintf('已保存数值表: %s\n', csv_name);
end