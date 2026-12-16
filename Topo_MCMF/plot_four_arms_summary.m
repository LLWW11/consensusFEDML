function plot_four_arms_summary(mat_file)
%PLOT_FOUR_ARMS_SUMMARY 从四臂实验结果 MAT 文件读取结果，绘制
%   平均到云客户端数与平均传输时间随层数、传输时长或网络利用率的变化。
%
% 用法:
%   plot_four_arms_summary                            % 自动选取 Results 目录下最新的四臂结果
%   plot_four_arms_summary('Results/xxx.mat')         % 指定文件（相对路径先按当前目录，再按脚本目录查找）
%   plot_four_arms_summary('D:/.../xxx.mat')          % 绝对路径
%
% 读取口径（读取结果内的全部实验臂，臂清单来自 settings.Arms/ArmKeys 或顶层 arm_names）:
%   平均到云客户端数: client_num_<key> 逐轮矩阵按列求均值/标准差
%                     若缺失则退化为已保存的列均值 cnum_<key>（此时标准差为 0）
%   平均传输时间    : 优先用逐轮 max_layer_<key> 按
%                     BaseRoundTime + LayerTime*max_layer 重建（与结果内 time_<key> 一致），
%                     从而保留逐轮标准差；否则用 transport_time_<key> 或 time_<key>。
%   传输时间不含聚合时间。若需“总时间（含聚合）”，改用 toall_time_<key>。
%   v4 从扫描元数据读取横轴，旧归档默认按网络利用率绘图。
%
% 输出: 一张双面板图（±1 标准差阴影）、命令行均值±标准差表、同名 CSV 汇总表，
%       以及 PNG（300 dpi）与 FIG 图窗，均保存在结果文件所在目录。

%% 0. 定位并加载结果文件
scriptDir = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(mat_file)
    mat_file = find_latest_result(fullfile(scriptDir, 'Results'));
end
mat_file = char(mat_file);
if ~isfile(mat_file)
    candidate = fullfile(scriptDir, mat_file);
    if isfile(candidate)
        mat_file = candidate;
    else
        error('plot_four_arms_summary:FileNotFound', '找不到结果文件: %s', mat_file);
    end
end
[resultDir, baseName, ~] = fileparts(mat_file);

fprintf('结果文件: %s\n', mat_file);
S = load(mat_file);

%% 1. 公共字段校验
if ~isfield(S, 'total_util')
    error('plot_four_arms_summary:MissingUtil', '结果文件缺少 total_util 字段。');
end
if isfield(S, 'sweep_parameter')
    axisField = S.sweep_parameter;
    axisLabel = S.sweep_label;
    axisValues = double(S.sweep_values(:))';
else
    axisField = 'util';
    axisLabel = '网络利用率';
    axisValues = double(S.total_util(:))';
end

clientField = 'client_num_';  clientAvg = 'cnum_';
timeField   = 'transport_time_';  timeAvg = 'time_';

% 臂清单：优先 settings.Arms/ArmKeys，其次顶层 arm_names；
% 两者均缺失时（如 Topo_opt schema 2.0）自动扫描所有数值型 client_num_<key> 字段，
% 仅保留同时具备传输时间来源的臂，并排除 cell 型动态字段。
armNames = {};
givenKeys = {};
if isfield(S, 'settings') && isstruct(S.settings)
    if isfield(S.settings, 'Arms'),    armNames  = cellstr(S.settings.Arms);    end
    if isfield(S.settings, 'ArmKeys'), givenKeys = cellstr(S.settings.ArmKeys); end
end
if isempty(armNames) && isfield(S, 'arm_names')
    armNames = cellstr(S.arm_names);
end
if isempty(givenKeys) && isempty(armNames)
    [givenKeys, armNames] = discover_arms(S, clientField, clientAvg, timeField, timeAvg);
end
armCount = numel(armNames);

% 时间常量：优先取结果内显式配置；缺失时用已保存的 time_<key>/mlayer_<key> 两点反推
%   time = baseRound + layerTime*max_layer；仍不可得时退回 100 / 16。
baseRound = [];  layerTime = [];
if isfield(S, 'base_round_time'),          baseRound = double(S.base_round_time); end
if isfield(S, 'transport_time_per_layer'), layerTime = double(S.transport_time_per_layer); end
if isfield(S, 'settings') && isstruct(S.settings)
    if isfield(S.settings, 'BaseRoundTime'), baseRound = double(S.settings.BaseRoundTime); end
    if isfield(S.settings, 'LayerTime'),     layerTime = double(S.settings.LayerTime); end
end
if isempty(layerTime) || isempty(baseRound)
    for k = 1:numel(givenKeys)
        tf = ['time_' givenKeys{k}];
        mf = ['mlayer_' givenKeys{k}];
        if isfield(S, tf) && isfield(S, mf)
            tRaw = double(S.(tf));
            mRaw = double(S.(mf));
            t = tRaw(:)';
            m = mRaw(:)';
            if numel(t) >= 2 && abs(m(2) - m(1)) > 1e-9
                estLayer = (t(2) - t(1)) / (m(2) - m(1));
                if isempty(layerTime), layerTime = estLayer; end
                if isempty(baseRound), baseRound = t(1) - estLayer * m(1); end
                break;
            end
        end
    end
end
if isempty(baseRound), baseRound = 100; end
if isempty(layerTime), layerTime = 16;  end

fprintf('  实验臂(%d): %s\n', armCount, strjoin(armNames, ', '));
if isfield(S, 'epoch_num'),  fprintf('  epoch_num = %d\n', S.epoch_num); end
if isfield(S, 'created_at'), fprintf('  created_at = %s\n', char(S.created_at)); end

%% 2. 逐臂解析字段并计算均值±标准差
clientMu = cell(armCount, 1);  clientSd = cell(armCount, 1);
timeMu   = cell(armCount, 1);  timeSd   = cell(armCount, 1);
usedKeys = cell(armCount, 1);

for k = 1:armCount
    if k <= numel(givenKeys) && key_fields_exist(S, givenKeys{k}, ...
            clientField, clientAvg, timeField, timeAvg)
        key = givenKeys{k};
    else
        key = resolve_arm_key(S, armNames{k}, clientField, clientAvg, timeField, timeAvg);
    end
    usedKeys{k} = key;
    [clientMu{k}, clientSd{k}] = read_metric(S, [clientField key], [clientAvg key], axisValues);
    % v2 未直接保存逐轮传输时间：优先由 max_layer 逐轮矩阵按相同口径重建
    [timeMu{k}, timeSd{k}] = read_transport_metric(S, key, timeField, timeAvg, ...
        axisValues, baseRound, layerTime);
end

%% 3. 绘图
colors  = {[0.85 0.33 0.10], [0.00 0.45 0.74], [0.47 0.67 0.19], [0.58 0.20 0.60], ...
           [0.10 0.55 0.55], [0.70 0.30 0.60]};
markers = {'o', 's', '^', 'd', 'v', 'p'};

fig = figure('Name', '实验臂对照 - 平均到云客户端数与平均传输时间', ...
    'Color', 'w', 'Position', [80 80 1100 460]);

panels = {clientMu, clientSd, '平均到云客户端数', ['(a) 平均到云客户端数 vs ' axisLabel], 'best'; ...
          timeMu,   timeSd,   '平均传输时间 / s', ['(b) 平均传输时间 vs ' axisLabel], 'best'};

for p = 1:2
    subplot(1, 2, p);
    hold on;
    legendHandles = gobjects(1, armCount);
    for k = 1:armCount
        mu = panels{p, 1}{k};
        sd = panels{p, 2}{k};
        colorIdx = mod(k - 1, numel(colors)) + 1;
        markerIdx = mod(k - 1, numel(markers)) + 1;
        % ±1 标准差阴影
        xPoly = [axisValues, fliplr(axisValues)];
        yPoly = [mu + sd, fliplr(mu - sd)];
        fill(xPoly, yPoly, colors{colorIdx}, 'FaceAlpha', 0.12, 'EdgeColor', 'none');
        legendHandles(k) = plot(axisValues, mu, ['-' markers{markerIdx}], ...
            'Color', colors{colorIdx}, 'LineWidth', 1.8, 'MarkerSize', 7, ...
            'MarkerFaceColor', 'w', 'DisplayName', armNames{k});
    end
    hold off;
    grid on; box on;
    set(gca, 'FontSize', 11);
    xlabel(axisLabel);
    ylabel(panels{p, 3});
    title(panels{p, 4});
    legend(legendHandles, 'Location', panels{p, 5}, 'Interpreter', 'none');
    margin = max(0.03, 0.04 * (max(axisValues) - min(axisValues)));
    xlim([min(axisValues) - margin, max(axisValues) + margin]);
    if isfield(S, 'sweep_parameter'), xticks(axisValues); end
    if p == 1
        % 客户端数非负：纵轴下限固定为 0，避免标准差阴影产生负刻度
        currentYLim = ylim;
        ylim([0, currentYLim(2)]);
    end
end

pngName = fullfile(resultDir, ['four_arms_summary_' baseName '.png']);
figName = fullfile(resultDir, ['four_arms_summary_' baseName '.fig']);
try
    exportgraphics(fig, pngName, 'Resolution', 300);
catch
    print(fig, pngName, '-dpng', '-r300');
end
savefig(fig, figName);
fprintf('\n已保存图片: %s\n已保存图窗: %s\n', pngName, figName);

%% 4. 命令行数值表 + CSV 汇总表
fprintf('\n均值 ± 标准差（逐轮统计）:\n');
fprintf('%-10s', axisField);
for k = 1:armCount
    fprintf(' | %-22s', armNames{k});
end
fprintf('\n');
for j = 1:numel(axisValues)
    fprintf('%-10g', axisValues(j));
    for k = 1:armCount
        fprintf(' | %6.2f±%-5.2f / %6.2f±%-5.2f', ...
            clientMu{k}(j), clientSd{k}(j), timeMu{k}(j), timeSd{k}(j));
    end
    fprintf('\n');
end
fprintf('（每臂两列依次为: 到云客户端数 / 传输时间）\n');

% 预分配单元格，避免循环内动态扩容
varNames = cell(1, 1 + 4*armCount);
columns  = cell(1, 1 + 4*armCount);
varNames{1} = axisField;
columns{1}  = axisValues(:);
for k = 1:armCount
    sfx = usedKeys{k};
    offset = 2 + 4*(k-1);
    varNames{offset}   = ['cnum_mean_' sfx];  columns{offset}   = clientMu{k}(:);
    varNames{offset+1} = ['cnum_std_'  sfx];  columns{offset+1} = clientSd{k}(:);
    varNames{offset+2} = ['time_mean_' sfx];  columns{offset+2} = timeMu{k}(:);
    varNames{offset+3} = ['time_std_'  sfx];  columns{offset+3} = timeSd{k}(:);
end
summaryTable = table(columns{:}, 'VariableNames', varNames);
csvName = fullfile(resultDir, ['four_arms_summary_' baseName '.csv']);
writetable(summaryTable, csvName);
fprintf('已保存数值表: %s\n', csvName);
end

%% ========== 辅助函数 ==========

function matFile = find_latest_result(resultDir)
%FIND_LATEST_RESULT 在 Results 目录下选取修改时间最新的四臂结果文件。
if ~isfolder(resultDir)
    error('plot_four_arms_summary:NoResultsDir', '找不到结果目录: %s', resultDir);
end
listing = dir(fullfile(resultDir, '*four_arms*.mat'));
if isempty(listing)
    error('plot_four_arms_summary:NoResultFile', '目录内没有 *four_arms*.mat 结果文件: %s', resultDir);
end
[~, order] = sort([listing.datenum], 'descend');
matFile = fullfile(listing(order(1)).folder, listing(order(1)).name);
end


function [keys, names] = discover_arms(S, clientField, clientAvg, timeField, timeAvg)
%DISCOVER_ARMS 扫描结果文件中所有数值型 client_num_<key> 字段，自动发现实验臂。
%   仅保留 double 矩阵（排除 cell 型动态字段），且必须同时具备传输时间来源。
%   按预定义顺序排列常用臂，其余追加在后。
allFields = fieldnames(S);
keys = {};
for i = 1:numel(allFields)
    field = allFields{i};
    if ~strncmp(field, clientField, numel(clientField)), continue; end
    key = field(numel(clientField)+1:end);
    if isempty(key) || ~isnumeric(S.(field)), continue; end
    if ~key_fields_exist(S, key, clientField, clientAvg, timeField, timeAvg), continue; end
    keys{end+1} = key; %#ok<AGROW>
end
preferred = {'HFLSnF_fix', 'HFLSnF_los', 'HFLnoSnF_fix', 'HFLnoSnF_los', 'FLSnF', 'FLnoSnF'};
ordered = {};
for i = 1:numel(preferred)
    if any(strcmp(keys, preferred{i})), ordered{end+1} = preferred{i}; end %#ok<AGROW>
end
for i = 1:numel(keys)
    if ~any(strcmp(ordered, keys{i})), ordered{end+1} = keys{i}; end %#ok<AGROW>
end
keys = ordered;
names = keys;
end


function key = resolve_arm_key(S, armName, clientField, clientAvg, timeField, timeAvg)
%RESOLVE_ARM_KEY 由显示名推导结果文件中的字段后缀。
%   'HFLSnF-fixed' -> 'HFLSnF_fix'；'FLSnF' -> 'FLSnF'。
%   同时兼容 '-fixed' -> '_fixed' 的旧命名。
candidates = {strrep(armName, '-fixed', '_fix'), strrep(armName, '-', '_'), armName};
for i = 1:numel(candidates)
    k = candidates{i};
    hasClient = isfield(S, [clientField k]) || isfield(S, [clientAvg k]);
    hasTime   = isfield(S, [timeField   k]) || isfield(S, [timeAvg   k]);
    if hasClient && hasTime
        key = k;
        return;
    end
end
error('plot_four_arms_summary:UnresolvedArmKey', ...
    '无法解析实验臂 "%s" 对应的字段后缀。', armName);
end


function [mu, sd] = read_metric(S, fullField, avgField, axisValues)
%READ_METRIC 读取逐轮矩阵并按列求均值/标准差；缺失时退回已保存的列均值。
if isfield(S, fullField)
    values = double(S.(fullField));
    mu = mean(values, 1);
    sd = std(values, 0, 1);
elseif isfield(S, avgField)
    mu = double(S.(avgField));
    mu = reshape(mu, 1, []);
    sd = zeros(size(mu));
else
    error('plot_four_arms_summary:MissingMetric', ...
        '结果文件既无 %s 也无 %s 字段。', fullField, avgField);
end
if isscalar(mu) && numel(axisValues) > 1
    mu = repmat(mu, size(axisValues));
    sd = repmat(sd, size(axisValues));
end
if numel(mu) ~= numel(axisValues)
    error('plot_four_arms_summary:DimensionMismatch', ...
        '字段 %s 的数据点数(%d)与横轴档位数(%d)不一致。', ...
        fullField, numel(mu), numel(axisValues));
end
mu = mu(:)';
sd = sd(:)';
end


function tf = key_fields_exist(S, key, clientField, clientAvg, timeField, timeAvg)
%KEY_FIELDS_EXIST 判断给定字段后缀是否能同时提供人数与传输时间数据。
%   传输时间允许由 max_layer_<key> 重建，因此也视为有效来源。
tf = (isfield(S, [clientField key]) || isfield(S, [clientAvg key])) && ...
     (isfield(S, [timeField key])   || isfield(S, [timeAvg key]) || ...
      isfield(S, ['max_layer_' key]));
end


function [mu, sd] = read_transport_metric(S, key, fullField, avgField, axisValues, baseRound, layerTime)
%READ_TRANSPORT_METRIC 读取平均传输时间。
%   优先用逐轮 max_layer_<key> 按 baseRound + layerTime*max_layer 重建（保留逐轮方差）；
%   其次用逐轮传输时间字段；最后退回已保存的列均值。
layerField = ['max_layer_' key];
if isfield(S, layerField) && ~isempty(S.(layerField))
    transport = baseRound + layerTime * double(S.(layerField));
    mu = mean(transport, 1);
    sd = std(transport, 0, 1);
else
    [mu, sd] = read_metric(S, [fullField key], [avgField key], axisValues);
end
if isscalar(mu) && numel(axisValues) > 1
    mu = repmat(mu, size(axisValues));
    sd = repmat(sd, size(axisValues));
end
if numel(mu) ~= numel(axisValues)
    error('plot_four_arms_summary:DimensionMismatch', ...
        '传输时间字段 %s 的数据点数(%d)与横轴档位数(%d)不一致。', ...
        layerField, numel(mu), numel(axisValues));
end
mu = mu(:)';
sd = sd(:)';
end
