%% 第二种方法运行示例：38 节点网络的一次统一求解
% 在 MATLAB 中打开本文件，点击“运行”，或输入 run_constrained_demo。
% 使用固定边缘集合，不执行外层自动选点搜索。
% 需要 Optimization Toolbox；运行后结果保留在工作区。

%% 1. 从本脚本所在目录加载代码和网络数据
project_dir = fileparts(mfilename('fullpath'));
addpath(project_dir);
network_data = load(fullfile(project_dir, 'tsml.mat'), 'TSML_BdwMat');
TSML_BdwMat = network_data.TSML_BdwMat;

%% 2. 设置节点和时间层
num_of_nodes = 38;
num_layers = 3;
Cloud = 18;
ClientSet = setdiff(1:num_of_nodes, Cloud);
EdgeSet = [6 9 20];

%% 3. 选择带聚合约束的方法
options = struct();
options.Method = 'constrained';
options.DissipationCost = 10;

%% 4. 一次统一求解
[group_num, client_num, max_layer, client_map, detail] = ...
    HFL_SnF_v5(TSML_BdwMat, ClientSet, EdgeSet, Cloud, ...
              num_of_nodes, num_layers, options);

%% 5. 显示总体结果
fprintf('\n===== 第二种方法运行结果 =====\n');
fprintf('是否通过校验：%d（1 表示通过）\n', detail.Valid);
fprintf('成功客户端总数：%d\n', detail.MaxFlow);
fprintf('直达云端客户端数：%d\n', numel(detail.DirectClients));
fprintf('求解器调用次数：%d\n', detail.SolverCalls);
fprintf('总成本：%.2f\n', detail.TotalCost);
fprintf('耗散成本：%.2f\n', detail.DissipationCost);

%% 6. 显示实际参与聚合的节点流量
fprintf('\n===== 聚合节点流量 =====\n');
has_active_computation = false;
for j = 1:size(detail.Computations, 1)
    edge_ids = detail.Computations(j, 4:6);
    f = detail.Edges.Flow(edge_ids);
    if any(f > 0)
        has_active_computation = true;
        fprintf('节点%d，第%d层：输入%d，输出%d，耗散%d\n', ...
            detail.Computations(j, 1), ...
            detail.Computations(j, 2), f(1), f(2), f(3));
    end
end
if ~has_active_computation
    fprintf('本次没有启用边缘聚合，成功客户端通过普通路径上传云端。\n');
end
% detail.Edges 可查看所有链路的容量、成本和实际流量。
% detail.MaxFlow 包含直达客户端，不能仅用 sum(client_num) 代替。
