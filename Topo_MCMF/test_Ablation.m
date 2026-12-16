function file = test_Ablation(epochs, root, workers, batch)
%TEST_ABLATION 运行机制消融实验，无参数时使用服务器正式设置。
if nargin < 1, epochs = 1000; end
if nargin < 2, root = fullfile(fileparts(mfilename('fullpath')), 'Results'); end
if nargin < 3, workers = Inf; end
if nargin < 4, batch = 100; end
s.Name = 'Ablation';
s.Util = (1:8)/10;
s.EpochCount = epochs;
s.Batch = batch;
s.AggregationTimePerModel = 0;
% 零宽度仅标记贪心，实际传给求解器的是空数组
s.ID = ["A0","A1","A2","A3","A4","A5"];
s.Width = [0 1 12 1 12 12];
s.Paths = [0 1 1 2 2 2];
s.Early = logical([0 0 0 0 0 1]);
file = run_search_experiments(s,root,workers);
end
