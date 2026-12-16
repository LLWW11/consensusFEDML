function file = test_Sensitivity(epochs, root, workers, batch)
%TEST_SENSITIVITY 运行单参数敏感性实验，无参数时使用服务器正式设置。
if nargin < 1, epochs = 1000; end
if nargin < 2, root = fullfile(fileparts(mfilename('fullpath')), 'Results'); end
if nargin < 3, workers = Inf; end
if nargin < 4, batch = 100; end
s.Name = 'Sensitivity';
s.Util = 0.6;
s.EpochCount = epochs;
s.Batch = batch;
s.AggregationTimePerModel = 0;
% 两条曲线共享第 5 列，P2 不重复求解。
s.ID = ["B"+(1:8),"P1","P3","P4","P5"];
s.Width = [1 2 4 8 12 16 24 32 12 12 12 12];
s.Paths = [2*ones(1,8) 1 3 4 5];
s.Early = false(size(s.ID));
s.BeamIndex = 1:8;
s.PathIndex = [9 5 10 11 12];
file = run_search_experiments(s,root,workers);
end
