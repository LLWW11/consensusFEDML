function s = settings(topology, epochs, batch)
%SETTINGS 复制五拓扑固定边缘参数，实验编号与两个开关逐列对应。
s.Version = 'A6-A8-v1';
s.Topology = char(topology);
s.Util = (1:8)/10;
s.EpochCount = epochs;
s.Batch = batch;
s.NumLayers = 8;
s.ModelDuration = 200;
names = {'Metro','OPEN','USNET9','USNET','Germany50','TA2'};
idx = find(strcmpi(strtrim(s.Topology),names),1);
assert(~isempty(idx),'Topo:UnknownName','未知拓扑，请选择 %s。',strjoin(names,', '));
s.Topology = names{idx};
switch s.Topology
    case 'Metro'
        s.NumNodes = 38;
        s.Cloud = 18;
        s.EdgeSet = [7 8 9 12 20 27];
    case 'OPEN'
        s.NumNodes = 19;
        s.Cloud = 18;
        s.EdgeSet = [2 10 13 16];
    case {'USNET9','USNET'}
        s.NumNodes = 24;
        s.Cloud = 9;
        s.EdgeSet = [2 14 15 16];
    case 'Germany50'
        s.NumNodes = 50;
        s.Cloud = 26;
        s.EdgeSet = [5 9 12 15 17 22 23 32 33 36 45 50];
    case 'TA2'
        s.NumNodes = 65;
        s.Cloud = 30;
        s.EdgeSet = [2 6 7 13 16 20 21 25 27 31 32 38 39 42 46 47 50 53 55 59];
end
% 生成十层后截取前八层，保证和历史实验消耗相同的随机数。
s.TraceLayers = 10;
s.NumWaves = 5;
s.MeanInterval = 100;
s.BaseSeed = 20260711;
s.LayerTime = 16;
s.BaseRoundTime = 100;

s.Seeds = s.BaseSeed + (0:epochs-1);
s.AggregationTimePerModel = 0;
s.ID = ["A6","A7","A8"];
s.BeamWidth = 12;
s.PathsPerLayer = 2;
s.MinimizeMaxLayer = false;
s.GreedyTimeAware = logical([1 0 1]);
s.BeamTimeAware = logical([0 1 1]);
s.MatlabVersion = version;
end
