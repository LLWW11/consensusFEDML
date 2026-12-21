function settings = metro_network_settings(settings)
%METRO_NETWORK_SETTINGS 四臂及动态实验共用的节点编号、时间参数和随机轨迹设置。
% 沿用 Topo_other 各拓扑 test1 的节点编号和固定边缘集合。
if ~isfield(settings,'Topology'), settings.Topology = 'Metro'; end
names = {'Metro','OPEN','USNET9','USNET','Germany50','TA2'};
idx = find(strcmpi(strtrim(settings.Topology),names),1);
assert(~isempty(idx),'Topo:UnknownName','未知拓扑，请选择 %s。',strjoin(names,', '));
settings.Topology = names{idx};
switch settings.Topology
    case 'Metro'
        settings.NumNodes = 38;
        settings.Cloud = 18;
        settings.EdgeSet = [7 8 9 12 20 27];
    case 'OPEN'
        settings.NumNodes = 19;
        settings.Cloud = 18;
        settings.EdgeSet = [2 10 13 16];
    case {'USNET9','USNET'}
        settings.NumNodes = 24;
        settings.Cloud = 9;
        settings.EdgeSet = [2 14 15 16];
    case 'Germany50'
        settings.NumNodes = 50;
        settings.Cloud = 26;
        settings.EdgeSet = [5 9 12 15 17 22 23 32 33 36 45 50];
    case 'TA2'
        settings.NumNodes = 65;
        settings.Cloud = 30;
        settings.EdgeSet = [2 6 7 13 16 20 21 25 27 31 32 38 39 42 46 47 50 53 55 59];
end
% 三个入口都生成至少 10 层，确保默认交点的时间轴和链路状态一致。
settings.TraceLayers = max([10, settings.NumLayers]);
settings.NumWaves = 5;
settings.MeanInterval = 100;
settings.BaseSeed = 20260711;
settings.LayerTime = 16;
settings.BaseRoundTime = 100;
settings.AggregationTimePerModel = 2;
end
