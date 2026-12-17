function files = test_U_timed(topologies, epochs, outputDir, workers)
%TEST_U_TIMED 无绘图地按两阶段服务器实验顺序依次运行五个拓扑，支持按档续跑。
%   test_U_timed 默认每档 1000 轮，也可用 test_U_timed('TA2') 单独运行。
if nargin<1 || isempty(topologies), topologies = ["Metro","OPEN","USNET","Germany50","TA2"]; end
if nargin<2, epochs = 1000; end
if nargin<3, outputDir = fullfile(fileparts(mfilename('fullpath')),'Results','Topo_L8_Dura200_U_timed'); end
if nargin<4, workers = Inf; end
names = ["Metro","OPEN","USNET","Germany50","TA2"];
topologies = reshape(strtrim(string(topologies)),1,[]);
topologies(strcmpi(topologies,'USNET9')) = "USNET";
[valid,indices] = ismember(lower(topologies),lower(names));
assert(all(valid) && numel(unique(indices))==numel(indices),'拓扑名称未知或重复。');
if ~isfolder(outputDir), mkdir(outputDir); end
[ok,info] = fileattrib(outputDir);
assert(ok,'无法访问结果目录。');
s = struct('EpochCount',epochs,'Util',(1:8)/10,'NumLayers',8,'ModelDuration',200,...
    'Workers',workers,'PlotSummary',false,'Resume',true);
files = strings(size(indices));
for i = 1:numel(indices)
    s.Topology = char(names(indices(i)));
    s.OutputDir = fullfile(info.Name,['Topo_' s.Topology]);
    files(i) = run_metro_sweep(s,'util',[mfilename('fullpath') '.m']);
end
end
