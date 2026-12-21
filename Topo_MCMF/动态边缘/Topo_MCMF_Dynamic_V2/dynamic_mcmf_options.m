function opt = dynamic_mcmf_options()
%DYNAMIC_MCMF_OPTIONS 动态选边的默认实验参数。固定 A5 和局部搜索分开配置。
opt.Fixed = struct('BeamWidth',12,'PathsPerLayer',2,'MinimizeMaxLayer',true);
opt.MinHop = 1;
opt.MaxHop = 4;
opt.TopCandidates = 4;
opt.MaxIterations = 2;
opt.MaxNewRelays = 2;          % 最终集合相对初始集合新增的物理节点上限，含替换
opt.MaxSwapPerCandidate = 2;
opt.MaxLocalRelays = 4;        % 包含本次加入的节点
opt.DynamicBeamWidth = 4;
opt.DynamicPathsPerLayer = 1;
opt.MaxFinalists = 1;          % 每轮入选的完整预约数
opt.MaxDynamicFlowCalls = 200; % 整个快照共用，仅计局部束搜索的上界和完整评价
end
