function [B,adj,axisFull] = metro_snapshot(settings,util,numLayers,modelDuration,seed)
%METRO_SNAPSHOT 按四臂实验的种子及时间片截取方式生成容量、邻接矩阵与完整时间轴。
startRng = rng;
restoreRng = onCleanup(@() rng(startRng));
rng(seed, 'twister');

% 固定生成长度，避免 L 改变时拓扑消耗的随机数个数改变后续时间轴。
[raw, adj, n] = gen_random_tsmlg_v3(settings.Topology, settings.NumNodes, ...
    settings.TraceLayers, settings.NumWaves, 1-util);
time = gen_tsmlg_time_axis_v1(settings.TraceLayers, settings.MeanInterval);
% 先截取该档的原始轨迹，再按本档末时刻判断连续空闲窗口。
axisFull = time;
raw = raw(:,:,1:numLayers);
time = time(1:numLayers);
deadline = time(end) - time(1);
B = zeros(n, n, numLayers);
% 只累计从当前层起、连续空闲时长足以传完一份模型的波长
while any(raw(:) > 0)
    wave = double(raw >= 1);
    idle = UpdataIdleTime_v3(wave, time, n, deadline, numLayers);
    B = B + double(idle >= modelDuration);
    raw = raw - wave;
end
end
