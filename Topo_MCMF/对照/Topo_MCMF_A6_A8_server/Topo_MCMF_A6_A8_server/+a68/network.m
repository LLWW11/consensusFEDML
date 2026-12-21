function [B,time] = network(s,seed,util)
%NETWORK 重建历史消融的同种子快照。先产生十层，再用前八层判断连续空闲。
previous = rng;
restore = onCleanup(@() rng(previous));
rng(seed,'twister');
[raw,~,n] = a68.gen_random_tsmlg_v3(s.Topology,s.NumNodes,s.TraceLayers,s.NumWaves,1-util);
time = a68.gen_tsmlg_time_axis_v1(s.TraceLayers,s.MeanInterval);
L = s.NumLayers;
t = time(1:L);
raw = raw(:,:,1:L);
B = zeros(n,n,L);
while any(raw(:)>0)
    wave = double(raw>=1);
    idle = a68.UpdataIdleTime_v3(wave,t,n,t(end)-t(1),L);
    B = B + double(idle>=s.ModelDuration);
    raw = raw-wave;
end
end
