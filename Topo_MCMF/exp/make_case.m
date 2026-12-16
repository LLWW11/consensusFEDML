function c = make_case(opt)
% Rebuild the network snapshot exactly as varParaHFL_TSMLG_v10 does:
% fold waves through UpdataIdleTime_v3 until every wave is consumed.
if nargin < 1, opt = struct(); end
d = struct('Topo','Metro','N',38,'L',8,'W',5,'Util',0.6,'Cloud',18, ...
    'EdgeSet',[7 8 9 12 20 27],'Seed',20261208,'Duration',200,'MeanTime',100);
f = fieldnames(d);
for k = 1:numel(f)
    if ~isfield(opt, f{k}), opt.(f{k}) = d.(f{k}); end
end
rng(double(opt.Seed), 'twister');
[B0, adj, n, info] = gen_random_tsmlg_v3(opt.Topo, opt.N, opt.L, opt.W, 1 - opt.Util);
time = gen_tsmlg_time_axis_v1(opt.L, opt.MeanTime);
deadline = time(end) - time(1);
total = zeros(n, n, opt.L);
cur = B0; waves = 0; perWave = [];
while ~all(cur(:) == 0) && waves < 1000
    waves = waves + 1;
    bin = double(cur >= 1);
    idle = UpdataIdleTime_v3(bin, time, n, deadline, opt.L);
    layer = double(idle >= opt.Duration);
    total = total + layer;
    perWave(waves) = sum(layer(:) > 0);
    cur = cur - bin;
end
ClientSet = 1:n; ClientSet(ClientSet == opt.Cloud) = [];
c = struct('B', total, 'ClientSet', ClientSet, 'EdgeSet', opt.EdgeSet(:)', ...
    'Cloud', opt.Cloud, 'n', n, 'L', opt.L, 'Waves', waves, 'PerWave', perWave, ...
    'adj', adj, 'Util', opt.Util, 'Seed', opt.Seed, 'Topo', opt.Topo, ...
    'B0sum', sum(B0(:)), 'Bsat', sum(total(:)));
end
