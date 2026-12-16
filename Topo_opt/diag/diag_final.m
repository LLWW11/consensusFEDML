% diag_final.m
% 用仓库自带 HFL_SnF_v5 直接统计：Phase1 汇入边缘的客户端数 -> Phase2 之后真正保留的组数/客户端数。
addpath('D:/1/1myworkcode/Topo_opt');
outdir = 'D:/1/1myworkcode/Topo_opt/diag';
S = load('D:/1/1myworkcode/Topo_opt/Result/fix6nodes/result-U-6fixedge_epoch200 .mat');
TopoOption = 'Metro'; num_layers = 8; num_wave = 5; Cloud = 18; N = 38;
mean_time_interval = 100; duration = 200;
EdgeSet = S.EdgeSet; base_seed = 20260711;
targets = [0.6 0.7 0.8]; epochs = 1:200;
nS = numel(targets) * numel(epochs);
R = zeros(nS, 9);  % ui ep mf1 gP1 gn sumcn lostGroups lostClients capacity
parfor k = 1:nS
    [ui, ei] = ind2sub([numel(targets), numel(epochs)], k);
    util = targets(ui); ep = epochs(ei);
    rng(base_seed + (ep - 1), 'twister');
    [B0, ~, ~] = gen_random_tsmlg_v3(TopoOption, N, num_layers, num_wave, 1-util, 'paired_exact', false, 1);
    [tt] = gen_tsmlg_time_axis_v1(num_layers, mean_time_interval);
    dl = tt(end) - tt(1);
    total_B = zeros(N, N, num_layers);
    while ~all(B0(:) == 0)
        binB = double(B0 >= 1);
        Idle = UpdataIdleTime_v3(binB, tt, N, dl, num_layers);
        total_B = total_B + double(Idle >= duration);
        B0 = B0 - binB;
    end
    CS = setdiff(1:N, Cloud);
    Aux = tsmlg2adj(total_B, N, num_layers, inf);
    G = digraph(Aux);
    vs = N*num_layers + 1; vd = vs + 1;
    G1 = add_vnode_vedge_v2(G, CS, EdgeSet, N, num_layers, 1, inf);
    [mf1, GF1] = maxflow(G1, vs, vd);
    [x, ~] = find(GF1.Edges.EndNodes == vd);
    cp = GF1.Edges.EndNodes(x, 1); w = GF1.Edges.Weight(x); cp = cp(w > 0); w = w(w > 0);
    gP1 = numel(unique(mod(cp - 1, N) + 1));
    [gn, cn] = HFL_SnF_v5(total_B, CS, EdgeSet, Cloud, N, num_layers);
    R(k, :) = [ui, ep, mf1, gP1, gn, sum(cn), gP1 - gn, mf1 - sum(cn), sum(total_B(:))];
end

fid = fopen(fullfile(outdir, 'final_out.txt'), 'w');
fprintf(fid, 'util n mf1_mean groupsP1_mean groupsKept_mean clientsKept_mean lostGroups lostClients capacity\n');
for ui = 1:numel(targets)
    m = R(:,1) == ui; sub = R(m, :);
    fprintf(fid, '%.1f %d %.2f %.2f %.2f %.2f %.2f %.2f %.0f\n', targets(ui), size(sub,1), ...
        mean(sub(:,3)), mean(sub(:,4)), mean(sub(:,5)), mean(sub(:,6)), mean(sub(:,7)), mean(sub(:,8)), mean(sub(:,9)));
    fprintf(fid, '   snapshots losing >=1 group: %d ; losing >=1 client: %d ; all groups lost: %d\n', ...
        nnz(sub(:,7) > 0), nnz(sub(:,8) > 0), nnz(sub(:,5) == 0));
    fprintf(fid, '   mean clients kept / phase1 aggregated = %.3f\n', mean(sub(:,6)) / mean(sub(:,3)));
end

% 与真实流水线 varParaHFL_TSMLG_v10 交叉验证（前 3 个 epoch）
fprintf(fid, '\nverify against varParaHFL_TSMLG_v10:\n');
for util = targets
    for ep = 1:3
        rng(base_seed + (ep - 1), 'twister');
        out = varParaHFL_TSMLG_v10(TopoOption, num_layers, N, num_wave, util, EdgeSet, Cloud, ...
            mean_time_interval, duration, base_seed + (ep - 1), 'paired_exact');
        v = out{1,3};  % HFL-SnF fixed
        fprintf(fid, '  util=%.1f ep=%d varParaSum=%d varParaGroups=%d\n', util, ep, sum(v{1,3}), v{1,1});
    end
end
fclose(fid);
disp('DONE');
