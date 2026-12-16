% diag_reproduce_run.m
% 复现 result-U-6fixedge_epoch200 的 200x8 快照（同一 base_seed），
% 用固定 6 边缘集合逐步测量：Phase1 占用带宽 -> Phase2 是否有边缘回传失败。
addpath('D:/1/1myworkcode/Topo_opt');
outdir = 'D:/1/1myworkcode/Topo_opt/diag';
S = load('D:/1/1myworkcode/Topo_opt/Result/fix6nodes/result-U-6fixedge_epoch200 .mat');

TopoOption = 'Metro'; num_layers = 8; num_wave = 5; Cloud = 18; N = 38;
mean_time_interval = 100; duration = 200;
EdgeSet = S.EdgeSet;
utils = S.total_util;                  % [0.1 ... 0.8]
base_seed = 20260711;
epochs = 1:S.epoch_num;

nS = numel(epochs) * numel(utils);
res = zeros(nS, 12);   % util_idx epoch mf1 gP1 gKept starved lost savedFixCN savedLosCN savedFixGN savedLosGN validFlag
parfor k = 1:nS
    [ei, ui] = ind2sub([numel(epochs), numel(utils)], k);
    ep = epochs(ei); util = utils(ui);
    seed = base_seed + (ep - 1);
    rng(seed, 'twister');
    [B0, ~, ~] = gen_random_tsmlg_v3(TopoOption, N, num_layers, num_wave, 1-util, 'paired_exact', false, 1);
    [time] = gen_tsmlg_time_axis_v1(num_layers, mean_time_interval);
    deadline = time(end) - time(1);
    total_B = zeros(N, N, num_layers);
    while ~all(B0(:) == 0)
        binB = double(B0 >= 1);
        Idle = UpdataIdleTime_v3(binB, time, N, deadline, num_layers);
        total_B = total_B + double(Idle >= duration);
        B0 = B0 - binB;
    end
    CS = setdiff(1:N, Cloud);
    [gn, cn, ~, ~] = HFL_SnF_v5(total_B, CS, EdgeSet, Cloud, N, num_layers);

    Aux = tsmlg2adj(total_B, N, num_layers, inf);
    G = digraph(Aux);
    vs = N*num_layers + 1; vd = vs + 1;
    G1 = add_vnode_vedge_v2(G, CS, EdgeSet, N, num_layers, 1, inf);
    [mf1, GF1] = maxflow(G1, vs, vd);
    [x, ~] = find(GF1.Edges.EndNodes == vd);
    cp = GF1.Edges.EndNodes(x, 1); w = GF1.Edges.Weight(x); cp = cp(w > 0); w = w(w > 0);
    gP1 = numel(unique(mod(cp - 1, N) + 1));
    GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
    Apost = Aux - full(adjacency(GF2, 'weighted'));
    Gpost = digraph(Apost);
    starved = 0; lost = 0;
    for t = 1:numel(cp)
        mfR = maxflow(add_vnode_vedge_cloud(Gpost, cp(t), Cloud, N, num_layers, 1, inf), vs, vd);
        if mfR == 0; starved = starved + 1; lost = lost + w(t); end
    end
    if isempty(cp); gKept = 0; else; gKept = numel(unique(mod(cp(w > 0 & arrayfun(@(z) maxflow(add_vnode_vedge_cloud(Gpost, z, Cloud, N, num_layers, 1, inf), vs, vd) > 0, cp)) - 1, N) + 1)); end
    res(k, :) = [ui, ep, mf1, gP1, gKept, starved, lost, ...
        S.client_num_HFLSnF_fix(ep, ui), S.client_num_HFLSnF_los(ep, ui), ...
        S.group_num_HFLSnF_fix(ep, ui), S.group_num_HFLSnF_los(ep, ui), gn];
end

fid = fopen(fullfile(outdir, 'reproduce_run_out.txt'), 'w');
fprintf(fid, 'reproduced snapshots = %d\n', nS);
fprintf(fid, 'match fixed client_num: %d / %d\n', nnz(abs(res(:,8) - res(:,7)) < 1e-9), nS);
fprintf(fid, 'match fixed group_num : %d / %d\n', nnz(abs(res(:,10) - res(:,12)) < 1e-9), nS);
for ui = 1:numel(utils)
    m = res(:,1) == ui;
    sub = res(m, :);
    fprintf(fid, '\nutil=%.1f  n=%d  mean_mf1=%.2f  meanGroupsP1=%.2f  meanGroupsKept=%.2f\n', ...
        utils(ui), nnz(m), mean(sub(:,3)), mean(sub(:,4)), mean(sub(:,5)));
    fprintf(fid, '  snapshots with starved copies = %d ; with ANY lost client = %d ; fully empty (0 groups,0 clients) = %d\n', ...
        nnz(sub(:,6) > 0), nnz(sub(:,7) > 0), nnz(sub(:,8) == 0 & sub(:,9) == 0));
    fprintf(fid, '  total clients lost to starvation = %d ; max lost in one snapshot = %d\n', sum(sub(:,7)), max(sub(:,7)));
    fprintf(fid, '  mean saved client_num_fix = %.2f   mean saved client_num_los = %.2f\n', mean(sub(:,8)), mean(sub(:,9)));
end
fprintf(fid, '\nworst snapshots (lost clients desc): util epoch mf1 gP1 gKept starved lost savedFix savedLos\n');
ss = sortrows(res, -7);
for t = 1:min(25, nS)
    fprintf(fid, '%.1f %d %d %d %d %d %d %.0f %.0f\n', utils(ss(t,1)), ss(t,2), ss(t,3:7), ss(t,8), ss(t,9));
end
fclose(fid);
disp('DONE');
