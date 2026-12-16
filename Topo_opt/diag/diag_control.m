% diag_control.m
% 归因实验：对同一批快照，比较“扣除 Phase1 带宽”与“不扣除”时，
% 那些在第一阶段吃进了客户端的边缘节点有多少还能回传到云。
addpath('D:/1/1myworkcode/Topo_opt');
outdir = 'D:/1/1myworkcode/Topo_opt/diag';
S = load('D:/1/1myworkcode/Topo_opt/Result/fix6nodes/result-U-6fixedge_epoch200 .mat');
TopoOption = 'Metro'; num_layers = 8; num_wave = 5; Cloud = 18; N = 38;
mean_time_interval = 100; duration = 200;
EdgeSet = S.EdgeSet; utils = S.total_util; base_seed = 20260711;
target_utils = [0.6 0.7 0.8];
epochs = 1:S.epoch_num;

rows = [];
for ui = 1:numel(target_utils)
  util = target_utils(ui);
  uidx = find(utils == util);
  tmp = zeros(numel(epochs), 10);
  parfor ei = 1:numel(epochs)
    ep = epochs(ei);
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
    GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
    Apost = Aux - full(adjacency(GF2, 'weighted'));
    Gpost = digraph(Apost);
    % 不扣除带宽（= 假设两阶段带宽互不影响）时，每个“已聚合副本”能否回传
    stD = 0; lostD = 0; stN = 0; lostN = 0;
    for t = 1:numel(cp)
        okD = maxflow(add_vnode_vedge_cloud(Gpost, cp(t), Cloud, N, num_layers, 1, inf), vs, vd);
        okN = maxflow(add_vnode_vedge_cloud(G,     cp(t), Cloud, N, num_layers, 1, inf), vs, vd);
        if okD == 0; stD = stD + 1; lostD = lostD + w(t); end
        if okN == 0; stN = stN + 1; lostN = lostN + w(t); end
    end
    tmp(ei, :) = [ep, mf1, numel(cp), numel(unique(mod(cp-1,N)+1)), stD, lostD, stN, lostN, ...
        S.client_num_HFLSnF_fix(ep, uidx), S.client_num_HFLSnF_los(ep, uidx)];
  end
  rows = [rows; repmat(util, numel(epochs), 1), tmp];
end

fid = fopen(fullfile(outdir, 'control_out.txt'), 'w');
fprintf(fid, 'util n meanAggClients meanGroupsP1 frozenGroups(deduct) lostClients(deduct) frozenGroups(noDeduct) lostClients(noDeduct)\n');
for ui = 1:numel(target_utils)
    m = rows(:,1) == target_utils(ui); sub = rows(m, :);
    fprintf(fid, '%.1f %d %.2f %.2f %.2f %.2f %.2f %.2f\n', target_utils(ui), size(sub,1), ...
        mean(sub(:,3)), mean(sub(:,5)), mean(sub(:,6)), mean(sub(:,7)), mean(sub(:,8)), mean(sub(:,9)));
    fprintf(fid, '   snapshots with any frozen group: deduct=%d  noDeduct=%d  of %d\n', ...
        nnz(sub(:,6) > 0), nnz(sub(:,8) > 0), size(sub,1));
    fprintf(fid, '   total clients stranded: deduct=%.0f  noDeduct=%.0f\n', sum(sub(:,7)), sum(sub(:,9)));
    fprintf(fid, '   saved client_num: fix mean=%.2f los mean=%.2f | aggClients mean=%.2f\n', ...
        mean(sub(:,10)), mean(sub(:,11)), mean(sub(:,3)));
end
fclose(fid);
disp('DONE');
