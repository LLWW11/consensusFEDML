% diag_decompose.m
addpath('D:/1/1myworkcode/Topo_opt');
outdir = 'D:/1/1myworkcode/Topo_opt/diag';
TopoOption = 'Metro'; num_layers = 8; num_wave = 5; Cloud = 18; N = 38;
mean_time_interval = 100; duration = 200;
EdgeSet = [7 8 9 12 20 27]; base_seed = 20260711;
targets = [0.6 0.7 0.8]; epochs = 1:200;
nS = numel(targets) * numel(epochs);
R = zeros(nS, 8); % ui ep copies aloneOK starvedByAll starvedByPhase1 cellsUsed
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
    G = digraph(Aux); vs = N*num_layers + 1; vd = vs + 1;
    G1 = add_vnode_vedge_v2(G, CS, EdgeSet, N, num_layers, 1, inf);
    [~, GF1] = maxflow(G1, vs, vd);
    [x, ~] = find(GF1.Edges.EndNodes == vd);
    cp = GF1.Edges.EndNodes(x, 1); w = GF1.Edges.Weight(x); cp = cp(w > 0); w = w(w > 0);
    GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
    Apost = Aux - full(adjacency(GF2, 'weighted'));
    Gpost = digraph(Apost);
    aloneOK = 0; stAll = 0; stP1 = 0;
    for t = 1:numel(cp)
        e = cp(t);
        a = maxflow(add_vnode_vedge_cloud(G, e, Cloud, N, num_layers, 1, inf), vs, vd);       % 只用这一条
        b = maxflow(add_vnode_vedge_cloud(Gpost, e, Cloud, N, num_layers, 1, inf), vs, vd);   % 扣除 phase1 后
        if a > 0; aloneOK = aloneOK + 1; end
        if b == 0; stAll = stAll + 1; if a > 0; stP1 = stP1 + 1; end; end
    end
    R(k, :) = [ui, ep, numel(cp), aloneOK, stAll, stP1, nnz(total_B(:)), sum(total_B(:))];
end
fid = fopen(fullfile(outdir, 'decompose_out.txt'), 'w');
fprintf(fid, 'util copiesMean aloneReachable(a) failedAfterPhase1(b) ofWhichHadPathAlone\n');
for ui = 1:numel(targets)
    m = R(:,1) == ui; s = R(m, :);
    fprintf(fid, '%.1f %.2f %.2f %.2f %.2f  (snapshots=200, capacity=%.0f)\n', targets(ui), ...
        mean(s(:,3)), mean(s(:,4)), mean(s(:,5)), mean(s(:,6)), mean(s(:,8)));
end
fclose(fid);
disp('DONE');
