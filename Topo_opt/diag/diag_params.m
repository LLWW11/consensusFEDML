% diag_params.m
addpath('D:/1/1myworkcode/Topo_opt');
fid = fopen('D:/1/1myworkcode/Topo_opt/diag/params_out.txt', 'w');
S = load('D:/1/1myworkcode/Topo_opt/Result/fix6nodes/result-U-6fixedge_epoch200 .mat');
fprintf(fid, 'duration=%g mean_time_interval=%g num_layers=%d num_wave=%d TopoOption=%s\n', ...
    S.duration, S.mean_time_interval, S.num_layers, S.num_wave, S.TopoOption);
fprintf(fid, 'EdgeSet=%s Cloud=%s\n', mat2str(S.EdgeSet), mat2str(S.Cloud));

% 现实版 noSnF：容量矩阵仍按 8 层时隙生成，但流图只保留第 1 层（num_layers=1）
TopoOption='Metro'; N=38; Cloud=18; nw=5; mti=S.mean_time_interval; dur=S.duration; seed0=20260711;
EdgeSet=S.EdgeSet; L=8;
for util = [0.5 0.7 0.8]
  ag=0; kp=0; lose=0; wipe=0;
  parfor ep = 1:120
    rng(seed0+(ep-1), 'twister');
    [B0, ~, ~] = gen_random_tsmlg_v3(TopoOption, N, L, nw, 1-util, 'paired_exact', false, 1);
    [tt] = gen_tsmlg_time_axis_v1(L, mti); dl = tt(end)-tt(1);
    tB = zeros(N,N,L);
    while ~all(B0(:)==0)
        b = double(B0>=1); Idle = UpdataIdleTime_v3(b, tt, N, dl, L);
        tB = tB + double(Idle>=dur); B0 = B0 - b;
    end
    [~, ~, ~, ~] = deal(0);
    Aux = tsmlg2adj(tB, N, 1, inf); G = digraph(Aux);
    vs=N*1+1; vd=vs+1; CS=setdiff(1:N,Cloud);
    mf1 = maxflow(add_vnode_vedge_v2(G, CS, EdgeSet, N, 1, 1, inf), vs, vd);
    [gn, cn] = HFL_SnF_v5(tB, CS, EdgeSet, Cloud, N, 1);
    ag = ag + mf1; kp = kp + sum(cn);
    if gn < numel(EdgeSet) && mf1 > 0; lose = lose + 1; end
    if gn == 0 && mf1 > 0; wipe = wipe + 1; end
  end
  fprintf(fid, 'noSnF(1-layer graph) util=%.1f meanAgg=%.2f meanKept=%.2f ratio=%.3f lose=%d/120 wipe=%d/120\n', ...
      util, ag/120, kp/120, kp/ag, lose, wipe);
end

% 用精确参数重算，与保存值对齐程度
fprintf(fid, '\nrecompute with saved params (snF, 8 layers):\n');
for util = [0.7 0.8]
  j = find(S.total_util == util);
  okC = 0; okG = 0;
  for ep = 1:60
    rng(seed0+(ep-1), 'twister');
    [B0, ~, ~] = gen_random_tsmlg_v3(TopoOption, N, L, nw, 1-util, 'paired_exact', false, 1);
    [tt] = gen_tsmlg_time_axis_v1(L, mti); dl = tt(end)-tt(1);
    tB = zeros(N,N,L);
    while ~all(B0(:)==0)
        b = double(B0>=1); Idle = UpdataIdleTime_v3(b, tt, N, dl, L);
        tB = tB + double(Idle>=dur); B0 = B0 - b;
    end
    [gn, cn] = HFL_SnF_v5(tB, setdiff(1:N,Cloud), EdgeSet, Cloud, N, L);
    if gn == S.group_num_HFLSnF_fix(ep,j); okG = okG + 1; end
    if sum(cn) == S.client_num_HFLSnF_fix(ep,j); okC = okC + 1; end
  end
  fprintf(fid, '  util=%.1f exact group match %d/60, exact client match %d/60\n', util, okG, okC);
end
fclose(fid); disp('DONE');
