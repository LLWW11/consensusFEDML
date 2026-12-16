% diag_verify.m
addpath('D:/1/1myworkcode/Topo_opt');
fid = fopen('D:/1/1myworkcode/Topo_opt/diag/verify_out.txt', 'w');
S = load('D:/1/1myworkcode/Topo_opt/Result/fix6nodes/result-U-6fixedge_epoch200 .mat');
fprintf(fid, 'EdgeSet=%s num_layers=%d num_wave=%d epoch_num=%d\n', mat2str(S.EdgeSet), S.num_layers, S.num_wave, S.epoch_num);
TopoOption = 'Metro'; N = 38; Cloud = 18; L = S.num_layers; mti = 100; dur = 200; seed0 = 20260711;
for ep = 1:5
  for j = [7 8]
    util = S.total_util(j);
    rng(seed0 + (ep-1), 'twister');
    [B0, ~, ~] = gen_random_tsmlg_v3(TopoOption, N, L, S.num_wave, 1-util, 'paired_exact', false, 1);
    [tt] = gen_tsmlg_time_axis_v1(L, mti); dl = tt(end)-tt(1);
    tB = zeros(N,N,L);
    while ~all(B0(:)==0)
        b = double(B0>=1);
        Idle = UpdataIdleTime_v3(b, tt, N, dl, L);
        tB = tB + double(Idle>=dur);
        B0 = B0 - b;
    end
    [gn, cn] = HFL_SnF_v5(tB, setdiff(1:N,Cloud), S.EdgeSet, Cloud, N, L);
    fprintf(fid, 'util=%.1f ep=%d  recomputed: gn=%d sumcn=%d  | saved fix: gn=%d cn=%d  | saved los: gn=%d cn=%d\n', ...
        util, ep, gn, sum(cn), S.group_num_HFLSnF_fix(ep,j), S.client_num_HFLSnF_fix(ep,j), ...
        S.group_num_HFLSnF_los(ep,j), S.client_num_HFLSnF_los(ep,j));
  end
end
fclose(fid); disp('DONE');
