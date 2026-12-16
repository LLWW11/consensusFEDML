% diag_xcheck.m
addpath('D:/1/1myworkcode/Topo_opt');
fid = fopen('D:/1/1myworkcode/Topo_opt/diag/xcheck_out.txt', 'w');
S = load('D:/1/1myworkcode/Topo_opt/Result/fix6nodes/result-U-6fixedge_epoch200 .mat');
TopoOption='Metro'; L=8; N=38; nw=5; Cloud=18; mti=100; dur=200; seed0=20260711;
EdgeSet = S.EdgeSet;
for util = [0.7 0.8]
  j = find(S.total_util == util);
  for ep = 1:4
    [gS, cS, ~] = varParaHFL_TSMLG_v10(TopoOption, L, N, nw, util, EdgeSet, Cloud, ...
        mti, dur, seed0 + (ep-1), 'paired_exact');
    % gS / cS 为 1x3 cell：1=动态选边, 3=固定边缘
    fprintf(fid, 'util=%.1f ep=%d  varPara fixed: gn=%d cn=%d | dyn: gn=%d cn=%d || saved fix: %d/%d  saved los: %d/%d\n', ...
        util, ep, gS{1,3}, sum(cS{1,3}), gS{1,1}, sum(cS{1,1}), ...
        S.group_num_HFLSnF_fix(ep,j), S.client_num_HFLSnF_fix(ep,j), ...
        S.group_num_HFLSnF_los(ep,j), S.client_num_HFLSnF_los(ep,j));
  end
end
fclose(fid); disp('DONE');
