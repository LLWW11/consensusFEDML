% diag_nosnf.m
addpath('D:/1/1myworkcode/Topo_opt');
fid = fopen('D:/1/1myworkcode/Topo_opt/diag/nosnf_out.txt', 'w');
TopoOption='Metro'; N=38; Cloud=18; nw=5; mti=100; dur=200; seed0=20260711;
EdgeSet=[7 8 9 12 20 27];
for L = [1 8]
  for util = [0.5 0.7 0.8]
    nKeep = 0; nWipe = 0; sumAgg = 0; sumKeep = 0;
    for ep = 1:60
      rng(seed0 + (ep-1), 'twister');
      [B0, ~, ~] = gen_random_tsmlg_v3(TopoOption, N, L, nw, 1-util, 'paired_exact', false, 1);
      [tt] = gen_tsmlg_time_axis_v1(L, mti); dl = tt(end)-tt(1);
      tB = zeros(N,N,L);
      while ~all(B0(:)==0)
          b = double(B0>=1); Idle = UpdataIdleTime_v3(b, tt, N, dl, L);
          tB = tB + double(Idle>=dur); B0 = B0 - b;
      end
      CS = setdiff(1:N, Cloud);
      Aux = tsmlg2adj(tB, N, L, inf); G = digraph(Aux);
      vs = N*L+1; vd = vs+1;
      [mf1, ~] = maxflow(add_vnode_vedge_v2(G, CS, EdgeSet, N, L, 1, inf), vs, vd);
      [gn, cn] = HFL_SnF_v5(tB, CS, EdgeSet, Cloud, N, L);
      sumAgg = sumAgg + mf1; sumKeep = sumKeep + sum(cn);
      if gn < 6 && mf1 > 0; nKeep = nKeep + 1; end
      if gn == 0 && mf1 > 0; nWipe = nWipe + 1; end
    end
    fprintf(fid, 'layers=%d util=%.1f  meanAgg=%.2f meanKept=%.2f ratio=%.3f  snapshotsLosingGroup=%d/60 fullyWiped=%d/60\n', ...
        L, util, sumAgg/60, sumKeep/60, sumKeep/sumAgg, nKeep, nWipe);
  end
end
fclose(fid); disp('DONE');
