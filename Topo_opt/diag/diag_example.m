% diag_example.m
addpath('D:/1/1myworkcode/Topo_opt');
fid = fopen('D:/1/1myworkcode/Topo_opt/diag/example_out.txt', 'w');
TopoOption = 'Metro'; N = 38; Cloud = 18; L = 8; nw = 5;
mti = 100; dur = 200; seed0 = 20260711; util = 0.8;
EdgeSet = [7 8 9 12 20 27];
found = false;
for ep = 1:200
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
  [mf1, GF1] = maxflow(add_vnode_vedge_v2(G, CS, EdgeSet, N, L, 1, inf), vs, vd);
  [x, ~] = find(GF1.Edges.EndNodes == vd);
  cp = GF1.Edges.EndNodes(x,1); w = GF1.Edges.Weight(x); cp = cp(w>0); w = w(w>0);
  GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
  Aused = full(adjacency(GF2, 'weighted'));
  Apost = Aux - Aused; Gpost = digraph(Apost);
  for t = 1:numel(cp)
      e = cp(t); lay = floor((e-1)/N)+1; node = mod(e-1, N)+1;
      a = maxflow(add_vnode_vedge_cloud(G, e, Cloud, N, L, 1, inf), vs, vd);
      b = maxflow(add_vnode_vedge_cloud(Gpost, e, Cloud, N, L, 1, inf), vs, vd);
      if a > 0 && b == 0
          fprintf(fid, 'EXAMPLE epoch=%d util=%.1f mf1=%d\n', ep, util, mf1);
          fprintf(fid, 'edge node=%d at layer=%d had %d clients; alone it CAN reach cloud, but after phase-1 deduction it CANNOT\n', node, lay, w(t));
          [~, pth] = maxflow(add_vnode_vedge_cloud(G, e, Cloud, N, L, 1, inf), vs, vd);
          P = shortestpath(pth, e, vd);
          fprintf(fid, 'phase-2 route on FULL graph: %s\n', mat2str(P));
          for k = 1:numel(P)-1
              u = P(k); v = P(k+1);
              fprintf(fid, '  link %d(%d)->%d(%d): capacity_used_by_p1=%g  remaining=%g\n', ...
                  mod(u-1,N)+1, floor((u-1)/N)+1, mod(v-1,N)+1, floor((v-1)/N)+1, Aused(u,v), Apost(u,v));
          end
          [x2, ~] = find(GF1.Edges.EndNodes(:,2) == vd);
          fprintf(fid, 'all phase-1 aggregated copies: %s (weights %s)\n', mat2str(cp'), mat2str(w'));
          found = true; break;
      end
  end
  if found; break; end
end
if ~found; fprintf(fid, 'no strict starvation example found in 200 epochs\n'); end
fclose(fid); disp('DONE');
