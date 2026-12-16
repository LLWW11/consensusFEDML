% audit_arms.m
% 审计 result-U-6fixedge_epoch200 .mat 的四个 HFL 实验臂：
%   HFL-SnF-fixed / HFL-SnF-dyn / HFL-noSnF-fixed / HFL-noSnF-dyn
% 1) 直接看保存值：组数、人数、零组快照分布、各臂差异
% 2) 复现同一批种子，统计"第一阶段聚合了客户端、第二阶段没能上云"的边缘
addpath('D:/1/1myworkcode/Topo_opt');
fid = fopen('D:/1/1myworkcode/Topo_opt/diag/arms_out.txt', 'w');
S = load('D:/1/1myworkcode/Topo_opt/Result/fix6nodes/result-U-6fixedge_epoch200 .mat');
utils = S.total_util; E = numel(S.EdgeSet);
fprintf(fid, 'EdgeSet=%s  epoch_num=%d\n', mat2str(S.EdgeSet), S.epoch_num);

arms = struct( ...
  'name', {'HFL-SnF-fix','HFL-SnF-dyn','HFL-noSnF-fix','HFL-noSnF-dyn'}, ...
  'g', {'group_num_HFLSnF_fix','group_num_HFLSnF_los','group_num_HFLnoSnF_fix','group_num_HFLnoSnF_los'}, ...
  'c', {'client_num_HFLSnF_fix','client_num_HFLSnF_los','client_num_HFLnoSnF_fix','client_num_HFLnoSnF_los'});

fprintf(fid, '\n[A] 保存值（200 epoch 统计）util arm meanGroups zeroGroupsSnap meanClients maxClients\n');
for ui = 1:numel(utils)
  for a = 1:4
    g = S.(arms(a).g)(:, ui); c = S.(arms(a).c)(:, ui);
    fprintf(fid, 'A %.1f %s %.2f %d %.2f %d\n', utils(ui), arms(a).name, mean(g), ...
        nnz(g == 0), mean(c), max(c));
  end
end

% 保存的 actual_c2e_map 是否保留了"被丢弃的组"的痕迹
if isfield(S, 'actual_c2e_map_HFLSnF')
  m = S.actual_c2e_map_HFLSnF;
  fprintf(fid, '\n[B] actual_c2e_map_HFLSnF size=%s class=%s\n', mat2str(size(m)), class(m));
  k = m{1,1};
  fprintf(fid, '    inner size=%s\n', mat2str(size(k)));
  inner = k{1};
  fprintf(fid, '    inner{1} size=%s class=%s\n', mat2str(size(inner)), class(inner));
end

fprintf(fid, '\n[C] 复现同一批种子，逐臂统计第二阶段未能上云的边缘\n');
fprintf(fid, 'C header: util arm snapshots relaysAgg(tot) relaysStrand(tot) clientsStrand(tot) worseSnapshots ratio\n');
TopoOption='Metro'; N=38; Cloud=18; nw=5; mti=S.mean_time_interval; dur=S.duration; seed0=20260711; Lf=8;
EdgeSet = S.EdgeSet; CS = setdiff(1:N, Cloud);
for arm = 1:2   % 1=fix, 2=dyn（动态臂的 EdgeSet 来自保存结果，这里用它复现）
  for ui = 1:numel(utils)
    util = utils(ui);
    if arm == 2
      es = S.DynEdgeSet{1, ui};   % 逐个 snapshot 不同，这里只做示意：取第一个
    end
  end
end

% 详细：固定臂（EdgeSet 已知）逐快照测量
for ui = 1:numel(utils)
  util = utils(ui);
  totAgg = 0; totStr = 0; totCl = 0; worse = 0;
  nS = 200;
  parfor ep = 1:nS
    rng(seed0 + (ep - 1), 'twister');
    [B0, ~, ~] = gen_random_tsmlg_v3(TopoOption, N, Lf, nw, 1-util, 'paired_exact', false, 1);
    [tt] = gen_tsmlg_time_axis_v1(Lf, mti); dl = tt(end) - tt(1);
    tB = zeros(N, N, Lf);
    while ~all(B0(:) == 0)
        b = double(B0 >= 1); Idle = UpdataIdleTime_v3(b, tt, N, dl, Lf);
        tB = tB + double(Idle >= dur); B0 = B0 - b;
    end
    Aux = tsmlg2adj(tB, N, Lf, inf); G = digraph(Aux);
    vs = N*Lf + 1; vd = vs + 1;
    [~, GF1] = maxflow(add_vnode_vedge_v2(G, CS, EdgeSet, N, Lf, 1, inf), vs, vd);
    [x, ~] = find(GF1.Edges.EndNodes == vd);
    cp = GF1.Edges.EndNodes(x,1); w = GF1.Edges.Weight(x); cp = cp(w>0); w = w(w>0);
    GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
    Gpost = digraph(Aux - full(adjacency(GF2, 'weighted')));
    aggRelays = unique(mod(cp-1, N)+1);   % 第一阶段确实吃进了客户端的边缘
    str = 0; cl = 0;
    for k = 1:numel(cp)
        if maxflow(add_vnode_vedge_cloud(Gpost, cp(k), Cloud, N, Lf, 1, inf), vs, vd) == 0
            str = str + 1; cl = cl + w(k);
        end
    end
    totAgg = totAgg + numel(aggRelays); totStr = totStr + str; totCl = totCl + cl;
    if str > 0; worse = worse + 1; end
  end
  fprintf(fid, 'C %.1f HFL-SnF-fix %d %d %d %d %d %.3f\n', util, 200, totAgg, totStr, totCl, worse, totStr/max(totAgg,1));
end
fclose(fid); disp('DONE');
