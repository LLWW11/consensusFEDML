% diag_phase2_real.m
% 用 varParaHFL_TSMLG_v10 的真实前端（时隙多层图 + 空闲时间累积）构造 capacity 矩阵，
% 再统计：第一阶段吃掉的带宽是否导致第二阶段某些"已聚合客户端"的边缘节点无法回传到云。
addpath('D:/1/1myworkcode/Topo_opt');
outdir = 'D:/1/1myworkcode/Topo_opt/diag';
fid = fopen(fullfile(outdir, 'phase2_real_out.txt'), 'w');
t0 = tic;

TopoOption = 'Metro';
num_layers = 8; num_wave = 5; Cloud = 18; N = 38;
mean_time_interval = 100; duration = 200;
EdgeSet_fixed = [7 8 9 12 20 27];
utils = [0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8];
seeds = 1:8;

fprintf(fid, 'nw util seed lay acc_cap mf1 groups_after_p1 groups_kept starved_edges lost_clients cap1_links consumed_all\n');
for nw = [1 5]
  for ui = 1:numel(utils)
    util = utils(ui);
    for si = seeds
        seed = 20260711 + si;
        rng(seed, 'twister');
        [B0, ~, ~] = gen_random_tsmlg_v3(TopoOption, N, num_layers, nw, 1-util, 'paired_exact', false, 1);
        [time] = gen_tsmlg_time_axis_v1(num_layers, mean_time_interval);
        deadline = time(end) - time(1);
        total_B = zeros(N, N, num_layers);
        acc_iter = 0;
        while ~all(B0(:) == 0)
            binB = double(B0 >= 1);
            [Idle] = UpdataIdleTime_v3(binB, time, N, deadline, num_layers);
            AuxTSML = Idle >= duration;
            total_B = total_B + double(AuxTSML);
            B0 = B0 - binB;
            acc_iter = acc_iter + 1;
        end

        [gn, cn, ml, ~] = HFL_SnF_v5(total_B, setdiff(1:N, Cloud), EdgeSet_fixed, Cloud, N, num_layers);

        Aux = tsmlg2adj(total_B, N, num_layers, inf);
        G = digraph(Aux);
        vs = N*num_layers + 1; vd = vs + 1;
        G1 = add_vnode_vedge_v2(G, setdiff(1:N, Cloud), EdgeSet_fixed, N, num_layers, 1, inf);
        [mf1, GF1] = maxflow(G1, vs, vd);
        [x, ~] = find(GF1.Edges.EndNodes == vd);
        copies = GF1.Edges.EndNodes(x, 1); w = GF1.Edges.Weight(x);
        copies = copies(w > 0);
        GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
        Apost = Aux - full(adjacency(GF2, 'weighted'));
        Gpost = digraph(Apost);
        nodeIds = unique(mod(copies - 1, N) + 1);

        starved = 0; lost = 0;
        for k = 1:numel(copies)
            e = copies(k);
            mfR = maxflow(add_vnode_vedge_cloud(Gpost, e, Cloud, N, num_layers, 1, inf), vs, vd);
            if mfR == 0
                starved = starved + 1;
                lost = lost + w(k);
            end
        end
        consumed_all = nnz(Apost(Aux > 0 & isfinite(Aux)) == 0);
        cap1 = nnz(total_B == 1);
        fprintf(fid, '%d %.1f %d %d %d %d %d %d %d %d %d %d\n', ...
            nw, util, si, num_layers, sum(total_B(:)), mf1, numel(nodeIds), gn, ...
            starved, lost, cap1, consumed_all);
    end
  end
end
fprintf(fid, 'elapsed=%.1fs\n', toc(t0));
fclose(fid);
disp('DONE');
