% diag_phase2_starvation.m
% 目的：1) 判定 MATLAB maxflow 返回的 GF 权重是"流量"还是"剩余容量"；
%       2) 量化两阶段算法中"第一阶段占用带宽导致第二阶段边缘无法回传云"的出现频率。
addpath('D:/1/1myworkcode/Topo_opt');
outdir = 'D:/1/1myworkcode/Topo_opt/diag';
if ~exist(outdir, 'dir'); mkdir(outdir); end
fid = fopen(fullfile(outdir, 'phase2_diag_out.txt'), 'w');
t0 = tic;

% ---------------- T1: 语义判定 ----------------
Gt = digraph([1;1;2], [2;3;3], [2;2;5]);
[mf_t, GFt] = maxflow(Gt, 1, 3);
fprintf(fid, 'T1 mf=%d G_w=%s GF_w=%s nE_G=%d nE_GF=%d\n', mf_t, ...
    mat2str(Gt.Edges.Weight'), mat2str(GFt.Edges.Weight'), ...
    height(Gt.Edges), height(GFt.Edges));

% ---------------- T2: 饥饿实验 ----------------
TopoOption = 'Metro';
num_layers = 8; num_wave = 5; Cloud = 18;
[~, adj_mat, Nc] = gen_random_tsmlg_v3(TopoOption, 38, num_layers, num_wave, 0.5, 'paired_exact');
Cand = Gen_Candidate_EdgeSet(adj_mat, Cloud, Nc, 1, 4, 2);
ClientSet = setdiff(1:Nc, Cloud);
ES_list = {[7 8 9 12 20 27], Cand};
ES_name = {'fixed6', 'candidate'};
utils = [0.1 0.3 0.5 0.7 0.8];
seeds = 1:6;
L = num_layers; N = Nc; vs = N*L+1; vd = vs+2-1;

fprintf(fid, '\nT2 header: case util seed eset edgeCnt aggCopies aggEdges mf1 phase2_groups sum_cnum candFail resFail bothFail nanCnt zeroRes\n');
for ui = 1:numel(utils)
    util = utils(ui);
    for si = seeds
        for ei = 1:2
            ES = ES_list{ei};
            rng(1000*ui + si);
            B = gen_random_tsmlg_v3(TopoOption, N, L, num_wave, 1-util, 'paired_exact', false, 1);
            [gn, cn, ml, ~] = HFL_SnF_v5(B, ClientSet, ES, Cloud, N, L);

            Aux = tsmlg2adj(B, N, L, inf);
            G = digraph(Aux);
            G1 = add_vnode_vedge_v2(G, ClientSet, ES, N, L, 1, inf);
            [mf1, GF1] = maxflow(G1, vs, vd);
            [x, ~] = find(GF1.Edges.EndNodes == vd);
            aggCopies = GF1.Edges.EndNodes(x, 1);
            wts = GF1.Edges.Weight(x);
            aggCopies = aggCopies(wts > 0);
            GF2 = rmnode(GF1, vd); GF2 = rmnode(GF2, vs);
            Aused = full(adjacency(GF2, 'weighted'));
            nanCnt = nnz(isnan(Aused));
            Apost = Aux - Aused;
            Gpost = digraph(Apost);

            aggEdges = unique(mod(aggCopies-1, N) + 1);
            candFail = 0; resFail = 0; bothFail = 0;
            for k = 1:numel(aggCopies)
                e = aggCopies(k);
                mfC = maxflow(add_vnode_vedge_cloud(G, e, Cloud, N, L, 1, inf), vs, vd);
                mfR = maxflow(add_vnode_vedge_cloud(Gpost, e, Cloud, N, L, 1, inf), vs, vd);
                if mfC == 0; candFail = candFail + 1; end
                if mfR == 0; resFail = resFail + 1; end
                if mfC > 0 && mfR == 0; bothFail = bothFail + 1; end
            end
            zeroRes = nnz(Apost(Aux > 0 & isfinite(Aux)) == 0);
            fprintf(fid, 'T2 %s %.1f %d %s %d %d %d %d %d %d %d %d %d %d %d\n', ...
                ES_name{ei}, util, si, ES_name{ei}, numel(ES), numel(aggCopies), ...
                numel(aggEdges), mf1, gn, sum(cn), candFail, resFail, bothFail, nanCnt, zeroRes);
        end
    end
end
fprintf(fid, 'elapsed=%.1fs\n', toc(t0));
fclose(fid);
disp('DONE');
