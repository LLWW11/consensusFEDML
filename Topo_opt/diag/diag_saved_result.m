% diag_saved_result.m
addpath('D:/1/1myworkcode/Topo_opt');
fid = fopen('D:/1/1myworkcode/Topo_opt/diag/saved_result_out.txt', 'w');
files = {'D:/1/1myworkcode/Topo_opt/Result/fix6nodes/result-U-6fixedge_epoch200 .mat', ...
         'D:/1/1myworkcode/Topo_opt/Result/fix6nodes/result-U-6fixedge_epoch200_corrected.mat'};
for fi = 1:numel(files)
    if ~exist(files{fi}, 'file'); fprintf(fid, 'MISSING %s\n', files{fi}); continue; end
    S = load(files{fi});
    fprintf(fid, 'FILE %s\n', files{fi});
    fn = fieldnames(S);
    fprintf(fid, '  fields: %s\n', strjoin(fn', ', '));
    if isfield(S, 'total_util'); fprintf(fid, '  total_util=%s\n', mat2str(S.total_util)); end
    for name = {'group_num_HFLSnF_los','client_num_HFLSnF_los','enum_HFLSnF_los','cnum_HFLSnF_los'}
        n = name{1};
        if isfield(S, n)
            v = S.(n);
            fprintf(fid, '  %s size=%s min=%g max=%g nnz0=%d\n', n, mat2str(size(v)), min(v(:)), max(v(:)), nnz(v == 0));
        end
    end
    if isfield(S, 'group_num_HFLSnF')
        g = S.group_num_HFLSnF; c = S.client_num_HFLSnF;
        zero_groups = 0; partial = 0; tot = 0;
        for k = 1:numel(g)
            gk = g{k}; ck = c{k};
            if iscell(gk); gk = gk{1}; ck = ck{1}; end
            used = nnz(ck > 0);
            tot = tot + 1;
            if gk == 0 && used > 0; zero_groups = zero_groups + 1; end
            if gk > 0 && gk < used; partial = partial + 1; end
        end
        fprintf(fid, '  snapshots=%d fully_starved=%d partially_starved=%d\n', tot, zero_groups, partial);
    end
end
fclose(fid);
disp('DONE');
