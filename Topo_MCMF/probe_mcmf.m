% probe_mcmf.m
fid = fopen('D:/1/1myworkcode/Topo_MCMF/probe_out.txt', 'w');
fprintf(fid, 'cwd=%s\n', pwd);
fprintf(fid, 'optim_toolbox=%d  intlinprog_exists=%d\n', ...
    license('test','optimization_toolbox'), exist('intlinprog','file') > 0);
% 同名遮蔽检查
for nm = {'HFL_SnF_v5','gen_random_tsmlg_v3','add_vnode_vedge_v2','mcmf_ssp','hopdist'}
    w = which(nm{1});
    fprintf(fid, 'which(%s) = %s\n', nm{1}, w);
end
% 三层次求解器依赖
fprintf(fid, 'deps: mcmf_ssp=%d hopdist=%d te_graph=%d solve_three_level=%d\n', ...
    exist('mcmf_ssp','file')>0, exist('hopdist','file')>0, ...
    exist('te_graph','file')>0, exist('solve_three_level','file')>0);
fclose(fid);
disp('DONE');
