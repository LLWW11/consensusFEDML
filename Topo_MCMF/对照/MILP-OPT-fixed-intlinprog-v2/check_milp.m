function params = check_milp(reserved)
%CHECK_MILP 检查 MATLAB 原生整数规划工具箱，使用真实规模的 TA2 快照试算。
if nargin>=1 && ~isempty(reserved) && ~isequal(reserved,1)
    error('MILP:Threads','第五参数仅保留兼容性，请填 [] 或 1，使用第四参数控制进程数。');
end
env = milp_solver_path();
solver = env.solver;
if ~isempty(env.restore)
    fprintf('主进程临时调整 intlinprog 路径 [%s] -> [%s]\n',env.before,solver);
end
assert(license('test','Optimization_Toolbox'),'MILP:Missing',...
    '需要有效的 MATLAB Optimization Toolbox 许可。');
% R2023b 及更早版本和移除 legacy 的版本不传 Algorithm 属性。
params = struct('solver',solver,'algorithms',{{'default','reordered'}},...
    'RelativeGapTolerance',0,'AbsoluteGapTolerance',0,'MaxTime',60,'MaxNodes',Inf);
options = optimoptions('intlinprog');
if isprop(options,'Algorithm') && strcmpi(options.Algorithm,'highs')
    params.algorithms = {'highs','legacy'};
end
[s,cap] = milp_inputs('TA2');
row = milp_solve(s,cap(:,:,1,1),params,64*9-1);
assert(row.ok,'MILP:Preflight','TA2 自检失败 %s %s',row.status,row.message);
fprintf('MATLAB %s | %s | %s | TA2 OK\n',version,solver,row.algorithm);
end
