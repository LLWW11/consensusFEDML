function env = milp_solver_path()
%MILP_SOLVER_PATH 在本进程临时优先使用 Optimization Toolbox，释放 env 时恢复搜索路径。
env.before = which('intlinprog');
env.solver = env.before;
env.restore = [];
root = [fullfile(matlabroot,'toolbox','optim') filesep];
isNative = @(file) startsWith(file,root,'IgnoreCase',ispc);
if isNative(env.solver), return; end

% 同名示例可能排在前面。只选择本机 MATLAB 安装树中的原生实现。
files = which('intlinprog','-all');
if ischar(files), files=cellstr(files); end
native = find(isNative(files),1);
if isempty(native)
    folder = fullfile(root,'optim');
    assert(isfile(fullfile(folder,'intlinprog.m')),'MILP:Missing',...
        '未找到本机 Optimization Toolbox 的 intlinprog。当前命中 [%s]，期望目录 [%s]。',env.before,root);
else
    folder = fileparts(files{native});
end
previous = path;
env.restore = onCleanup(@() path(previous));
addpath(folder,'-begin');
clear intlinprog
env.solver = which('intlinprog');
assert(isNative(env.solver),'MILP:Shadow',...
    '原生求解器仍被遮蔽。原路径 [%s]，实际 [%s]，期望目录 [%s]，当前目录 [%s]。',...
    env.before,env.solver,root,pwd);
end
