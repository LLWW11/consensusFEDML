function budget = milp_budget()
%MILP_BUDGET 仅读取入口所在工程的配置，工作进程通过结构体接收预算。
budget=str2double(strtrim(fileread(fullfile(fileparts(mfilename('fullpath')),'budget.txt'))));
assert(isequal(budget,2) || isequal(budget,Inf),'非法新增节点预算。');
end
