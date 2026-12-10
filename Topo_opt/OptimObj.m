function value = OptimObj(group_number, client_number_per_group, gamma, layers, objMode, includeAggTime)
%OPTIMOBJ 拓扑局部搜索的优化目标（越大越好）。
%   objMode 选择优化目标，缺省为 'combine'（原有行为）：
%       'combine'    —— 参与人数归一化 - 总时间归一化
%       'clientonly' —— 只看参与人数（client_number_）
%       'timeonly'   —— 只看总时间（取负值，保证越大越好）
%   includeAggTime 控制总时间是否计入聚合时间，缺省 true（原有行为）；
%   置 false 时 time = 16*layers + 100，与 test1 中上报的传输时间一致。
%
%   旧调用方式 OptimObj(G, client_num, gamma, layers) 的结果与修改前完全一致。

if nargin < 5 || isempty(objMode)
    objMode = 'combine';
end
if nargin < 6 || isempty(includeAggTime)
    includeAggTime = true;
end

time1 = layers*16+100; %传输的时间

max_possible_clients = 37;
max_possible_time  = 200;

if isempty(client_number_per_group)
    time2 = group_number*2;
    client_number_ = 0;
else
    time2 = (group_number + max(client_number_per_group))*2; %聚合时间
    client_number_ = sum(client_number_per_group);
end

if ~includeAggTime
    time2 = 0; % 不计入聚合时间
end

time = time1+time2;

% 越大越好
% value = client_number_ /(time1+time2);  % 补充
% value = client_number_ + gamma/(time1+time2);
% value = 0.3*client_number_/max_possible_clients + 0.7*max_possible_time/time;
switch lower(char(objMode))
    case 'clientonly'
        value = client_number_; % 只看参与数量
    case 'timeonly'
        value = -time;          % 只看总时间（时间越小越大）
    case 'combine'
        value = client_number_/max_possible_clients - time/max_possible_time;
    otherwise
        error('OptimObj:unknownObjMode', '未知的 objMode: %s', char(objMode));
end

% 越小越好
% value = time1 +time2;