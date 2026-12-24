function [model,k] = milp_model(s,capacity)
%MILP_MODEL 建立八时间片的稀疏整数规划。列编号同时用于解码和复核。
n = s.num_of_nodes;
T = s.num_layers;
N = n*T;
clients = setdiff(1:n,s.Cloud)';
edges = s.EdgeSet(:);
M = numel(clients);
Q = numel(edges);
assert(isequal(size(capacity),[numel(s.link_indices) T]));
% 使用 MATLAB 列优先链路编号。同片通信，跨片只允许原地等待。
[link,t,c] = find(double(capacity));
[a,b] = ind2sub([n n],s.link_indices(link));
wait = (1:N-n)';
k.from = [a(:)+n*(t-1);wait];
k.to = [b(:)+n*(t-1);wait+n];
k.cap = [c;(M+Q)*ones(numel(wait),1)];
k.cloud = s.Cloud+(0:T-1)'*n;
k.clients = clients;
k.ready = reshape(edges+(0:T-1)*n,[],1);
E = numel(k.cap);
R = Q*T;
% x 参与，f 接入，g 回云，z 启用，b 收集人数，h 到云股数，y 截止前缀。
k.x = (1:M)';
k.f = M+(1:E)';
k.g = M+E+(1:E)';
k.z = M+2*E+(1:R)';
k.b = M+2*E+R+(1:R)';
k.h = M+2*E+2*R+(1:T)';
k.y = M+2*E+2*R+T+(1:T)';
V = k.y(end);
model.obj = zeros(V,1);
model.obj(k.x) = T+1;
model.obj(k.y) = -1;
model.lb = zeros(V,1);
model.ub = [ones(M,1);min(M,k.cap);min(Q,k.cap);ones(R,1);...
    M*ones(R,1);Q*ones(T,1);ones(T,1)];
% 接入保留云中转语义。代表流到云后即结束，不能从云出发。
model.ub(k.g(ismember(k.from,k.cloud))) = 0;
id = (1:E)';
rr = (1:R)';
tt = (1:T)';
% 两类流各自守恒。每个非空组在同一节点同一时间片产生一股代表流。
ingress = sparse([clients;k.from;k.to;k.ready],[k.x;k.f;k.f;k.b],...
    [ones(M,1);-ones(E,1);ones(E,1);-ones(R,1)],N,V);
uplink = sparse([k.ready;k.from;k.to;k.cloud],[k.z;k.g;k.g;k.h],...
    [ones(R,1);-ones(E,1);ones(E,1);-ones(T,1)],N,V);
shared = sparse([id;id],[k.f;k.g],1,E,V);
once = sparse(repmat((1:Q)',T,1),k.z,1,Q,V);
lower = sparse([rr;rr],[k.z;k.b],[ones(R,1);-ones(R,1)],R,V);
upper = sparse([rr;rr],[k.b;k.z],[ones(R,1);-M*ones(R,1)],R,V);
arrive = sparse([tt;tt],[k.h;k.y],[ones(T,1);-Q*ones(T,1)],T,V);
% y(t+1)<=y(t)，前缀长度在最优解中等于最后到云时间片，零交付时为零。
p = (1:T-1)';
prefix = sparse([p;p],[k.y(2:end);k.y(1:end-1)],[ones(T-1,1);-ones(T-1,1)],T-1,V);
% 有效不等式约束收集时刻，避免线性松弛中将收集推迟到截止以后。
ready = sparse([rr;rr],[k.z;repelem(k.y,Q)],[ones(R,1);-ones(R,1)],R,V);
model.A = [ingress;uplink;shared;once;lower;upper;arrive;prefix;ready];
model.rhs = [zeros(2*N,1);k.cap;ones(Q,1);zeros(3*R+2*T-1,1)];
model.sense = [repmat('=',2*N,1);repmat('<',numel(model.rhs)-2*N,1)];
% 每个物理节点最多在一个时间片聚合。由此对新增端口求和就是新增节点数。
k.isNew = repmat(~ismember(edges,s.FixedSet),T,1);
if isfinite(s.Budget)
    budgetRow = sparse(1,V);
    budgetRow(k.z(k.isNew)) = 1;
    model.A = [model.A;budgetRow];
    model.rhs(end+1,1) = s.Budget;
    model.sense(end+1,1) = '<';
end
end
