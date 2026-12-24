function m = milp_verify(s,model,k,v)
%MILP_VERIFY 只验证整数可行性并解码。最优性由补算入口的上下界收敛另行判定。
x = round(v(:));
assert(numel(x)==numel(model.obj) && all(isfinite(x)) && max(abs(x-v(:)))<=1e-5,...
    'MILP:Integer','整数误差或变量维度异常。');
assert(all(x>=model.lb & x<=model.ub),'变量越界。');
eq = model.sense=='=';
residual = model.A*x-model.rhs;
assert(all(residual(eq)==0) && all(residual(~eq)<=0),'MILP:Feasible','整数解未通过线性约束。');
% 从物理弧重新累计净流量，不依赖建模时守恒式的行号。
N = s.num_of_nodes*s.num_layers;
f = x(k.f); g = x(k.g);
z = x(k.z); counts = x(k.b); arrival = x(k.h);
assert(all(f+g<=k.cap) && ~any(g(ismember(k.from,k.cloud))),'容量或代表流吸收规则异常。');
net = [k.from;k.to];
assert(isequal(accumarray([net;k.ready],[f;-f;counts],[N 1]),...
    accumarray(k.clients,x(k.x),[N 1])),'客户端守恒异常。');
assert(isequal(accumarray([net;k.cloud],[g;-g;arrival],[N 1]),...
    accumarray(k.ready,z,[N 1])),'代表流守恒异常。');
Q = numel(s.EdgeSet);
assert(isequal(counts>0,z>0) && all(sum(reshape(z,Q,[]),2)<=1),'组数或聚合时刻异常。');
P = sum(x(k.x));
D = max([0;find(arrival)]);
assert(P==sum(counts) && sum(z)==sum(arrival) && (P==0)==(D==0));
assert(isequal(x(k.y),double((1:s.num_layers)'<=D)),'截止时间片不一致。');
objective = (s.num_layers+1)*P-D;
assert(model.obj'*x==objective,'目标与整数解不符。');
m.Served = P;
m.Last = D;
m.Groups = sum(z);
% 按物理编号独立检查本轮实际启用集合，保留收集片、人数及到云股数。
[active,slot]=find(reshape(z,Q,[]));
m.Edges = reshape(s.EdgeSet(active),1,[]);
m.Ready = slot(:)';
m.Counts = reshape(counts(z>0),1,[]);
m.Arrivals = arrival(:)';
m.Added = setdiff(m.Edges,s.FixedSet);
m.NewCount = numel(m.Added);
assert(m.NewCount<=s.Budget && numel(unique(m.Edges))==m.Groups,'MILP:Budget','新增边缘预算或唯一性不满足。');
m.Largest = max([0;counts]);
m.Objective = objective;
end
