function m = milp_verify(s,model,k,r)
%MILP_VERIFY 将求解器返回的整数解逐项复核，允许无用环流，禁止重复注入。
assert(strcmp(r.status,'OPTIMAL'),'MILP:Status','求解器状态 %s。',r.status);
assert(all(isfield(r,{'x','objval','objbound','runtime'})),'缺少解或最优性界。');
assert(isscalar(r.runtime) && isfinite(r.runtime) && r.runtime>=0,'求解器计时无效。');
x = round(r.x(:));
assert(numel(x)==numel(model.obj) && all(isfinite(x)) && max(abs(x-r.x(:)))<=1e-5,...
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
assert(model.obj'*x==objective && abs(r.objval-objective)<=1e-5 && ...
    abs(r.objbound-objective)<=1e-5,'MILP:Bound','上下界未证明整数目标最优。');
% 零目标时相对间隙可能未定义，此时只依靠 OPTIMAL 和两端绝对界判断。
if objective~=0
    assert(isfield(r,'mipgap') && r.mipgap>=0 && r.mipgap<=1e-8,'MILP:Gap','相对间隙未闭合。');
end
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
