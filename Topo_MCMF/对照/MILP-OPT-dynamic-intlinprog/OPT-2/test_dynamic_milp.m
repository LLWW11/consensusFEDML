function test_dynamic_milp()
%TEST_DYNAMIC_MILP 覆盖仅自接入、共享容量、零交付、预算区分和固定回归。不写正式目录。
params=check_milp();
[s,cap]=milp_inputs('Metro');
% 四个互不相通的候选各有一条独立到云弧。最多新增两个时应恰好交付三人。
a=s; a.num_of_nodes=5; a.EdgeSet=1:4; a.FixedSet=1; a.Cloud=5;
a.link_indices=(21:24)';
c=zeros(4,8); c(:,1)=1;
for pair=[0 1;2 3;Inf 4]'
    a.Budget=pair(1);
    r=milp_solve(a,c,params);
    assert(r.ok && r.metrics.Served==pair(2) && r.metrics.Last==1 && r.metrics.NewCount==pair(2)-1);
end
% 将已知超预算的解用预算 2 回放，必须拒绝。
a.Budget=2;
[m,k]=milp_model(a,c);
r.x=zeros(size(m.obj));r.x(r.indices)=double(r.values);
rejected=false;
try
    milp_verify(a,m,k,r);
catch
    rejected=true;
end
assert(rejected,'超预算解未被拒绝。');
r=milp_solve(a,zeros(size(c)),params);
assert(r.ok && r.metrics.Served==0 && r.metrics.Transport==100 && isempty(r.metrics.Edges));
% 两个客户端经一次聚合共用单条入云弧，固定节点自身仍能参与。
a.num_of_nodes=3; a.Cloud=3; a.FixedSet=2; a.EdgeSet=[1 2]; a.link_indices=[4;8];
c=zeros(2,8); c(1,1)=1; c(2,2)=1;
r=milp_solve(a,c,params);
assert(r.ok && r.metrics.Served==2 && r.metrics.Last==2 && r.metrics.Groups==1);
% 在扩展候选池上设置零预算，核对已复核的固定最优目标。
s.Budget=0;
r=milp_solve(s,cap(:,:,1,1),params);
assert(r.ok && r.metrics.NewCount==0 && r.metrics.Objective==9*s.FixedOpt.Served(1,1)-s.FixedOpt.Last(1,1));
fprintf('Dynamic constraints and zero-budget regression OK.\n');
end
