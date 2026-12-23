function test_milp_offline()
%TEST_MILP_OFFLINE 无需许可证，检查五份输入、已知最优的构造例及错误证据拒绝逻辑。
for name=["Metro","OPEN","USNET","Germany50","TA2"]
    [s,cap] = milp_inputs(name);
    [model,k] = milp_model(s,cap(:,:,1,1));
    assert(size(model.A,2)==numel(model.obj) && numel(k.y)==8);
end
% 三个节点，第二个是边缘，第三个是云。两个客户端同片聚合后通过一条单位弧到云。
s.num_of_nodes=3;
s.Cloud=3;
s.EdgeSet=2;
s.link_indices=[4;8];
cap=zeros(2,8);
cap(1,1)=1;
cap(2,2)=1;
[model,k]=milp_model(s,cap);
upper=milp_bounds(s,k);
assert(isequal(upper,[0;2*ones(7,1)]),'代表流只能从第二片到云。');
x=zeros(size(model.obj));
x(k.x)=1;
x(k.f(1))=1;
x(k.z(1))=1;
x(k.b(1))=2;
x(k.g(k.from==2 & k.to==5))=1;
x(k.g(2))=1;
x(k.h(2))=1;
x(k.y(1:2))=1;
% 全员且第一片无入云弧，独立已知最优目标为 16。
r=struct('status','OPTIMAL','objval',16,'objbound',16,'runtime',0,'mipgap',0,'x',x);
m=milp_simulation_times(s,milp_verify(s,model,k,r));
assert(m.Served==2 && m.Last==2 && m.Transport==132 && m.Groups==1 && m.Largest==2);
bad=r; bad.objbound=17; expect_reject(s,model,k,bad);
bad=r; bad.status='TIME_LIMIT'; expect_reject(s,model,k,bad);
bad=r; bad.x(k.g(2))=0; expect_reject(s,model,k,bad);
bad=r; bad.x(k.f(1))=0.5; expect_reject(s,model,k,bad);
% 空网络的相对间隙可以未定义，但绝对目标界必须闭合。
[model,k]=milp_model(s,zeros(2,8));
assert(all(milp_bounds(s,k)==0),'无回云路径的上界必须为零。');
r.x=zeros(size(model.obj)); r.objbound=0; r.objval=0; r.mipgap=Inf;
m=milp_simulation_times(s,milp_verify(s,model,k,r));
assert(m.Served==0 && m.Last==0 && m.Transport==100);
fprintf('MILP-OPT offline checks OK\n');
end

function expect_reject(s,model,k,r)
%EXPECT_REJECT 错误的状态、界或原始变量不得进入认证集合。
try
    milp_verify(s,model,k,r);
catch
    return
end
error('MILP:Test','损坏的解未被拒绝。');
end
