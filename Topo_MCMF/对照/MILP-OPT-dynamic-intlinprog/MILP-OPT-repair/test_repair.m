function test_repair(legacy,small)
%TEST_REPAIR 核对清单，测试两种建模、断点恢复与四个真实待补任务，输出使用临时目录。
if nargin<1, legacy=false; end
if nargin<2, small=false; end
[base,jobs]=repair_plan();
assert(height(base)==40000 && numel(jobs)==3165);
temp=tempname;mkdir(temp);
env=milp_solver_path(); %#ok<NASGU>
% 小图中两个客户端都可交付，但第一个时间片链路断开，最优应为 2 人第 2 片。
s=struct('num_of_nodes',3,'num_layers',8,'Cloud',3,'EdgeSet',[1 2],...
    'FixedSet',1,'Budget',2,'link_indices',[2;7]);
cap=zeros(2,8,'uint8');cap(:,2)=1;
[model,k]=milp_model(s,cap);
[v,~,flags]=repair_probe(s,model,k,2,1,legacy);
assert(isempty(v) && all(flags==-2));
[~,m]=repair_probe(s,model,k,2,2,legacy);
assert(m.Served==2 && m.Last==2);
job=struct('key','toy','s',s,'cap',cap,'lo',1,'hi',17,'upper',2);
file=fullfile(temp,'toy.mat');
a=repair_one(job,file,legacy);
assert(a.done && a.lo==16,a.error);
b=repair_one(job,file,legacy);
assert(isequaln(a,b));
fprintf('PLAN OK, toy OK, legacy=%d\n',legacy);
if small, return; end
for j=1:numel(jobs)
    t=jobs{j};
    if ~strcmp(t.s.TopoOption,'OPEN'), continue; end
    fprintf('Testing %s\n',t.key);
    f=fullfile(temp,[t.key '.mat']);
    r=repair_one(t,f,legacy);
    assert(r.done,r.error);
    fprintf('%s score=%g wall=%.3f\n',t.key,r.lo,r.seconds);
end
fprintf('CHECK OK %s\n',temp);
end
