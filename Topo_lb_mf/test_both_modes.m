function test_both_modes
B=zeros(5,5,2); B(1:3,4,1)=1;
r=compare_single_solve(B,1:3,4,5,5,2);
assert(~r.maxflow.Detail.Valid && r.maxflow.Detail.RawMaxFlow>0 && r.maxflow.Detail.MaxFlow==0);
assert(r.constrained.Detail.Valid && r.constrained.Detail.MaxFlow==0);
B(4,5,2)=1;
r=compare_single_solve(B,1:3,4,5,5,2);
assert(r.constrained.Detail.MaxFlow==3);
% Instrument actual solver entries, not just the reported SolverCalls field.
for method={'maxflow','constrained'}
 profile clear; profile on;
 HFL_SnF_v5(B,1:3,4,5,5,2,struct('Method',method{1}));
 profile off; info=profile('info'); names={info.FunctionTable.FunctionName};
 if strcmp(method{1},'maxflow'), target='digraph.maxflow'; else, target='intlinprog'; end
 idx=find(strcmp(names,target));
 if isempty(idx) && strcmp(method{1},'maxflow'), idx=find(strcmp(names,'maxflow')); end
 assert(~isempty(idx),'test:Profile','Solver missing from profiler');
 assert(sum([info.FunctionTable(idx).NumCalls])==1);
end
B=zeros(7,7,3); B(1,5,1)=1; B(2,5,1)=1;
B(5,6,2)=1; B(3,6,2)=1; B(6,7,3)=1;
[~,c,~,m,d]=HFL_SnF_v5(B,[1 2 3],[5 6],7,7,3);
assert(d.Valid && d.MaxFlow==3 && isequal(sort(d.ActiveEdgeSet),[5 6]));
assert(sum(c)==3 && numel(unique([m{:}]))==3);
% Empty candidate and zero-coverage initial states must not fail search.
[edges,count,d]=LocalSearch_EdgeSet_v4(zeros(3),zeros(3),3,[1 2],3,1,1,4,2);
assert(isempty(edges) && count==0 && d.Valid);
% Original project data.
a=load('C:/Users/22242/Desktop/dynEdge_dynU_origin/tsml.mat','TSML_BdwMat');
r=compare_single_solve(a.TSML_BdwMat,setdiff(1:38,18),[6 9 20],18,38,3);
assert(r.constrained.Detail.Valid);
% Integration smoke test with deterministic random input.
rng(7);
[g,c,l,m,e]=varParaHFL_TSMLG_v10('6node',3,6,2,0.4,[2 5],4,100,1);
assert(numel(c{1})==numel(e{1}) && numel(c{3})==numel(e{3}));
assert(sum(c{1})==numel([m{1}{:}]));
[~,count,d]=LocalSearch_EdgeSet_close_v4(zeros(3),zeros(3),3,[1 2],3,1,1,4,2);
assert(count==0 && d.Valid);
% Nonuniform penalties do not alter graph capacities/connectivity.
B=zeros(4,4,2); B(1:2,3,1)=1; B(3,4,2)=1;
[net1,~,~,~,~]=add_vnode_vedge_dissipation(B,[1 2],3,4,4,2);
[net2,~,~,~,~]=add_vnode_vedge_dissipation(B,[1 2],3,4,4,2,struct('DissipationCost',[2;3;7;9]));
assert(isequal(net1(:,[1 2 3 5]),net2(:,[1 2 3 5])));
[~,~,~,~,d]=HFL_SnF_v5(B,[1 2],3,4,4,2,struct('DissipationCost',[2;3;7;9]));
assert(d.Valid && d.DissipationCost==7);
for method={'constrained','maxflow'}
 [~,~,~,~,d]=HFL_SnF_v5(B,[1 2],[],4,4,2,struct('Method',method{1}));
 assert(d.Valid && d.MaxFlow==1);
end
disp('PASS both methods, profiler call counts, hierarchy, empty search, original data');
end
