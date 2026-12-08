function test_single_solve
% Deterministic small-graph regression; no experiment batches are launched.
B=zeros(4,4,2); B(1,3,1)=1; B(2,3,1)=1; B(3,4,2)=1;
[g,c,l,m,d]=HFL_SnF_v5(B,[1 2],3,4,4,2);
assert(g==1 && c==2 && l==2 && isequal(sort(m{1}),[1 2]));
f=d.Edges.Flow(d.Computations(1,4:6)); assert(isequal(f(:)',[2 1 1]));
check(d,c,m); assert(d.SolverCalls==1);
B(3,4,2)=0;
[~,c,~,m,d]=HFL_SnF_v5(B,[1 2],3,4,4,2);
assert(d.MaxFlow==0); check(d,c,m);
B(3,4,2)=1;
[~,c,~,m,d]=HFL_SnF_v5(B,[1 2],[],4,4,2);
assert(d.MaxFlow==1 && isempty(c) && numel(d.DirectClients)==1); check(d,c,m);
[~,c,~,m,d]=HFL_SnF_v5(B,[],3,4,4,2);
assert(d.MaxFlow==0); check(d,c,m);
[~,c,~,m,d]=HFL_SnF_v5(B,1,3,4,4,2);
assert(d.MaxFlow==1 && sum(c)==0); check(d,c,m);
[~,c,~,m,d]=HFL_SnF_v5(B,[1 2],3,4,4,2,struct('ComputeCapacity',1));
assert(d.MaxFlow==1 && d.DissipationCost==0); check(d,c,m);
for penalty=[1 10 1000]
 [~,c,~,m,d]=HFL_SnF_v5(B,[1 2],3,4,4,2,struct('DissipationCost',penalty));
 assert(d.MaxFlow==2); check(d,c,m);
end
% Single time slice: ordinary cloud delivery remains counted.
B=zeros(3); B(1,3)=1;
[~,c,l,m,d]=HFL_SnF_v5(B,1,2,3,3,1);
assert(d.MaxFlow==1 && l==1 && isempty(d.Computations)); check(d,c,m);
% Two independent relay groups sharing one dissipation node.
B=zeros(7,7,2); B(1,5,1)=1; B(2,5,1)=1;
B(3,6,1)=1; B(4,6,1)=1; B(5,7,2)=1; B(6,7,2)=1;
[~,c,~,m,d]=HFL_SnF_v5(B,1:4,[5 6],7,7,2);
assert(d.MaxFlow==4 && isequal(c,[2 2])); check(d,c,m);
% A relay that is also a client.
[~,c,~,m,d]=HFL_SnF_v5(B,[1 2 5],5,7,7,2);
assert(d.MaxFlow==3); check(d,c,m);
disp('PASS single-solve deterministic scenarios');
end
function check(d,c,m)
assert(d.SolverCalls==1 && d.Valid);
assert(sum(c)+numel(d.DirectClients)==d.MaxFlow);
assert(isequal(c,cellfun(@numel,m)));
assert(numel(unique([m{:} d.DirectClients]))==d.MaxFlow);
for j=1:size(d.Computations,1)
 f=d.Edges.Flow(d.Computations(j,4:6));
 assert(all(f==0) || (f(1)>=2 && f(2)==1 && f(3)==f(1)-1));
end
end
