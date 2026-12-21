function test_dynamic_mcmf()
%TEST_DYNAMIC_MCMF 用小图和已知 TA2 快照验证增员、保底、剪枝、预算及检查点。
o=dynamic_mcmf_options();
% 只有 3 号点能接收来自 1、2 的客户端并把代表流送到 4 号云。
B=zeros(4); B(1,3)=1; B(2,3)=1; B(3,4)=1;
adj=B+B';
[b,a,d]=solve_dynamic_relay_mcmf(B,1:3,2,4,adj,o);
assert(a.Served==1 && b.Served==3 && d.Certified && d.Trace{1}.Added==3);
check_flow(B,b,1:3,4);
% 全员直返、无人可达、局部预算为零都必须保持原解。
[full,a,d]=solve_dynamic_relay_mcmf(B,1:3,3,4,adj,o);
assert(full.Served==3 && isequaln(full,a) && d.PrecheckCalls==0);
[empty,a,d]=solve_dynamic_relay_mcmf(zeros(4),1:3,3,4,adj,o);
assert(empty.Served==0 && isequaln(empty,a) && d.UpperAll==0);
limited=o; limited.MaxDynamicFlowCalls=0;
[b,a,d]=solve_dynamic_relay_mcmf(B,1:3,2,4,adj,limited);
assert(isequaln(b,a) && d.LocalCalls==0 && strcmp(d.Stop,'budget'));
% 两条可选上云路径，验证多路径参数不会影响结果的可行性。
more=o; more.DynamicPathsPerLayer=2; more.MaxFinalists=2;
B(3,1)=1; B(1,4)=1;
[b,a,d]=solve_dynamic_relay_mcmf(B,1:3,2,4,double(B+B'>0),more);
assert(b.Served>=a.Served && d.LocalCalls<=more.MaxDynamicFlowCalls);
check_flow(B,b,1:3,4);

s=metro_network_settings(struct('Topology','TA2','NumLayers',8));
clients=setdiff(1:s.NumNodes,s.Cloud);
for seed=[20260987 20260711 20260712 20260714]
    [B,adj]=metro_snapshot(s,.8,8,200,seed);
    [b,a,d]=solve_dynamic_relay_mcmf(B,clients,s.EdgeSet,s.Cloud,adj,o);
    check_flow(B,a,clients,s.Cloud);
    check_flow(B,b,clients,s.Cloud);
    assert(b.Served>=a.Served && b.Served<=d.UpperAll);
    assert(d.LocalCalls<=o.MaxDynamicFlowCalls && d.Iterations<=o.MaxIterations);
    if seed==20260987
        assert(a.Served==62 && b.Served==63 && d.UpperFixed==62 && d.UpperAll==63);
        assert(d.Trace{1}.UseCut && d.Trace{1}.Viable==42 && isequal(d.Trace{1}.Top,64));
        assert(d.WaitPruned>=2);
        fprintf('TA2 20260987: %d -> %d, local MF %d, wait pruned %d\n', ...
            a.Served,b.Served,d.LocalCalls,d.WaitPruned);
    elseif seed==20260711
        assert(~d.Trace{1}.UseCut && d.Swaps>0);
    elseif seed==20260712
        assert(d.Iterations==2 && d.Accepted>=1);
    end
end
% 模拟仅检查点已同步的情况。临时目录唯一，避免改写用户归档。
parent=tempname(); first=fullfile(parent,'first'); second=fullfile(parent,'second');
file=test_U_dynamic('OPEN',1,first,0,o);
v=load(file);
assert(isequal(size(v.dynamic.Served),[1 8]) && height(v.summary)==8);
target=fullfile(second,'Topo_OPEN');
mkdir(target);
copyfile(fullfile(first,'Topo_OPEN','checkpoints'),fullfile(target,'checkpoints'));
wrong=o; wrong.TopCandidates=o.TopCandidates+1;
caught=false;
try
    test_U_dynamic('OPEN',1,second,0,wrong);
catch err
    if ~strcmp(err.identifier,'Dynamic:Mismatch'), rethrow(err); end
    caught=true;
end
assert(caught,'未拒绝错误的参数。');
file=test_U_dynamic('OPEN',1,second,0,o);
restored=load(file);
assert(isequaln(v.stats,restored.stats) && isequaln(v.dynamic,restored.dynamic));
assert(isequal(file,test_U_dynamic('OPEN',1,second,0,o)));
disp('Dynamic MCMF: all tests passed.');
end

function check_flow(B,sol,clients,cloud)
%CHECK_FLOW 独立核查活跃组的回云路径、接入流守恒、名单唯一性及链路容量。
n=size(B,1); L=size(B,3); M=numel(clients);
G=te_graph(B,n,L,1,1,M+numel(sol.RelaySet),0);
assert(all(sol.IngressFlow>=0 & sol.UplinkFlow>=0));
assert(all(sol.IngressFlow+sol.UplinkFlow<=G.Cap));
ids=[sol.ClientMap{:}];
assert(numel(ids)==sol.Served && numel(unique(ids))==sol.Served && all(ismember(ids,clients)));
assert(isequal(cellfun(@numel,sol.ClientMap),sol.Counts));
supply=zeros(G.NT,1); supply(ids)=1;
reserved=zeros(size(G.Cap));
for k=find(sol.Counts>0)
    p=sol.UplinkPathEdges{k}(:);
    port=sol.RelaySet(k)+(sol.ReadyLayer(k)-1)*n;
    assert(G.From(p(1))==port && all(G.From(p(2:end))==G.To(p(1:end-1))));
    assert(G.To(p(end))==cloud+(sol.ArrivalLayer(k)-1)*n);
    supply(port)=supply(port)-sol.Counts(k);
    reserved(p)=reserved(p)+1;
end
balance=accumarray(G.From,sol.IngressFlow,[G.NT,1])-accumarray(G.To,sol.IngressFlow,[G.NT,1]);
assert(isequal(reserved,sol.UplinkFlow) && isequal(balance,supply));
end
