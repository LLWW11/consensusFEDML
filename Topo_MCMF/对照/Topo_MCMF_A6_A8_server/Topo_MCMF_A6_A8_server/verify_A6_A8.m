function verify_A6_A8
%VERIFY_A6_A8 独立自测，不依赖历史实验或主目录。所有新结果保存在临时目录。
test_mechanisms();
root = tempname;
file = test_A6_A8('Metro',2,root,0,1);
d = load(file);
assert(numel(d.snapshots)==16 && ~d.s.MinimizeMaxLayer);
for j=1:numel(d.snapshots)
    r = d.snapshots{j};
    m = r.Metrics;
    assert(isequal([m.ID],["A6","A7","A8"]) && all([m.MCMFCalls]==1));
    assert(~m(1).ContinuedAtBound && m(1).TimePrunes==0 && m(1).TieImprovements==0);
    assert(all([m.MaxLayer]<=[m.ReservedMaxLayer]));
    assert(isequal([m.TransportTime],100+16*[m.MaxLayer]));
end
folder = fileparts(file);
assert(height(readtable(fullfile(folder,'summary.csv')))==27);
assert(height(readtable(fullfile(folder,'paired.csv')))==18);
% 相同配置完整复用计时，批次定义改变时必须拒绝混跑。
again = test_A6_A8('Metro',2,root,0,1);
assert(isequaln(d,load(again)));
try
    test_A6_A8('Metro',2,root,0,2);
    error('未拒绝不同的检查点配置。');
catch err
    assert(strcmp(err.identifier,'A68:SettingsMismatch'));
end
[paired,runtime] = compare_A6_A8(file,[]);
assert(height(paired)==18 && height(runtime)==27);
fprintf('A6-A8 独立验证通过，临时结果位于 %s\n',root);
end

function test_mechanisms()
%TEST_MECHANISMS 覆盖同人数破同分、早停、剪枝、人数优先、空预约和断网。
B = zeros(3,3,3);
B(1,2,:) = 1;
B(2,3,:) = 1;
% 全层可到云。原评分选最后一层，时间评分或束搜索应选第 1 层。
base = solve_case(B,1:2,2,false,false);
a6 = solve_case(B,1:2,2,true,false);
a7 = solve_case(B,1:2,2,false,true);
a8 = solve_case(B,1:2,2,true,true);
assert(isequal([base.MaxLayer a6.MaxLayer a7.MaxLayer a8.MaxLayer],[3 1 1 1]));
assert(a7.Search.ContinuedAtBound && a7.Search.TieImprovements==1);
assert(~a8.Search.ContinuedAtBound && a8.Search.MaxFlowCalls==2);
% 只有第 2、3 层可回云。到达第 2 层后剪掉同层或更晚的同人数方案。
B(2,3,1) = 0;
m = solve_case(B,1:2,2,false,true);
assert(m.MaxLayer==2 && m.Search.TimePrunes>0 && m.Served==2);
% 路径越早能交付的人越少，必须保留较晚的两人方案。
B(2,3,1) = 1;
B(1,2,1:2) = 0;
for k = 1:3
    m = solve_case(B,1:2,2,k~=2,k~=1);
    assert(m.Served==2 && m.MaxLayer==3);
end
% 仅一个客户端，晚到预约空闲。代理指标须保留该预约，实际指标须剔除。
B = zeros(3,3,3);
B(1,3,1) = 1;
B(1,2,1) = 1;
B(2,3,3) = 1;
m = solve_case(B,1,[1 2],true,false);
assert(m.GroupCount==1 && m.MaxLayer==1 && m.ReservedMaxLayer==3);
m = solve_case(zeros(3,3,3),1:2,2,true,true);
assert(m.Served==0 && m.ReservedMaxLayer==0 && m.MaxLayer==0 && m.Search.MaxFlowCalls==2);
end

function m = solve_case(B,clients,relays,greedy,beam)
%SOLVE_CASE 求解三节点算例，验证容量、组数、可用客户端及单次接入约束。
opt = struct('BeamWidth',12,'PathsPerLayer',2,'MinimizeMaxLayer',false, ...
    'GreedyTimeAware',greedy,'BeamTimeAware',beam);
m = a68.solve_fixed_relay_mcmf(B,clients,relays,3,[],opt);
G = a68.te_graph(B,3,size(B,3),1,1,numel(clients)+numel(relays),0);
assert(all(m.IngressFlow+m.UplinkFlow<=G.Cap) && m.MCMFCalls==1);
ids = [m.ClientMap{:}];
assert(numel(ids)==m.Served && numel(unique(ids))==m.Served && all(ismember(ids,clients)));
assert(m.GroupCount==nnz(m.Counts) && m.MaxLayer==max([0 m.ArrivalLayer(m.Counts>0)]));
end
