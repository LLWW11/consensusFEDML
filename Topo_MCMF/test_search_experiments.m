function test_search_experiments
%TEST_SEARCH_EXPERIMENTS 在临时目录验证两组全配置、续跑、配对和图表导出。
root = tempname;
fprintf('测试目录 %s\n',root);
fa = test_Ablation(3,root,0,2);
fb = test_Sensitivity(3,root,0,2);
a = load(fa); b = load(fb);
assert(numel(a.snapshots)==24 && numel(b.snapshots)==3);
assert(b.s.PathIndex(2)==b.s.BeamIndex(5) && numel(b.s.ID)==12);
for k = 1:numel(a.snapshots)
    r = a.snapshots{k};
    m = r.Metrics;
    assert(m(1).MaxFlowCalls==0 && m(1).UplinkCandidates==0 && m(1).Served==r.Greedy);
    assert(all([m(2:5).Served]>=r.Greedy));
    assert(isequal(sort([m(5).ClientMap{:}]),sort([m(6).ClientMap{:}])));
    assert(m(6).MaxLayer<=m(5).MaxLayer && m(6).GroupCount>=m(5).GroupCount);
end
for i = 1:3
    x = a.snapshots{i,6}; y = b.snapshots{i};
    assert(isequal(x.Time,y.Time) && x.Seed==y.Seed);
    assert(isequal(rmfield(x.Metrics(3:5),'SolverRuntime'),...
        rmfield(y.Metrics([9 1 5]),'SolverRuntime')));
end
for data = {a,b}
    for item = data{1}.snapshots(:)'
        m = item{1}.Metrics;
        assert(all([m.AggregationTime]==0) && isequal([m.TotalTime],[m.TransportTime]));
        assert(isequal([m.TransportTime],100+16*[m.MaxLayer]));
    end
end
% 更改批大小应被拒绝，恢复同配置时原始计时也应完全保留。
try
    test_Sensitivity(3,root,0,1);
    error('未拒绝不匹配配置');
catch e
    assert(strcmp(e.identifier,'Metro:SettingsMismatch'));
end
again = load(test_Sensitivity(3,root,0,2));
assert(isequal(again,b));
for file = {fa,fb}
    [t,p] = analyze_search_experiments(file{1});
    isA = strcmp(file{1},fa);
    assert(height(t)==24+72*isA && height(p)==132+556*isA);
    folder = fileparts(file{1});
    assert(height(readtable(fullfile(folder,'summary.csv')))==height(t));
    assert(height(readtable(fullfile(folder,'paired.csv')))==height(p));
    for ext = ["fig","png","pdf"]
        files = dir(fullfile(folder,"*."+ext));
        assert(numel(files)==4+isA && all([files.bytes]>0));
    end
end
fprintf('通过全部测试，覆盖 180 次调度求解。\n');
end
