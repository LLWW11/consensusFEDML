function verify_dynamic_replay(folder,workers)
%VERIFY_DYNAMIC_REPLAY 五拓扑八档三轮回放测试，测试目录独立于千轮正式结果。
if nargin<1, folder=fullfile(fileparts(mfilename('fullpath')),'Results','Smoke_120'); end
if nargin<2, workers=Inf; end
files=test_U_dynamic([],3,folder,workers);
before=cell(1,numel(files));
for i=1:numel(files)
    before{i}=load(files(i));
end
% 再次启动必须完全恢复原始计时与映射，不能隐式重算。
again=test_U_dynamic([],3,folder,0);
total=zeros(1,6);
for i=1:numel(files)
    d=load(again(i));
    assert(isequaln(d,before{i}),'恢复前后数据不一致。');
    a=d.fixed; b=d.dynamic;
    assert(isequal(size(a.Served),[3 8]) && all(b.Seconds>=a.Seconds,'all'));
    assert(all(a.Seconds>0,'all') && all(isfinite(b.Seconds),'all'));
    T=readtable(strrep(files(i),'.mat','.csv'));
    assert(height(T)==8 && max(abs(T.DynamicServed-mean(b.Served,1)'))<1e-9);
    for k=1:24
        trace=d.stats(k);
        assert(trace.SearchServed>=a.Served(k) && trace.SearchServed<=d.settings.NumNodes-1);
        assert(all(trace.Accepted<=trace.Attempts));
        assert(isequal(a.Relays{k},d.settings.EdgeSet));
        assert(issorted(b.Relays{k}) && all(ismember(b.Relays{k},trace.Candidates)));
        for x={a,b}
            arm=x{1};
            counts=cellfun(@numel,arm.Map{k});
            assert(isequal(arm.Counts{k},counts) && sum(counts)==arm.Served(k));
            assert(numel(counts)==numel(arm.Relays{k}) && nnz(counts)==arm.Groups(k));
            assert(arm.TransportTime(k)==100+16*arm.MaxLayer(k));
            assert(arm.AggregationTime(k)==2*(max([0 counts])+nnz(counts)));
            assert(arm.TotalTime(k)==arm.AggregationTime(k)+arm.TransportTime(k));
        end
        total=total+[1 b.Served(k)>a.Served(k) b.Served(k)<a.Served(k) trace.Accepted];
    end
end
% 无链路时初始空组会全部移除，最终映射应为空。
z=two_stage_clientonly(zeros(3,3,8),[0 1 0;1 0 1;0 1 0],1,3);
assert(z.Dynamic.Served==0 && isempty(z.Dynamic.Relays));
fprintf('PASS snapshots=%d wins=%d losses=%d Open=%d Swap=%d Close=%d\n',total);
end
