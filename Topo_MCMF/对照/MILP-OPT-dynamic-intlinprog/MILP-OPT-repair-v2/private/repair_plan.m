function [base,jobs] = repair_plan()
%REPAIR_PLAN 严格按独立复核后的联合目标上下界筛选，不使用原服务器的通过标志。
root=fileparts(fileparts(mfilename('fullpath')));
a=load(fullfile(root,'repair_inputs.mat'));
warm=load(fullfile(root,'witnesses.mat'));
assert(isequal(warm.ids(:),a.sampleIds(:)) && nnz(warm.proof)==5);
base=array2table(a.base,'VariableNames',a.fields);
names=cellfun(@(s) string(s.TopoOption),a.settings(:));
base.Topology=names(base.Topo);
assert(height(base)==40000 && isequal(names,["Metro";"OPEN";"USNET";"Germany50";"TA2"]));
assert(isequal(base.Round,repmat((1:1000)',40,1)) && all(base.Seed==20260710+base.Round));
assert(isequal(base.U,repmat(repelem((1:8)'/10,1000),5,1)) && isequal(base.Topo,repelem((1:5)',8000)));
assert(all(base.Lo2<=base.Hi2 & base.LoAll<=base.HiAll & base.Lo2<=base.LoAll & base.Hi2<=base.HiAll));
assert(all((base.Lo2==base.Hi2)==base.Exact2 & (base.LoAll==base.HiAll)==base.ExactAll));
assert(nnz(~base.Exact2)==1942 && nnz(~base.ExactAll)==1223);
assert(isequal(find(~base.Exact2 | ~base.ExactAll),a.sampleIds(:)) && numel(a.sampleIds)==2126);
jobs=cell(3165,1);
j=0;
for z=1:numel(a.sampleIds)
    i=a.sampleIds(z);
    s=a.settings{base.Topo(i)};
    assert(base.Clients(i)==s.num_of_nodes-1 && s.num_layers==8);
    cap=a.capacities{z};
    assert(isequal(size(cap),[numel(s.link_indices),8]) && isa(cap,'uint8'));
    for arm=["2","All"]
        if base.("Exact"+arm)(i), continue; end
        s.Budget=Inf;
        if arm=="2", s.Budget=2; end
        key=sprintf('OPT-%s_%s_u%d_r%04d',char(arm),s.TopoOption,round(10*base.U(i)),base.Round(i));
        j=j+1;
        jobs{j}=struct('schema',1,'key',key,'id',i,'arm',char(arm),'seed',base.Seed(i),...
            's',s,'cap',cap,'lo',base.("Lo"+arm)(i),'hi',base.("Hi"+arm)(i),'upper',base.UpperAll(i));
        column=1+double(arm=="All");
        jobs{j}.initial=warm.vectors{z,column};
        jobs{j}.proof=warm.proof(z,column);
        jobs{j}.offlineSec=warm.offlineSec(z,column);
    end
end
assert(j==3165 && numel(unique(cellfun(@(x) string(x.key),jobs)))==j);
% 离线已有证据的任务先入库，再轮换不同拓扑，避免同时提交四十个大图难例。
rank=zeros(j,1);
for n=1:5
    ix=find(cellfun(@(t) base.Topo(t.id)==n,jobs));
    cost=cellfun(@(t) 1000*(ceil(t.hi/9)>ceil(t.lo/9))+t.hi-t.lo,jobs(ix));
    [~,order]=sort(cost);
    rank(ix(order))=(1:numel(ix))';
end
rank(cellfun(@(t)t.proof>0,jobs))=0;
[~,order]=sort(rank);
jobs=jobs(order);
end
