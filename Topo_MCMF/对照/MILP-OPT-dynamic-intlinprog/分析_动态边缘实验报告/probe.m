function probe()
%PROBE 对四个高负载分组分别抽取十二个首次未增员快照，比较四种策略。
here=fileparts(mfilename('fullpath'));
root=fileparts(here);
code=fullfile(fileparts(fileparts(root)),'动态边缘','Topo_MCMF_Dynamic_V2');
addpath(code,'-begin');
rng(2412,'twister');
tasks={};
for name=["Germany50","TA2"]
    f=load(fullfile(root,'OPT-2','inputs',name+".mat"));
    t=readtable(fullfile(here,'pool.csv'),'TextType','string');
    for u=[7 8]
        s=t(t.Topology==name & round(10*t.U)==u,:);
        picks=randperm(height(s),12);
        for j=picks
            r=s.Round(j);
            assert(f.topology_seed_matrix(r,u)==s.Seed(j));
            B=zeros(f.num_of_nodes,f.num_of_nodes,8);
            B(f.link_indices(:)+(0:7)*f.num_of_nodes^2)=double(f.link_capacity(:,:,r,u));
            adj=zeros(f.num_of_nodes);adj(f.link_indices)=1;
            tasks{end+1}=struct('B',B,'adj',adj,'cloud',f.Cloud,'fixed',f.FixedSet,...
                'pool',f.EdgeSet,'row',s(j,:)); %#ok<AGROW>
        end
    end
end
% 直接执行配对回放，包含首次调用的开销。保留基准结果并报告替代解的原始得分。
pool=parpool('Processes',4);
guard=onCleanup(@() delete(pool)); %#ok<NASGU>
out=cell(size(tasks));
parfor i=1:numel(tasks)
    out{i}=one_case(tasks{i});
    fprintf('replayed %d\n',i);
end
writetable(vertcat(out{:}),fullfile(here,'pilot.csv'));
end

function row=one_case(a)
%ONE_CASE 独立修改一个参数或从初始集合重排，固定新增预算为两个。
row=a.row;
clients=setdiff(1:size(a.B,1),a.cloud);
o=dynamic_mcmf_options();
[b,~,stats]=solve_dynamic_relay_mcmf(a.B,clients,a.fixed,a.cloud,a.adj,o);
assert(strcmp(stats.Stop,'no_gain') && stats.Accepted==0 && b.Served==row.V2Served && b.MaxLayer==row.V2Last);
assert(stats.UpperAll==row.UpperAll && stats.LocalCalls==row.VLocalCalls);
row.BaseSec=stats.TotalSeconds;
row.BaseCalls=stats.LocalCalls;
for mode=["Wide","Path","Rank","Pair"]
    t=tic;
    if mode=="Wide" || mode=="Path"
        v=o;
        if mode=="Wide",v.TopCandidates=12;else,v.DynamicPathsPerLayer=3;end
        [sol,~,d]=solve_dynamic_relay_mcmf(a.B,clients,a.fixed,a.cloud,a.adj,v);
        row.(mode+"Calls")=d.LocalCalls;
    else
        if mode=="Rank"
            pick=stats.Trace{1}.Top(1:min(end,2));
        else
            pick=greedy_pair(a,clients,stats.Trace{1}.Top);
        end
        assert(~isempty(pick) && numel(setdiff(pick,a.fixed))<=2);
        row.(mode+"IDs")=strjoin(string(pick),'-');
        sol=solve_fixed_relay_mcmf(a.B,clients,[a.fixed(:)' pick(:)'],a.cloud,[],o.Fixed);
    end
    row.(mode+"Sec")=toc(t);
    row.(mode+"P")=sol.Served;
    row.(mode+"D")=sol.MaxLayer;
    assert(9*sol.Served-sol.MaxLayer<=9*row.P2-row.D2);
end
end

function pick=greedy_pair(a,clients,top)
%GREEDY_PAIR 两次选择加入后放宽接入最大流最高的节点，原排序前列优先破同分。
n=size(a.B,1);
G=te_graph(a.B,n,8,1,1,numel(clients)+numel(a.pool),0);
nodes=reshape(1:G.NT,n,8);
reach=isfinite(distances(flipedge(digraph(G.From,G.To,[],G.NT)),nodes(a.cloud,:)));
live=reshape(any(reach,1),n,8);
candidates=setdiff(a.pool,a.fixed);
candidates=candidates(any(live(candidates,:),2));
candidates=unique([top(:)' candidates(:)'],'stable');
pick=[];
for j=1:min(2,numel(candidates))
    scores=zeros(size(candidates));
    for h=1:numel(candidates)
        edges=[a.fixed(:)' pick candidates(h)];
        outlets=nodes(edges,:);
        scores(h)=relay_access_count(G,clients,G.Cap,outlets(live(edges,:)),numel(clients),0);
    end
    [~,pos]=max(scores);
    pick(end+1)=candidates(pos); %#ok<AGROW>
    candidates(pos)=[];
end
end
