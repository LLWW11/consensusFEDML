function validate_width()
%VALIDATE_WIDTH 在未参与首组对照的触发样本上独立验证候选数 8 与 12。
here=fileparts(mfilename('fullpath'));
root=fileparts(here);
addpath(fullfile(fileparts(fileparts(root)),'动态边缘','Topo_MCMF_Dynamic_V2'),'-begin');
t=readtable(fullfile(here,'paired.csv'),'TextType','string');
p=readtable(fullfile(here,'pilot.csv'),'TextType','string');
keys={'Topology','Round','Seed','U'};
t=t(t.VStop=="no_gain" & t.Slack>=5 & ~ismember(t(:,keys),p(:,keys)),:);
assert(height(t)==2109);
rng(2413,'twister');
t=t(randperm(height(t),100),[keys {'V2Served','V2Last','UpperAll','VLocalCalls','P2','D2','Accepted'}]);
tasks=cell(1,height(t));
for name=unique(t.Topology)'
    f=load(fullfile(root,'OPT-2','inputs',name+".mat"));
    adj=zeros(f.num_of_nodes);adj(f.link_indices)=1;
    for i=find(t.Topology==name)'
        u=round(t.U(i)*10);r=t.Round(i);
        assert(f.topology_seed_matrix(r,u)==t.Seed(i));
        B=zeros(f.num_of_nodes,f.num_of_nodes,8);
        B(f.link_indices(:)+(0:7)*f.num_of_nodes^2)=double(f.link_capacity(:,:,r,u));
        tasks{i}=struct('B',B,'adj',adj,'cloud',f.Cloud,'fixed',f.FixedSet,'row',t(i,:));
    end
end
pool=parpool('Processes',4);
guard=onCleanup(@() delete(pool)); %#ok<NASGU>
rows=cell(size(tasks));
parfor i=1:numel(tasks)
    rows{i}=test_widths(tasks{i},i);
    if mod(i,10)==0,fprintf('sample %d\n',i);end
end
writetable(vertcat(rows{:}),fullfile(here,'validation.csv'));
end

function row=test_widths(a,i)
%TEST_WIDTHS 交替执行顺序并重新核查基线；保留原始结果供外部择优。
row=a.row;
clients=setdiff(1:size(a.B,1),a.cloud);
o=dynamic_mcmf_options();
for w=circshift([4 8 12],mod(i,3))
    o.TopCandidates=w;
    [s,~,d]=solve_dynamic_relay_mcmf(a.B,clients,a.fixed,a.cloud,a.adj,o);
    if w==4
        assert(strcmp(d.Stop,'no_gain') && d.Accepted==row.Accepted && s.Served==row.V2Served && s.MaxLayer==row.V2Last);
        assert(d.UpperAll==row.UpperAll && d.LocalCalls==row.VLocalCalls);
    end
    assert(9*s.Served-s.MaxLayer<=9*row.P2-row.D2);
    k="W"+string(w);
    row.(k+"P")=s.Served;
    row.(k+"D")=s.MaxLayer;
    row.(k+"Sec")=d.TotalSeconds;
    row.(k+"Calls")=d.LocalCalls;
end
end
