function prepare_dynamic_inputs()
%PREPARE_DYNAMIC_INPUTS 仅在原仓库生成五份独立输入，服务器无需运行。
root=fileparts(mfilename('fullpath'));
parent=fileparts(root);
fixed=fullfile(parent,'MILP-OPT-fixed-intlinprog-v2');
v2=fullfile(fileparts(parent),'动态边缘','Topo_MCMF_Dynamic_V2');
other=fullfile(parent,'TopoOpt_2StageMF_MultiTopo_server','Topo_2StageMF_Dynamic_server');
oldpath=path; stream=rng;
cleanup=onCleanup(@() restore_env(oldpath,stream));
addpath(v2,'-begin');
proof=readtable(fullfile(fixed,'分析_固定边缘最优对照','proof.csv'),'TextType','string','Encoding','UTF-8');
assert(height(proof)==40000);
for topo=["Metro","OPEN","USNET","Germany50","TA2"]
    name=char(topo);
    f=load(fullfile(fixed,'inputs',[name '.mat']));
    v=one_file(v2,[name '_dynamic_v2_L8_duration200_epoch1000.mat']);
    b=one_file(other,[name '_dynamic_2stage_clientonly_L8_duration200_epoch1000.mat']);
    for field=["time_axis","topology_seed_matrix","total_util"]
        assert(isequal(f.(field),v.(field),b.(field)));
    end
    assert(isequal(f.link_capacity,b.link_capacity) && isequal(f.link_indices,b.link_indices));
    assert(isequal(f.EdgeSet,v.EdgeSet,b.settings.EdgeSet) && isequal(f.Cloud,v.Cloud,b.settings.Cloud));
    assert(isequal(f.A5.Served,v.fixed.Served) && isequal(f.A5.Last,v.fixed.MaxLayer));
    assert(v.settings.Options.MaxNewRelays==2 && v.settings.Options.MinHop==1 && v.settings.Options.MaxHop==4);
    check_capacity(f,v.settings);
    t=sortrows(proof(proof.Topology==topo,:),{'U','Round'});
    assert(isequal(t.Round,repmat((1:1000)',8,1)) && isequal(t.Seed,f.topology_seed_matrix(:)));
    assert(isequal(t.U,repelem(f.total_util(:),1000)) && all(t.Score==9*t.P-t.D));
    f.FixedOpt=struct('Served',reshape(t.P,1000,8),'Last',reshape(t.D,1000,8),...
        'Transport',reshape(t.T,1000,8),'Exception',reshape(t.Source~="server",1000,8));
    f.FixedSet=f.EdgeSet(:)';
    adj=zeros(f.num_of_nodes); adj(f.link_indices)=1;
    h=distances(digraph(adj),f.Cloud);
    f.EdgeSet=union(f.FixedSet,find(h>=1 & h<=4));
    f.V2=arm(v.dynamic,f,false);
    f.DynamicTwo=arm(b.dynamic,f,true);
    f.UpperAll=v.stats.UpperAll;
    assert(all(f.V2.NewCount<=2,'all') && all(max(max(f.V2.Served,f.DynamicTwo.Served),f.FixedOpt.Served)<=f.UpperAll,'all'));
    f=rmfield(f,{'Pilot','SearchOptions'});
    dest=fullfile(root,'OPT-2','inputs',[name '.mat']);
    save(dest,'-struct','f','-v7');
    otherInputs=fullfile(root,'OPT-All','inputs');
    if ~isfolder(otherInputs),mkdir(otherInputs);end
    copyfile(dest,otherInputs,'f');
    fprintf('%s 8000 capacities verified, candidates %d, fixed %d\n',name,numel(f.EdgeSet),numel(f.FixedSet));
end
end

function restore_env(oldpath,stream)
%RESTORE_ENV 恢复打包进程的路径与随机数状态。
path(oldpath);rng(stream);
end

function a=one_file(root,name)
%ONE_FILE 只接受唯一的指定正式归档。
files=dir(fullfile(root,'Results','**',name));
assert(isscalar(files),'找不到唯一归档 %s',name);
path=fullfile(files.folder,files.name);
fields=intersect(who('-file',path),{'settings','fixed','dynamic','stats','EdgeSet','Cloud',...
    'time_axis','total_util','topology_seed_matrix','link_capacity','link_indices'});
a=load(path,fields{:});
end

function b=arm(a,f,isTwo)
%ARM 动态两阶段可能保留空组，只统计实际启用的新增节点。
b=struct('Served',a.Served,'Last',a.MaxLayer,'Groups',a.Groups,'Transport',a.TransportTime,...
    'Aggregation',a.AggregationTime,'Seconds',a.Seconds,'NewCount',zeros(size(a.Served)));
for j=1:numel(a.Served)
    nodes=a.Relays{j};
    if isTwo, counts=a.Counts{j}; else, counts=cellfun(@numel,a.Map{j}); end
    assert(sum(counts)==a.Served(j) && nnz(counts)==a.Groups(j) && numel(nodes)==numel(counts));
    assert(all(ismember(nodes,f.EdgeSet)) && numel(unique(nodes))==numel(nodes));
    b.NewCount(j)=nnz(~ismember(nodes(counts>0),f.FixedSet));
end
end

function check_capacity(f,s)
%CHECK_CAPACITY 使用 V2 原轨迹生成器重放全部种子，逐弧计算连续可用波长的最小值。
for fn=["gen_random_tsmlg_v3","gen_rand_num","gen_tsmlg_time_axis_v1","metro_snapshot","UpdataIdleTime_v3"]
    assert(isequal(strrep(fileread(which(char(fn))),char(13),''),strrep(s.Sources.(fn),char(13),'')),...
        'V2 归档源文件不一致 %s',fn);
end
for u=1:8
    for i=1:1000
        seed=f.topology_seed_matrix(i,u);
        rng(seed,'twister');
        [raw,adj]=gen_random_tsmlg_v3(s.Topology,s.NumNodes,s.TraceLayers,s.NumWaves,1-f.total_util(u));
        t=gen_tsmlg_time_axis_v1(s.TraceLayers,s.MeanInterval);
        assert(isequal(find(adj>0),f.link_indices) && isequal(t(:),f.time_axis(:,i,u)));
        raw=reshape(raw,s.NumNodes^2,[]);
        links=raw(f.link_indices,1:8);
        cap=zeros(size(links));
        for k=1:8
            stop=find(t(1:8)-t(k)>=200,1);
            if ~isempty(stop),cap(:,k)=min(links(:,k:stop-1),[],2);end
        end
        assert(isequal(cap,double(f.link_capacity(:,:,i,u))),'容量不一致 %s %d %d',s.Topology,u,i);
        if i==1
            B=metro_snapshot(s,f.total_util(u),8,200,seed);
            B=reshape(B,s.NumNodes^2,8);
            assert(isequal(B(f.link_indices,:),cap));
        end
    end
end
end
