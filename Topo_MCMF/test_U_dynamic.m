function files = test_U_dynamic(topologies,epochs,outputDir,workers,opt)
%TEST_U_DYNAMIC 五拓扑固定 A5 与动态 MCMF 的同快照配对实验，默认不绘图。
%   test_U_dynamic 或 test_U_dynamic('Metro')。小样本示例见 README_动态选边.md。
root=fileparts(mfilename('fullpath'));
names=["Metro","OPEN","USNET","Germany50","TA2"];
if nargin<1 || isempty(topologies), topologies=names; end
if nargin<2 || isempty(epochs), epochs=1000; end
if nargin<3 || isempty(outputDir), outputDir=fullfile(root,'Results','Dynamic_MCMF_V2'); end
if nargin<4 || isempty(workers), workers=Inf; end
if nargin<5 || isempty(opt), opt=dynamic_mcmf_options(); end
validateattributes(epochs,{'numeric'},{'integer','positive','scalar','finite'});
assert(isscalar(workers) && workers>=0 && (workers==Inf || workers==fix(workers)));
topologies=reshape(strtrim(string(topologies)),1,[]);
topologies(strcmpi(topologies,'USNET9'))="USNET";
[ok,idx]=ismember(lower(topologies),lower(names));
assert(all(ok) && numel(unique(idx))==numel(idx),'拓扑名称未知或重复。');
if ~isfolder(outputDir), mkdir(outputDir); end
[ok,folder]=fileattrib(outputDir);
assert(ok,'无法访问实验输出目录。');
cwd=pwd;
restore=onCleanup(@() cd(cwd));
cd(root);
files=strings(size(idx));
for j=1:numel(idx)
    s=metro_network_settings(struct('Topology',char(names(idx(j))),'NumLayers',8));
    s.EpochCount=epochs;
    s.Util=(1:8)/10;
    s.ModelDuration=200;
    s.Options=opt;
    s.MatlabVersion=version;
    s.Schema=1;
    s.BlockSize=100;
    s.WorkerLimit=workers;
    s.Sources=source_snapshot(root,s.Topology);
    files(j)=run_one(s,fullfile(folder.Name,['Topo_' s.Topology]));
end
end

function snapshot=source_snapshot(root,topology)
%SOURCE_SNAPSHOT 保存实际求解代码和拓扑表内容，续跑时检测混用不同算法。
names={'test_U_dynamic','dynamic_mcmf_options','solve_dynamic_relay_mcmf', ...
    'solve_fixed_relay_mcmf','search_relay_reservations','relay_access_graph', ...
    'relay_access_count','te_graph','mcmf_ssp','metro_network_settings','metro_snapshot', ...
    'gen_random_tsmlg_v3','gen_rand_num','gen_tsmlg_time_axis_v1','UpdataIdleTime_v3'};
snapshot=struct();
for k=1:numel(names)
    snapshot.(names{k})=fileread(fullfile(root,[names{k} '.m']));
end
if ismember(string(topology),["Germany50","TA2"])
    snapshot.links=fileread(fullfile(root,'topologies',[topology '_links.csv']));
    snapshot.nodes=fileread(fullfile(root,'topologies',[topology '_nodes.csv']));
end
end

function file=run_one(s,folder)
%RUN_ONE 分块并行；先校验完整归档或每个分块的实验设置和随机种子。
stem=sprintf('%s_dynamic_v2_L%d_duration%d_epoch%d',s.Topology,s.NumLayers,s.ModelDuration,s.EpochCount);
parts=fullfile(folder,'checkpoints',stem);
if ~isfolder(parts), mkdir(parts); end
file=fullfile(folder,[stem '.mat']);
csv=fullfile(folder,[stem '.csv']);
seeds=repmat(s.BaseSeed+(0:s.EpochCount-1)',1,numel(s.Util));
if isfile(file)
    old=load(file,'settings','topology_seed_matrix','summary');
    assert(isequaln(old.settings,s) && isequal(old.topology_seed_matrix,seeds), ...
        'Dynamic:Mismatch','归档配置已改变，请使用新的输出目录。');
    writetable(old.summary,csv);
    fprintf('%s 已有完整归档，跳过求解。\n',s.Topology);
    return
end
started=tic;
blocks=cell(size(seeds));
poolSizes=zeros(size(seeds));
fresh=0; done=0;
for col=1:numel(s.Util)
    u=s.Util(col);
    for first=1:s.BlockSize:s.EpochCount
        ids=first:min(first+s.BlockSize-1,s.EpochCount);
        part=fullfile(parts,sprintf('u%02d_r%04d.mat',col,first));
        key=struct('Settings',s,'Column',col,'Seeds',seeds(ids,col));
        if isfile(part)
            saved=load(part);
            assert(isequaln(saved.key,key) && numel(saved.batch)==numel(ids), ...
                'Dynamic:Mismatch','检查点不匹配，请改用新目录。');
            batch=saved.batch; poolSize=saved.poolSize;
            label='恢复';
        else
            batch=cell(numel(ids),1);
            epochSeeds=seeds(ids,col);
            parfor (i=1:numel(ids),s.WorkerLimit)
                batch{i}=one_round(s,u,epochSeeds(i));
            end
            pool=gcp('nocreate'); poolSize=0;
            if ~isempty(pool), poolSize=pool.NumWorkers; end
            atomic_mat(part,struct('key',key,'batch',{batch},'poolSize',poolSize));
            fresh=fresh+numel(ids);
            label='完成';
        end
        blocks(ids,col)=batch;
        poolSizes(ids,col)=poolSize;
        done=done+numel(ids);
        seconds=toc(started);
        eta='待估计';
        if done==numel(seeds)
            eta='0 s';
        elseif fresh>0
            eta=sprintf('%.1f s',(numel(seeds)-done)*seconds/fresh);
        end
        fprintf('%s U=%.1f %s %d/%d，本次累计 %.1f s，预计剩余 %s\n', ...
            s.Topology,u,label,done,numel(seeds),seconds,eta);
    end
end
payload=make_archive(s,seeds,blocks,poolSizes);
atomic_mat(file,payload);
writetable(payload.summary,csv);
fprintf('已写入 %s\n',file);
end

function atomic_mat(path,data)
%ATOMIC_MAT 同目录临时文件写完后再替换，避免读取中断的写入。
tmp=[tempname(fileparts(path)) '.mat'];
save(tmp,'-struct','data','-v7');
[ok,msg]=movefile(tmp,path,'f');
assert(ok,'%s',msg);
end

function r=one_round(s,u,seed)
%ONE_ROUND 一轮只构造一次容量图、求一次固定 A5，保留两臂的映射和搜索过程。
[B,adj,time]=metro_snapshot(s,u,s.NumLayers,s.ModelDuration,seed);
clients=setdiff(1:s.NumNodes,s.Cloud);
[b,a,stats]=solve_dynamic_relay_mcmf(B,clients,s.EdgeSet,s.Cloud,adj,s.Options);
r=struct('axis',time,'fixed',compact_solution(a,s),'dynamic',compact_solution(b,s), ...
    'stats',stats);
end

function a=compact_solution(sol,s)
%COMPACT_SOLUTION 保存可复查的名单、时间、有效组、预约层和回云路径，不存稠密流向量。
ids=[sol.ClientMap{:}];
assert(numel(unique(ids))==sol.Served && numel(ids)==sol.Served && ~ismember(s.Cloud,ids));
assert(nnz(sol.Counts)==sol.GroupCount && all(cellfun(@numel,sol.ClientMap)==sol.Counts));
a=struct('Served',sol.Served,'Groups',sol.GroupCount,'Largest',max([0 sol.Counts]), ...
    'MaxLayer',sol.MaxLayer,'Cost',sol.Cost,'Relays',sol.RelaySet,'Map',{sol.ClientMap}, ...
    'Ready',sol.ReadyLayer,'Arrival',sol.ArrivalLayer,'Paths',{sol.UplinkPathEdges});
a.TransportTime=s.BaseRoundTime+s.LayerTime*a.MaxLayer;
a.AggregationTime=s.AggregationTimePerModel*(a.Largest+a.Groups);
a.TotalTime=a.TransportTime+a.AggregationTime;
a.MaxFlowCalls=sol.Search.MaxFlowCalls;
a.MCMFCalls=sol.MCMFCalls;
a.Candidates=sol.Search.UplinkCandidates;
a.Truncated=sol.Search.BeamTruncated;
end

function a=make_archive(s,seeds,blocks,poolSizes)
%MAKE_ARCHIVE 行为轮次、列为利用率；数值为矩阵，变长名单与轨迹为同尺寸元胞。
dims=size(seeds);
a=struct('settings',s,'topology_seed_matrix',seeds,'total_util',s.Util, ...
    'TopoOption',s.Topology,'pool_size',poolSizes,'EdgeSet',s.EdgeSet,'Cloud',s.Cloud);
r=[blocks{:}];
a.time_axis=reshape([r.axis],[s.TraceLayers dims]);
for arm={'fixed','dynamic','stats'}
    key=arm{1};
    values=[r.(key)];
    fields=fieldnames(values);
    for i=1:numel(fields)
        f=fields{i};
        if ismember(string(f),["Map","Relays","Ready","Arrival","Paths","Stop","Trace"])
            a.(key).(f)=reshape({values.(f)},dims);
        else
            a.(key).(f)=reshape([values.(f)],dims);
        end
    end
end
% 最终方案本身的搜索统计与全部试探的累计开销分开，汇总表使用累计开销。
a.fixed.Seconds=a.stats.BaseSeconds;
a.dynamic.Seconds=a.stats.TotalSeconds;
a.dynamic.MaxFlowCalls=a.stats.MaxFlowCalls;
a.dynamic.MCMFCalls=a.stats.MCMFCalls;
a.dynamic.Candidates=a.fixed.Candidates+a.stats.LocalCandidates+a.stats.RefineCandidates;
a.dynamic.Truncated=a.fixed.Truncated | a.stats.LocalTruncated | a.stats.RefineTruncated;
assert(all(a.dynamic.Served>=a.fixed.Served,'all') && all(a.dynamic.Served<=a.stats.UpperAll,'all'));
a.summary=summary_table(a);
end

function t=summary_table(a)
%SUMMARY_TABLE 每档的配对收益、触发比例、累计调用和实际计时，传输节时正值代表更早到云。
avg=@(x) mean(double(x),1)';
f=a.fixed; d=a.dynamic; w=a.stats;
t=table(repmat(string(a.TopoOption),numel(a.total_util),1),a.total_util(:), ...
    'VariableNames',{'Topology','U'});
t.Epochs=repmat(size(f.Served,1),height(t),1);
t.FixedServed=avg(f.Served); t.DynamicServed=avg(d.Served); t.Gain=avg(d.Served-f.Served);
t.GainRate=avg(d.Served>f.Served); t.FixedFullRate=avg(f.Served==a.settings.NumNodes-1);
t.DynamicFullRate=avg(d.Served==a.settings.NumNodes-1);
t.FixedGroups=avg(f.Groups); t.DynamicGroups=avg(d.Groups);
t.FixedTransport=avg(f.TransportTime); t.DynamicTransport=avg(d.TransportTime);
t.SavedTransport=avg(f.TransportTime-d.TransportTime);
t.FixedTotal=avg(f.TotalTime); t.DynamicTotal=avg(d.TotalTime);
t.FixedMs=1000*avg(f.Seconds); t.ExtraMs=1000*avg(w.ExtraSeconds); t.DynamicMs=1000*avg(d.Seconds);
t.FixedP95Ms=1000*prctile(f.Seconds,95,1)'; t.DynamicP95Ms=1000*prctile(d.Seconds,95,1)';
t.TriggerRate=avg(w.Iterations>0); t.BudgetRate=avg(w.BudgetReached);
t.UpperAll=avg(w.UpperAll); t.CertifiedRate=avg(w.Certified);
t.UpperFixed=avg(w.UpperFixed);
t.FixedCertifiedRate=avg(f.Served==w.UpperFixed);
t.PrecheckMs=1000*avg(w.PrecheckSeconds); t.LocalMs=1000*avg(w.LocalSeconds);
t.RefineMs=1000*avg(w.RefineSeconds);
t.PrecheckMF=avg(w.PrecheckCalls); t.RefineMF=avg(w.RefineCalls);
t.FixedMF=avg(f.MaxFlowCalls); t.DynamicMF=avg(d.MaxFlowCalls);
t.LocalMF=avg(w.LocalCalls); t.FixedMCMF=avg(f.MCMFCalls); t.DynamicMCMF=avg(d.MCMFCalls);
end
