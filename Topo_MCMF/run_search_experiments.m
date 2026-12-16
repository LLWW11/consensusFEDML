function file = run_search_experiments(s,root,workers)
%RUN_SEARCH_EXPERIMENTS 按快照并行运行固定边缘实验，按利用率分批续跑。
validateattributes(s.EpochCount,{'numeric'},{'scalar','positive','integer','finite'});
validateattributes(s.Batch,{'numeric'},{'scalar','positive','integer','finite'});
s.Version = 1;
s.Topology = 'Metro';
s.NumNodes = 38;
s.NumWaves = 5;
s.TraceLayers = 10;
s.NumLayers = 8;
s.ModelDuration = 200;
s.MeanInterval = 100;
s.EdgeSet = [7 8 9 12 20 27];
s.Cloud = 18;
s.BaseSeed = 20260711;
s.Seeds = s.BaseSeed+(0:s.EpochCount-1);
s.LayerTime = 16;
s.BaseRoundTime = 100;
assert(s.AggregationTimePerModel==0);
folder = fullfile(root,s.Name,sprintf('epoch%d',s.EpochCount));
if ~isfolder(folder), mkdir(folder); end
file = fullfile(folder,'results.mat');
% 启动时先核对整个目录的实验定义，避免写入不匹配的批次。
manifest = fullfile(folder,'settings.mat');
if isfile(manifest)
    meta = load(manifest);
    check_settings(meta.s,s);
else
    save_archive(manifest,struct('s',s));
end
clockStart = tic;
fresh = 0;
done = 0;
total = numel(s.Util)*s.EpochCount;
snapshots = cell(s.EpochCount,numel(s.Util));
for u = 1:numel(s.Util)
    for first = 1:s.Batch:s.EpochCount
        rows = first:min(first+s.Batch-1,s.EpochCount);
        path = fullfile(folder,sprintf('u%02d_%05d.mat',u,first));
        if isfile(path)
            part = load(path);
            check_settings(part.s,s);
            assert(part.u==u && isequal(part.rows,rows) && numel(part.block)==numel(rows));
            block = part.block;
            for j = 1:numel(rows)
                assert(block{j}.Seed==s.Seeds(rows(j)) && block{j}.Util==s.Util(u));
            end
        else
            block = cell(numel(rows),1);
            parfor (j = 1:numel(rows),workers)
                block{j} = snapshot(s,u,rows(j));
            end
            save_archive(path,struct('s',s,'u',u,'rows',rows,'block',{block}));
            fresh = fresh+numel(rows);
        end
        snapshots(rows,u) = block(:);
        done = done+numel(rows);
        elapsed = toc(clockStart);
        if fresh==0
            fprintf('%s U=%.1f %d/%d 已恢复，累计 %.1fs\n',s.Name,s.Util(u),done,total,elapsed);
        else
            eta = elapsed*(total-done)/fresh;
            fprintf('%s U=%.1f %d/%d 累计 %.1fs 预计剩余 %.1fs\n',s.Name,s.Util(u),done,total,elapsed,eta);
        end
    end
end
save_archive(file,struct('s',s,'snapshots',{snapshots}));
analyze_search_experiments(file,false);
fprintf('已归档 %s\n',file);
end

function check_settings(saved,current)
%CHECK_SETTINGS 校验配置顺序、随机种子和所有实验参数。
assert(isequaln(saved,current),'Metro:SettingsMismatch','实验设置变化，请更换输出目录。');
end

function save_archive(path,data)
%SAVE_ARCHIVE 同目录临时文件写完再替换，避免中断留下半份检查点。
tmp = [tempname(fileparts(path)) '.mat'];
save(tmp,'-struct','data','-v7');
[ok,msg] = movefile(tmp,path,'f');
assert(ok,'%s',msg);
end

function r = snapshot(s,u,epoch)
%SNAPSHOT 按四臂脚本的生成顺序构造一次容量矩阵，循环轮换首个配置。
r.Seed = s.Seeds(epoch);
r.Util = s.Util(u);
rng(r.Seed,'twister');
[raw,~,n] = gen_random_tsmlg_v3(s.Topology,s.NumNodes,s.TraceLayers,s.NumWaves,1-r.Util);
r.Time = gen_tsmlg_time_axis_v1(s.TraceLayers,s.MeanInterval);
L = s.NumLayers;
t = r.Time(1:L);
raw = raw(:,:,1:L);
B = zeros(n,n,L);
while any(raw(:)>0)
    wave = double(raw>=1);
    idle = UpdataIdleTime_v3(wave,t,n,t(end)-t(1),L);
    B = B+double(idle>=s.ModelDuration);
    raw = raw-wave;
end
clients = setdiff(1:n,s.Cloud);
k = numel(s.ID);
r.Order = circshift(1:k,1-epoch);
results = cell(1,k);
reference = find(s.Width>0 & ~s.Early,1);
for i = r.Order
    opt = [];
    if s.Width(i)>0
        opt = struct('BeamWidth',s.Width(i),'PathsPerLayer',s.Paths(i),'MinimizeMaxLayer',s.Early(i));
    end
    timer = tic;
    out = solve_fixed_relay_mcmf(B,clients,s.EdgeSet,s.Cloud,[],opt);
    seconds = toc(timer);
    m = struct('Served',out.Served,'GroupCount',out.GroupCount,'MaxLayer',out.MaxLayer,...
        'SolverRuntime',seconds,'MCMFCalls',out.MCMFCalls,'ClientMap',{out.ClientMap},...
        'MaxFlowCalls',0,'UplinkCandidates',0,'BeamTruncated',false);
    m.TransportTime = s.BaseRoundTime+s.LayerTime*m.MaxLayer;
    m.AggregationTime = s.AggregationTimePerModel*(max(out.Counts)+out.GroupCount);
    m.TotalTime = m.TransportTime+m.AggregationTime;
    if ~isempty(opt)
        m.MaxFlowCalls = out.Search.MaxFlowCalls;
        m.UplinkCandidates = out.Search.UplinkCandidates;
        m.BeamTruncated = out.Search.BeamTruncated;
        if i==reference
            r.UpperBound = out.Search.UpperBound;
            r.Greedy = out.Search.GreedyClients;
        end
    end
    results{i} = m;
end
% A1 与所有普通搜索共享全时域上界，短窗口的统计不能作为全时域基线。
r.Metrics = [results{:}];
for i = 1:k
    r.Metrics(i).UpperBound = r.UpperBound;
    r.Metrics(i).OptimalCertified = results{i}.Served==r.UpperBound;
    assert(results{i}.Served>=r.Greedy && results{i}.Served<=r.UpperBound);
end
if strcmp(s.Name,'Ablation')
    a = results{5}; b = results{6};
    assert(results{1}.Served==r.Greedy);
    assert(isequal(sort([a.ClientMap{:}]),sort([b.ClientMap{:}])) && ...
        b.GroupCount>=a.GroupCount && b.MaxLayer<=a.MaxLayer);
end
end
