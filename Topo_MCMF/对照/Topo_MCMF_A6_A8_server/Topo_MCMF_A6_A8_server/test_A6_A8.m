function files = test_A6_A8(topologies, epochs, root, workers, batch)
%TEST_A6_A8 只运行 A6、A7、A8。默认 Metro，'all' 依次运行五个拓扑。
%   test_A6_A8('Metro',3,'Smoke',2) 用至多两个工作进程，每档运行三轮。
if nargin<1 || isempty(topologies), topologies = "Metro"; end
if nargin<2 || isempty(epochs), epochs = 1000; end
if nargin<3 || isempty(root), root = fullfile(fileparts(mfilename('fullpath')),'Results'); end
if nargin<4 || isempty(workers), workers = Inf; end
if nargin<5 || isempty(batch), batch = 100; end
validateattributes(epochs,{'numeric'},{'scalar','positive','integer','finite'});
validateattributes(batch,{'numeric'},{'scalar','positive','integer','finite'});
assert(isscalar(workers) && isnumeric(workers) && workers>=0 && fix(workers)==workers);
names = ["Metro","OPEN","USNET","Germany50","TA2"];
topologies = reshape(strtrim(string(topologies)),1,[]);
if isscalar(topologies) && strcmpi(topologies,"all"), topologies = names; end
topologies(strcmpi(topologies,"USNET9")) = "USNET";
[ok,indices] = ismember(lower(topologies),lower(names));
assert(all(ok) && numel(unique(indices))==numel(indices),'拓扑名称未知或重复。');
files = strings(size(indices));
for k = 1:numel(indices)
    s = a68.settings(names(indices(k)),epochs,batch);
    s.WorkerLimit = workers;
    files(k) = run_topology(s,root);
end
end

function file = run_topology(s,root)
%RUN_TOPOLOGY 每档按批次提交快照任务，完整批次可直接恢复原始计时。
folder = fullfile(root,s.Topology,sprintf('epoch%d',s.EpochCount));
parts = fullfile(folder,'checkpoints');
if ~isfolder(parts), mkdir(parts); end
file = fullfile(folder,'results.mat');
manifest = fullfile(parts,'settings.mat');
if isfile(manifest)
    saved = load(manifest,'s');
    check_settings(saved.s,s);
else
    if isfile(file)
        saved = load(file,'s');
        check_settings(saved.s,s);
    end
    save_archive(manifest,struct('s',s));
end
snapshots = cell(s.EpochCount,numel(s.Util));
workers = s.WorkerLimit;
start = tic;
for u = 1:numel(s.Util)
    for first = 1:s.Batch:s.EpochCount
        rows = first:min(first+s.Batch-1,s.EpochCount);
        path = fullfile(parts,sprintf('u%02d_%05d.mat',u,first));
        if isfile(path)
            saved = load(path);
            check_settings(saved.s,s);
            assert(saved.u==u && isequal(saved.rows,rows) && numel(saved.block)==numel(rows));
            block = saved.block;
            for j = 1:numel(rows)
                assert(block{j}.Seed==s.Seeds(rows(j)) && block{j}.Util==s.Util(u) ...
                    && isequal([block{j}.Metrics.ID],s.ID));
            end
            status = '恢复';
        else
            block = cell(numel(rows),1);
            parfor (j=1:numel(rows),workers)
                block{j} = a68.snapshot(s,u,rows(j));
            end
            save_archive(path,struct('s',s,'u',u,'rows',rows,'block',{block}));
            status = '完成';
        end
        snapshots(rows,u) = block(:);
        fprintf('%s U=%.1f %s %d/%d，累计 %.1f 秒\n',s.Topology,s.Util(u),status,rows(end),s.EpochCount,toc(start));
    end
end
save_archive(file,struct('s',s,'snapshots',{snapshots}));
a68.summarize(s,snapshots,folder);
fprintf('已归档 %s\n',file);
end

function check_settings(saved,current)
%CHECK_SETTINGS 禁止将其他配置和版本的快照混入同一轮次归档。
assert(isequaln(saved,current),'A68:SettingsMismatch','配置与检查点不一致，请使用独立输出目录。');
end

function save_archive(path,data)
%SAVE_ARCHIVE 先完整写入同目录临时文件，再替换目标文件。
tmp = [tempname(fileparts(path)) '.mat'];
save(tmp,'-struct','data','-v7');
[ok,msg] = movefile(tmp,path,'f');
assert(ok,'%s',msg);
end
