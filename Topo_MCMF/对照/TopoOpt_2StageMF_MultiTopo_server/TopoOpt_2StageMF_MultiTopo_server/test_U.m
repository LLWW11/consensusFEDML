function files = test_U(topologies, epochs, outputDir, workers)
%TEST_U 按与四臂 MCMF 归档一致的快照运行固定边缘两阶段最大流。
%   test_U 批量运行五个拓扑。test_U('TA2') 仅运行指定拓扑。
%   第三个参数为输出根目录，第四个参数为并行进程上限，0 表示串行。
project = fileparts(mfilename('fullpath'));
names = ["Metro","OPEN","USNET","Germany50","TA2"];
if nargin<1 || isempty(topologies), topologies = names; end
if nargin<2, epochs = 1000; end
if nargin<3, outputDir = fullfile(project,'Results','Topo_L8_Dura200_U'); end
if nargin<4, workers = Inf; end
validateattributes(epochs,{'numeric'},{'scalar','integer','positive','finite'});
topologies = reshape(string(topologies),1,[]);
topologies(strcmpi(topologies,'USNET9')) = "USNET";
[valid,indices] = ismember(lower(topologies),lower(names));
assert(all(valid) && numel(unique(indices))==numel(indices),'拓扑名称未知或重复。');
if ~isfolder(outputDir), mkdir(outputDir); end
[ok,info] = fileattrib(outputDir);
assert(ok,'无法访问结果目录。');
startDir = pwd;
restore = onCleanup(@() cd(startDir));
cd(project);
files = strings(size(indices));
for i = 1:numel(indices)
    s = experiment_settings(char(names(indices(i))),epochs);
    folder = fullfile(info.Name,['Topo_' s.TopoOption]);
    files(i) = run_topology(s,folder,workers);
end
end

function s = experiment_settings(name,epochs)
%EXPERIMENT_SETTINGS 按原归档使用固定节点编号，随机数、时间与调度开销分开记录。
s.schema_version = 'fixed-two-stage-maxflow-v1';
s.source_script = [mfilename('fullpath') '.m'];
s.TopoOption = name;
switch name
    case 'Metro'
        s.num_of_nodes = 38; s.Cloud = 18; s.EdgeSet = [7 8 9 12 20 27];
    case 'OPEN'
        s.num_of_nodes = 19; s.Cloud = 18; s.EdgeSet = [2 10 13 16];
    case 'USNET'
        s.num_of_nodes = 24; s.Cloud = 9; s.EdgeSet = [2 14 15 16];
    case 'Germany50'
        s.num_of_nodes = 50; s.Cloud = 26;
        s.EdgeSet = [5 9 12 15 17 22 23 32 33 36 45 50];
    case 'TA2'
        s.num_of_nodes = 65; s.Cloud = 30;
        s.EdgeSet = [2 6 7 13 16 20 21 25 27 31 32 38 39 42 46 47 50 53 55 59];
end
s.epoch_num = epochs;
s.total_util = (1:8)/10;
s.trace_num_layers = 10;
s.num_layers = 8;
s.duration = 200;
s.num_wave = 5;
s.mean_time_interval = 100;
s.base_seed = 20260711;
s.topology_seed_matrix = repmat(s.base_seed+(0:epochs-1)',1,numel(s.total_util));
s.variance_control_mode = 'legacy';
s.dynamic_edge_search = false;
s.hfl_solver = 'HFL_SnF_v5';
s.base_round_time = 100;
s.transport_time_per_layer = 16;
s.agg_time_per_clients = 2;
s.arm_names = {'HFLSnF-fixed','HFLnoSnF-fixed','FLSnF','FLnoSnF'};
s.arm_layers = repmat([s.num_layers 1 s.num_layers 1],numel(s.total_util),1);
s.sweep_parameter = 'util';
s.sweep_label = '网络利用率';
s.sweep_values = s.total_util;
% 保留物理链路的列优先顺序，便于独立还原每轮容量。
state = rng;
restore = onCleanup(@() rng(state));
[~,adj,n] = gen_random_tsmlg_v3(name,s.num_of_nodes,1,s.num_wave,0.5);
assert(n==s.num_of_nodes && ~ismember(s.Cloud,s.EdgeSet));
s.link_indices = find(adj>0);
end

function file = run_topology(s,folder,workers)
%RUN_TOPOLOGY 每个利用率完成后单独落盘，重启时校验配置并跳过完整批次。
tag = sprintf('%s_two_stage_fixed_four_arms_util_L%d_duration%d_epoch%d',...
    s.TopoOption,s.num_layers,s.duration,s.epoch_num);
parts = fullfile(folder,'checkpoints',tag);
if ~isfolder(parts), mkdir(parts); end
file = fullfile(folder,[tag '.mat']);
blocks = cell(1,numel(s.total_util));
for u = 1:numel(s.total_util)
    started = tic;
    path = fullfile(parts,sprintf('u%02d.mat',u));
    if isfile(path)
        d = load(path);
        assert(isequaln(d.s,s) && d.u==u && numel(d.rows)==s.epoch_num,...
            '检查点与当前配置不符，请指定新目录。');
        blocks{u} = d.rows;
        fprintf('%s U=%.1f 已恢复 %d 轮\n',s.TopoOption,s.total_util(u),s.epoch_num);
        continue;
    end
    fprintf('%s U=%.1f 开始 %d 轮\n',s.TopoOption,s.total_util(u),s.epoch_num);
    rows = cell(s.epoch_num,1);
    parfor (j=1:s.epoch_num,workers)
        rows{j} = evaluate_snapshot(s,u,j);
    end
    write_mat(path,struct('s',s,'u',u,'rows',{rows}));
    blocks{u} = rows;
    fprintf('%s U=%.1f 已保存，耗时 %.1f 秒\n',s.TopoOption,s.total_util(u),toc(started));
end
data = build_archive(s,horzcat(blocks{:}));
write_mat(file,data);
fprintf('已汇总 %s\n',file);
end

function r = evaluate_snapshot(s,u,j)
%EVALUATE_SNAPSHOT 同轮四臂共用一次容量生成，禁用方差控制和动态边缘搜索。
initial = rng;
restore = onCleanup(@() rng(initial));
rng(s.topology_seed_matrix(j,u),'twister');
util = s.total_util(u);
[raw,adj,n] = gen_random_tsmlg_v3(s.TopoOption,s.num_of_nodes,s.trace_num_layers,...
    s.num_wave,1-util,s.variance_control_mode,false);
assert(isequal(find(adj>0),s.link_indices),'拓扑链路顺序发生变化。');
r.time = gen_tsmlg_time_axis_v1(s.trace_num_layers,s.mean_time_interval);
L = s.num_layers;
t = r.time(1:L);
raw = raw(:,:,1:L);
B = zeros(n,n,L);
while any(raw(:)>0)
    wave = double(raw>=1);
    idle = UpdataIdleTime_v3(wave,t,n,t(end)-t(1),L);
    B = B+double(idle>=s.duration);
    raw = raw-wave;
end
% 先按完整八层判定连续空闲窗口，单层方案只截取所得容量的第一层。
capacity = reshape(B,n*n,L);
r.capacity = uint8(capacity(s.link_indices,:));
clients = setdiff(1:n,s.Cloud);
r.metrics = zeros(4,5);
r.maps = cell(1,4);
for arm = 1:4
    layers = s.arm_layers(u,arm);
    network = B(:,:,1:layers);
    if arm<=2
        timer = tic;
        [groups,counts,last,map] = HFL_SnF_v5(network,clients,s.EdgeSet,s.Cloud,n,layers);
        elapsed = toc(timer);
        served = sum(counts);
        assert(isequal(cellfun(@numel,map),counts) && groups==nnz(counts));
        agg = (max([0 counts])+groups)*s.agg_time_per_clients;
    else
        wait = 0;
        if layers>1, wait = inf; end
        timer = tic;
        [served,last,map] = CommonFL_v3(network,layers,n,wait,util,s.Cloud);
        elapsed = toc(timer);
        groups = 0;
        agg = served*s.agg_time_per_clients;
    end
    validate_client_mapping(map,served,clients,s.arm_names{arm});
    assert(last>=0 && last<=layers && (last==0)==(served==0));
    r.metrics(arm,:) = [served groups last agg elapsed];
    r.maps{arm} = map;
end
end

function d = build_archive(s,rows)
%BUILD_ARCHIVE 兼容四臂逐轮字段，另存求解秒数、原时间轴和有效容量。
d = s;
d.created_at = char(datetime('now','Format','yyyy-MM-dd HH:mm:ss'));
d.matlab_version = version;
dims = size(rows);
r = [rows{:}];
d.time_axis = reshape([r.time],s.trace_num_layers,dims(1),dims(2));
d.link_capacity = reshape(cat(3,r.capacity),numel(s.link_indices),s.num_layers,dims(1),dims(2));
values = reshape(cat(3,r.metrics),4,5,dims(1),dims(2));
maps = vertcat(r.maps);
keys = {'HFLSnF_fix','HFLnoSnF_fix','FLSnF','FLnoSnF'};
for arm = 1:numel(keys)
    key = keys{arm};
    served = reshape(values(arm,1,:,:),dims);
    groups = reshape(values(arm,2,:,:),dims);
    last = reshape(values(arm,3,:,:),dims);
    agg = reshape(values(arm,4,:,:),dims);
    trans = s.base_round_time+s.transport_time_per_layer*last;
    d.(['client_num_' key]) = served;
    d.(['group_num_' key]) = groups;
    d.(['max_layer_' key]) = last;
    d.(['time_agg_' key]) = agg;
    d.(['transport_time_' key]) = trans;
    d.(['total_time_' key]) = trans+agg;
    d.(['solver_seconds_' key]) = reshape(values(arm,5,:,:),dims);
    d.(['cnum_' key]) = mean(served,1);
    d.(['enum_' key]) = mean(groups,1);
    d.(['mlayer_' key]) = mean(last,1);
    d.(['aver_time_agg_' key]) = mean(agg,1);
    d.(['time_' key]) = mean(trans,1);
    d.(['toall_time_' key]) = mean(trans+agg,1);
    if arm<=2
        d.(['actual_c2e_map_' key]) = reshape(maps(:,arm),dims);
    else
        d.(['c2cmap_' key '_all']) = reshape(maps(:,arm),dims);
    end
end
end

function write_mat(file,data)
%WRITE_MAT 临时文件完整写入后再替换目标，避免中断产生残缺结果。
temp = [tempname(fileparts(file)) '.mat'];
save(temp,'-struct','data','-v7');
[ok,msg] = movefile(temp,file,'f');
assert(ok,'%s',msg);
end
