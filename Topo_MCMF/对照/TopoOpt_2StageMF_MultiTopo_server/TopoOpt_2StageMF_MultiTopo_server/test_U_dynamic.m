function files=test_U_dynamic(topologies,epochs,outputDir,workers)
%TEST_U_DYNAMIC 重放五拓扑固定归档，默认每档 1000 轮。第四参数为 0 时串行。
root=fileparts(mfilename('fullpath'));
names=["Metro","OPEN","USNET","Germany50","TA2"];
if nargin<1 || isempty(topologies), topologies=names; end
if nargin<2, epochs=1000; end
if nargin<3, outputDir=fullfile(root,'Results','Dynamic_2StageMF'); end
if nargin<4, workers=Inf; end
validateattributes(epochs,{'numeric'},{'scalar','integer','positive','<=',1000});
[valid,index]=ismember(lower(reshape(string(topologies),1,[])),lower(names));
assert(all(valid) && numel(unique(index))==numel(index),'拓扑名称未知或重复。');
% 随包保存源码用于核对恢复条件，避免不同实现混用。
deps={'test_U_dynamic','two_stage_clientonly','HFL_SnF_v5','tsmlg2adj',...
    'C2E_Mapping_v4','add_vnode_vedge_cloud','add_vnode_vedge_v2','validate_client_mapping'};
for k=1:numel(deps)
    path=fullfile(root,[deps{k} '.m']);
    assert(strcmpi(which(deps{k}),path),'检测到同名函数，请从本实验目录运行。');
    code.(deps{k})=fileread(path);
end
files=strings(size(index));
for i=1:numel(index)
    name=char(names(index(i)));
    folder=['Topo_' name];
    src=fullfile(root,'Results','Topo_L8_Dura200_U',folder,...
        [name '_two_stage_fixed_four_arms_util_L8_duration200_epoch1000.mat']);
    d=load(src);
    assert(strcmp(d.schema_version,'fixed-two-stage-maxflow-v1') && strcmp(d.TopoOption,name));
    assert(d.num_layers==8 && d.duration==200 && d.num_wave==5 && d.trace_num_layers==10);
    assert(d.base_round_time==100 && d.transport_time_per_layer==16 && d.agg_time_per_clients==2);
    assert(isequal(d.total_util,(1:8)/10) && isequal(d.topology_seed_matrix,repmat((20260711:20261710)',1,8)));
    assert(isequal(size(d.link_capacity),[numel(d.link_indices) 8 1000 8]));
    s=struct('Topology',name,'Cloud',d.Cloud,'NumNodes',d.num_of_nodes,'EdgeSet',d.EdgeSet,...
        'Epochs',epochs,'Util',d.total_util,'Objective','clientonly','MinHop',1,'MaxHop',4,...
        'Layers',8,'Duration',200,'Waves',5,'MatlabVersion',version,'Code',code);
    files(i)=run_one(d,s,fullfile(outputDir,folder),workers);
end
end

function file=run_one(d,s,folder,workers)
%RUN_ONE 每档按 100 轮分块，检查点包含原始输入，换种子或容量后拒绝混用。
tag=sprintf('%s_dynamic_2stage_clientonly_L8_duration200_epoch%d',s.Topology,s.Epochs);
parts=fullfile(folder,'checkpoints',tag);
if ~isfolder(parts), mkdir(parts); end
file=fullfile(folder,[tag '.mat']);
n=s.NumNodes;
adj=zeros(n);
adj(d.link_indices)=1;
assert(issymmetric(adj) && ~ismember(s.Cloud,s.EdgeSet));
N=s.Epochs;
rows=cell(N,8);
for u=1:8
    for start=1:100:N
        ids=start:min(start+99,N);
        path=fullfile(parts,sprintf('u%02d_%04d.mat',u,start));
        cap=d.link_capacity(:,:,ids,u);
        input=struct('u',u,'ids',ids,'seed',d.topology_seed_matrix(ids,u),...
            'axis',d.time_axis(:,ids,u),'links',d.link_indices,'capacity',cap);
        if isfile(path)
            block=load(path);
            assert(isequaln(block.settings,s) && isequaln(input,block.input) && ...
                numel(block.records)==numel(ids),'检查点不匹配，请指定新输出目录。');
            records=block.records;
            status='恢复';
        else
            records=cell(numel(ids),1);
            links=d.link_indices;
            fixed=s.EdgeSet;
            cloud=s.Cloud;
            parfor (j=1:numel(ids),workers)
                % 链路编号按 MATLAB 列优先顺序保存，先还原再进入求解计时。
                B=zeros(n*n,8);
                B(links,:)=double(cap(:,:,j));
                records{j}=two_stage_clientonly(reshape(B,n,n,8),adj,fixed,cloud);
            end
            status='计算';
        end
        % 对照原固定归档逐组核验，包含末尾未启用的空组。
        for j=1:numel(ids)
            k=ids(j);
            a=records{j}.Fixed;
            assert(a.Served==d.client_num_HFLSnF_fix(k,u) && a.Groups==d.group_num_HFLSnF_fix(k,u) && ...
                a.MaxLayer==d.max_layer_HFLSnF_fix(k,u) && isequal(a.Map,d.actual_c2e_map_HFLSnF_fix{k,u}),...
                '%s U=%.1f 第 %d 轮固定结果与原档不一致。',s.Topology,s.Util(u),k);
        end
        if strcmp(status,'计算')
            write_atomic(path,struct('settings',s,'input',input,'records',{records}));
        end
        rows(ids,u)=records;
        fprintf('%s U=%.1f %s %d/%d\n',s.Topology,s.Util(u),status,ids(end),N);
    end
end
data.settings=s;
data.total_util=s.Util;
data.topology_seed_matrix=d.topology_seed_matrix(1:N,:);
data.time_axis=d.time_axis(:,1:N,:);
data.link_indices=d.link_indices;
data.link_capacity=d.link_capacity(:,:,1:N,:);
r=reshape([rows{:}],N,8);
data.fixed=pack_arm([r.Fixed],N);
data.dynamic=pack_arm([r.Dynamic],N);
data.stats=rmfield(r,{'Fixed','Dynamic'});
write_atomic(file,data);
a=data.fixed; b=data.dynamic;
T=table(s.Util',mean(a.Served,1)',mean(b.Served,1)',mean(b.Served-a.Served,1)',...
    mean(b.Served==n-1,1)',mean(a.TransportTime,1)',mean(b.TransportTime,1)',...
    mean(a.Seconds,1)'*1000,mean(b.Seconds,1)'*1000,sum(b.Served<a.Served,1)',...
    sum(reshape([r.SearchServed],N,8)~=b.Served,1)',...
    'VariableNames',{'U','FixedServed','DynamicServed','Gain','FullRate','FixedTransport',...
    'DynamicTransport','FixedMs','DynamicMs','LossRounds','ReplayChanged'});
writetable(T,fullfile(folder,[tag '.csv']));
disp(T);
end

function arm=pack_arm(a,N)
%PACK_ARM 标量和名单均以轮次为行、利用率为列，保持与 V2 的下标一致。
for key=fieldnames(a)'
    k=key{1};
    if ismember(k,{'Map','Relays','Counts'})
        arm.(k)=reshape({a.(k)},N,8);
    else
        arm.(k)=reshape([a.(k)],N,8);
    end
end
end

function write_atomic(file,data)
%WRITE_ATOMIC 先完整保存临时 MAT，避免中断后读取到不完整归档。
temp=[tempname(fileparts(file)) '.mat'];
save(temp,'-struct','data','-v7');
[ok,msg]=movefile(temp,file,'f');
assert(ok,'%s',msg);
end
