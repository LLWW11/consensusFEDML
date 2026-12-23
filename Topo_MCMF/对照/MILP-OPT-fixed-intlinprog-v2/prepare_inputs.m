function prepare_inputs()
%PREPARE_INPUTS 在原项目内从两套正式归档重建独立输入。服务器不需要执行。
here = fileparts(mfilename('fullpath'));
base = fileparts(here);
old = 'TopoOpt_2StageMF_MultiTopo_server';
timed = 'Topo_MCMF_timed_server';
out = fullfile(here,'inputs');
if ~isfolder(out), mkdir(out); end
pilot = readmatrix(fullfile(fileparts(fileparts(base)),'.agent-worklog',...
    'metro_fixed_opt_20261222.csv'),'NumHeaderLines',1);
assert(size(pilot,1)==160 && all(pilot(:,11)==0));
for name = ["Metro","OPEN","USNET","Germany50","TA2"]
    f = dir(fullfile(base,old,old,'Results','Topo_L8_Dura200_U',"Topo_"+name,'*epoch1000.mat'));
    g = dir(fullfile(base,timed,timed,'Results','Topo_L8_Dura200_U_timed',"Topo_"+name,'*epoch1000_early_timed.mat'));
    assert(isscalar(f) && isscalar(g),'归档缺失或不唯一。');
    shared = {'TopoOption','num_of_nodes','Cloud','EdgeSet','topology_seed_matrix',...
        'total_util','num_layers','duration','num_wave','base_round_time',...
        'transport_time_per_layer','agg_time_per_clients','trace_num_layers','mean_time_interval'};
    cols = {'client_num_HFLSnF_fix','group_num_HFLSnF_fix','max_layer_HFLSnF_fix',...
        'time_agg_HFLSnF_fix','transport_time_HFLSnF_fix','solver_seconds_HFLSnF_fix'};
    fields = [shared,cols,{'client_num_FLSnF','client_num_FLnoSnF','matlab_version'}];
    a = load(fullfile(f.folder,f.name),fields{:},'link_indices','link_capacity','time_axis');
    b = load(fullfile(g.folder,g.name),fields{:},'hfl_search_options');
    for k = [shared,{'client_num_FLSnF','client_num_FLnoSnF'}]
        assert(isequal(a.(k{1}),b.(k{1})),'两份归档未配对 %s %s',name,k{1});
    end
    assert(strcmp(name,a.TopoOption) && b.hfl_search_options.MinimizeMaxLayer ...
        && b.hfl_search_options.BeamWidth==12 && b.hfl_search_options.PathsPerLayer==2);
    % 保留原始容量矩阵、链路顺序、完整时间轴及精简的固定基线。
    d = rmfield(a,[cols,{'client_num_FLSnF','client_num_FLnoSnF','matlab_version'}]);
    d.TwoStage = baseline(a);
    d.A5 = baseline(b);
    d.Sources = {f.name,g.name};
    d.SearchOptions = b.hfl_search_options;
    d.Pilot = [];
    if name=="Metro"
        ii = sub2ind([1000 8],pilot(:,2),round(10*pilot(:,1)));
        assert(numel(unique(ii))==160 && isequal(a.topology_seed_matrix(ii),pilot(:,3)));
        assert(isequal(d.A5.Served(ii),pilot(:,6)) && isequal(d.A5.Last(ii),pilot(:,7)));
        assert(isequal(d.TwoStage.Served(ii),pilot(:,4)) && isequal(d.TwoStage.Last(ii),pilot(:,5)));
        d.Pilot = pilot(:,[1 2 3 9 10]);
    end
    save(fullfile(out,name+".mat"),'-struct','d','-v7');
    fprintf('%s  %d snapshots  %d arcs  %.6f / %.6f\n',name,numel(d.topology_seed_matrix),...
        numel(d.link_indices),mean(d.TwoStage.Served,'all'),mean(d.A5.Served,'all'));
end
end

function s = baseline(d)
%BASELINE 保存原四臂计时实验中的固定分层存储转发臂，单位为秒。
s.Served = d.client_num_HFLSnF_fix;
s.Groups = d.group_num_HFLSnF_fix;
s.Last = d.max_layer_HFLSnF_fix;
s.Transport = d.transport_time_HFLSnF_fix;
s.Aggregation = d.time_agg_HFLSnF_fix;
s.Seconds = d.solver_seconds_HFLSnF_fix;
s.Matlab = d.matlab_version;
assert(isequal(s.Transport,100+16*s.Last) && all(s.Seconds(:)>=0));
end
