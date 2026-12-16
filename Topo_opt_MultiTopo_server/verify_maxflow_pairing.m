function verify_maxflow_pairing(outputDir,epochs)
%VERIFY_MAXFLOW_PAIRING 本地校验五份结果的参数、随机种子和两组共用 FL 对照。
%   默认比较完整千轮归档，小规模回归时可以指定结果根目录和前若干轮。
project = fileparts(mfilename('fullpath'));
if nargin<1, outputDir = fullfile(project,'Results','Topo_L8_Dura200_U'); end
if nargin<2, epochs = 1000; end
ref = fullfile(fileparts(project),'Topo_MCMF','Results','Topo_L8_Dura200_U');
fields = {'TopoOption','num_of_nodes','EdgeSet','Cloud','total_util','num_layers',...
    'trace_num_layers','duration','num_wave','mean_time_interval','base_seed',...
    'base_round_time','transport_time_per_layer','agg_time_per_clients','arm_names','arm_layers'};
for name = ["Metro","OPEN","USNET","Germany50","TA2"]
    folder = "Topo_"+name;
    tag = '_fixed_four_arms_util_L8_duration200_epoch';
    d = load(fullfile(outputDir,folder,name+"_two_stage"+tag+epochs+".mat"));
    b = load(fullfile(ref,folder,name+tag+"1000_early.mat"),fields{:},...
        'topology_seed_matrix','client_num_FLSnF','max_layer_FLSnF',...
        'client_num_FLnoSnF','max_layer_FLnoSnF');
    assert(~d.dynamic_edge_search && strcmp(d.hfl_solver,'HFL_SnF_v5'));
    for k = fields
        assert(isequal(d.(k{1}),b.(k{1})),'%s 参数不一致 %s',name,k{1});
    end
    assert(isequal(d.topology_seed_matrix,b.topology_seed_matrix(1:epochs,:)));
    for key = ["HFLSnF_fix","HFLnoSnF_fix","FLSnF","FLnoSnF"]
        count = d.("client_num_"+key);
        layer = d.("max_layer_"+key);
        trans = d.("transport_time_"+key);
        assert(isequal(size(count),size(d.topology_seed_matrix)));
        assert(isequal(trans,100+16*layer) && isequal(d.("time_"+key),mean(trans,1)));
        assert(isequal(d.("cnum_"+key),mean(count,1)));
        if startsWith(key,"FL")
            % 两套实现的 FL 求解器相同，必须逐轮一致，不能只比较均值。
            assert(isequal(count,b.("client_num_"+key)(1:epochs,:)) && ...
                isequal(layer,b.("max_layer_"+key)(1:epochs,:)),...
                '%s 的 %s 对照不匹配，请检查拓扑生成和 MATLAB 版本。',name,key);
        end
    end
    fprintf('%s 配对通过，共 %d 个快照。\n',name,numel(d.topology_seed_matrix));
end
end
