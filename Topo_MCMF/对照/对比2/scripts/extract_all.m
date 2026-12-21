function extract_all()
%EXTRACT_ALL  Read the two reference batches and current MCMF archives into
%one per-snapshot table.  No source .m files are modified.
outdir = 'D:\1\1myworkcode\Topo_MCMF\对照\对比2\data';
if ~isfolder(outdir), mkdir(outdir); end

root = 'D:\1\1myworkcode\Topo_MCMF\对照';
dynroot = 'D:\1\1myworkcode\Topo_MCMF\动态边缘\Topo_MCMF_Dynamic_V2\Results\Dynamic_MCMF_V2';
topos = {'Metro','OPEN','USNET','Germany50','TA2'};

col = struct();
col.Topology = {}; col.U = []; col.Round = []; col.Seed = []; col.Clients = [];
schemes = {'Fixed2','MCMFFixed','MCMFDyn','HistFixed','HistDyn'};
for s = 1:numel(schemes)
    base = schemes{s};
    col.([base '_Served']) = [];
    col.([base '_Groups']) = [];
    col.([base '_MaxLayer']) = [];
    col.([base '_Transport']) = [];
    col.([base '_Full']) = [];
    col.([base '_Zero']) = [];
end
col.Fixed2_SolverMs = [];
col.MCMFFixed_SolverMs = [];
col.MCMFDyn_SolverMs = [];
col.MCMFDyn_BaseSolverMs = [];
col.MCMFDyn_ExtraMs = [];
col.MCMFDyn_NewRelays = [];
col.MCMFDyn_Dropped = [];
col.MCMFDyn_Stop = {};
col.MCMFDyn_Iterations = [];
col.MCMFDyn_Certified = [];
col.MCMFDyn_UpperAll = [];
col.MCMFDyn_UpperFixed = [];
col.MCMFDyn_PrecheckCalls = [];
col.MCMFDyn_LocalCalls = [];
col.MCMFDyn_RefineCalls = [];
col.HistDyn_Edges = [];
col.HistDyn_ExceedsFixed = [];
col.HistFixed_Edges = [];

for t = 1:numel(topos)
    name = topos{t};
    f2 = fullfile(root,'TopoOpt_2StageMF_MultiTopo_server','TopoOpt_2StageMF_MultiTopo_server','Results','Topo_L8_Dura200_U',['Topo_' name], [name '_two_stage_fixed_four_arms_util_L8_duration200_epoch1000.mat']);
    fm = fullfile(root,'Topo_MCMF_timed_server','Topo_MCMF_timed_server','Results','Topo_L8_Dura200_U_timed',['Topo_' name], [name '_fixed_four_arms_util_L8_duration200_epoch1000_early_timed.mat']);
    dm = fullfile(dynroot,['Topo_' name],[name '_dynamic_v2_L8_duration200_epoch1000.mat']);
    if strcmp(name,'Metro')
        hm = fullfile('D:\1\1myworkcode\Topo_other','OPEN','Result_U','Metro_Wave5_Layer8_Cloud18_Edge6','Results_epoch_1000.mat');
    elseif strcmp(name,'OPEN')
        hm = fullfile('D:\1\1myworkcode\Topo_other','OPEN','Result_JICN3','jieguo_OPEN_epoch1000.mat');
    elseif strcmp(name,'USNET')
        hm = fullfile('D:\1\1myworkcode\Topo_other','USNET9','Result_JICN3','jieguo_USNET9_epoch1000.mat');
    elseif strcmp(name,'Germany50')
        hm = fullfile('D:\1\1myworkcode\Topo_other','Germany50','Result_JICN3','jieguo_Germany50_epoch1000.mat');
    else
        hm = fullfile('D:\1\1myworkcode\Topo_other','TA2','Result_JICN3','jieguo_TA2_epoch1000.mat');
    end
    assert(isfile(f2), 'missing %s', f2);
    assert(isfile(fm), 'missing %s', fm);
    assert(isfile(dm), 'missing %s', dm);
    assert(isfile(hm), 'missing %s', hm);
    F2 = load(f2); FM = load(fm); DM = load(dm); H = load(hm);

    n = double(F2.num_of_nodes); cloud = double(F2.Cloud);
    nClients = numel(setdiff(1:n, cloud));
    L = double(F2.num_layers);
    assert(L == 8 && nClients == double(F2.num_of_nodes)-1);
    assert(strcmp(F2.TopoOption,name) && strcmp(FM.TopoOption,name) && strcmp(DM.settings.Topology,name));
    assert(strcmp(H.TopoOption,name) || (strcmp(name,'USNET') && strcmp(H.TopoOption,'USNET')));
    assert(isequal(double(F2.EdgeSet), double(FM.EdgeSet)) && isequal(double(F2.EdgeSet), double(DM.settings.EdgeSet)) && isequal(double(F2.EdgeSet), double(H.EdgeSet)));
    assert(isequal(F2.topology_seed_matrix, FM.topology_seed_matrix) && isequal(F2.topology_seed_matrix, DM.topology_seed_matrix));
    assert(isequal(double(F2.total_util), double(H.total_util)) && isequal(double(F2.total_util), double(DM.settings.Util)));
    assert(double(H.num_layers)==8 && double(H.duration)==200 && double(H.num_wave)==5 && double(H.epoch_num)==1000);
    assert(isequal(double(F2.EdgeSet), double(H.EdgeSet)));

    % --- server fixed two-stage ---
    f2s = double(F2.client_num_HFLSnF_fix); f2g = double(F2.group_num_HFLSnF_fix);
    f2l = double(F2.max_layer_HFLSnF_fix); f2t = double(F2.transport_time_HFLSnF_fix);
    f2ms = 1000*double(F2.solver_seconds_HFLSnF_fix);
    assert(max(abs(f2t(:) - (100 + 16*f2l(:)))) < 1e-9);

    % --- timed fixed MCMF ---
    fms = double(FM.client_num_HFLSnF_fix); fmg = double(FM.group_num_HFLSnF_fix);
    fml = double(FM.max_layer_HFLSnF_fix); fmt = double(FM.transport_time_HFLSnF_fix);
    fmms = 1000*double(FM.solver_seconds_HFLSnF_fix);
    assert(max(abs(fmt(:) - (100 + 16*fml(:)))) < 1e-9);

    % --- dynamic MCMF ---
    dms = double(DM.dynamic.Served); dmg = double(DM.dynamic.Groups);
    dml = double(DM.dynamic.MaxLayer); dmt = double(DM.dynamic.TransportTime);
    dmms = 1000*double(DM.dynamic.Seconds);
    dmBase = double(DM.fixed.Served); dmBaseG = double(DM.fixed.Groups);
    dmBaseL = double(DM.fixed.MaxLayer); dmBaseT = double(DM.fixed.TransportTime);
    dmBaseMs = 1000*double(DM.fixed.Seconds);
    dmExtra = 1000*double(DM.stats.ExtraSeconds);
    assert(max(abs(dmt(:) - (100 + 16*dml(:)))) < 1e-9);
    assert(max(abs(dmt(:) - double(DM.dynamic.TransportTime(:)))) < 1e-9);
    % timed fixed MCMF and same-run fixed A5 should agree on all non-timing metrics
    assert(isequal(dmBase, fms) && isequal(dmBaseG, fmg) && isequal(dmBaseL, fml));
    assert(max(abs(dmBaseT(:) - fmt(:))) < 1e-9);
    assert(max(abs(double(DM.stats.TotalSeconds(:)) - double(DM.dynamic.Seconds(:)))) < 1e-9);

    % --- historical batch ---
    [hds, hdg, hdl, hde, hdx, hfs, hfg, hfl] = hist_metrics(H, nClients);
    hfe = numel(H.EdgeSet);
    assert(isequal(double(H.client_num_HFLSnF_fix), hfs));
    assert(isequal(double(H.group_num_HFLSnF_fix), hfg));
    assert(isequal(double(H.max_layer_HFLSnF_fix), hfl));

    % --- new/dropped relays in dynamic MCMF ---
    newRel = zeros(size(dms)); dropRel = zeros(size(dms));
    for u = 1:size(dms,2)
        for r = 1:size(dms,1)
            a = DM.fixed.Relays{r,u}; b = DM.dynamic.Relays{r,u};
            newRel(r,u) = numel(setdiff(b,a));
            dropRel(r,u) = numel(setdiff(a,b));
        end
    end

    R = repmat((1:1000)',1,8); UU = repmat((1:8)/10,1000,1);
    nrow = 8000;
    col.Topology = [col.Topology; repmat({name},nrow,1)];
    col.U = [col.U; UU(:)];
    col.Round = [col.Round; R(:)];
    col.Seed = [col.Seed; 20260711 + R(:) - 1];
    col.Clients = [col.Clients; repmat(nClients,nrow,1)];
    % append scalar scheme blocks
    col.Fixed2_Served = [col.Fixed2_Served; f2s(:)];
    col.Fixed2_Groups = [col.Fixed2_Groups; f2g(:)];
    col.Fixed2_MaxLayer = [col.Fixed2_MaxLayer; f2l(:)];
    col.Fixed2_Transport = [col.Fixed2_Transport; f2t(:)];
    col.Fixed2_Full = [col.Fixed2_Full; double(f2s(:) == nClients)];
    col.Fixed2_Zero = [col.Fixed2_Zero; double(f2s(:) == 0)];
    col.Fixed2_SolverMs = [col.Fixed2_SolverMs; f2ms(:)];

    col.MCMFFixed_Served = [col.MCMFFixed_Served; fms(:)];
    col.MCMFFixed_Groups = [col.MCMFFixed_Groups; fmg(:)];
    col.MCMFFixed_MaxLayer = [col.MCMFFixed_MaxLayer; fml(:)];
    col.MCMFFixed_Transport = [col.MCMFFixed_Transport; fmt(:)];
    col.MCMFFixed_Full = [col.MCMFFixed_Full; double(fms(:) == nClients)];
    col.MCMFFixed_Zero = [col.MCMFFixed_Zero; double(fms(:) == 0)];
    col.MCMFFixed_SolverMs = [col.MCMFFixed_SolverMs; fmms(:)];

    col.MCMFDyn_Served = [col.MCMFDyn_Served; dms(:)];
    col.MCMFDyn_Groups = [col.MCMFDyn_Groups; dmg(:)];
    col.MCMFDyn_MaxLayer = [col.MCMFDyn_MaxLayer; dml(:)];
    col.MCMFDyn_Transport = [col.MCMFDyn_Transport; dmt(:)];
    col.MCMFDyn_Full = [col.MCMFDyn_Full; double(dms(:) == nClients)];
    col.MCMFDyn_Zero = [col.MCMFDyn_Zero; double(dms(:) == 0)];
    col.MCMFDyn_SolverMs = [col.MCMFDyn_SolverMs; dmms(:)];
    col.MCMFDyn_BaseSolverMs = [col.MCMFDyn_BaseSolverMs; dmBaseMs(:)];
    col.MCMFDyn_ExtraMs = [col.MCMFDyn_ExtraMs; dmExtra(:)];
    col.MCMFDyn_NewRelays = [col.MCMFDyn_NewRelays; newRel(:)];
    col.MCMFDyn_Dropped = [col.MCMFDyn_Dropped; dropRel(:)];
    stops = DM.stats.Stop(:);
    col.MCMFDyn_Stop = [col.MCMFDyn_Stop; cellstr(string(stops))];
    col.MCMFDyn_Iterations = [col.MCMFDyn_Iterations; double(DM.stats.Iterations(:))];
    col.MCMFDyn_Certified = [col.MCMFDyn_Certified; double(DM.stats.Certified(:))];
    col.MCMFDyn_UpperAll = [col.MCMFDyn_UpperAll; double(DM.stats.UpperAll(:))];
    col.MCMFDyn_UpperFixed = [col.MCMFDyn_UpperFixed; double(DM.stats.UpperFixed(:))];
    col.MCMFDyn_PrecheckCalls = [col.MCMFDyn_PrecheckCalls; double(DM.stats.PrecheckCalls(:))];
    col.MCMFDyn_LocalCalls = [col.MCMFDyn_LocalCalls; double(DM.stats.LocalCalls(:))];
    col.MCMFDyn_RefineCalls = [col.MCMFDyn_RefineCalls; double(DM.stats.RefineCalls(:))];

    col.HistFixed_Served = [col.HistFixed_Served; hfs(:)];
    col.HistFixed_Groups = [col.HistFixed_Groups; hfg(:)];
    col.HistFixed_MaxLayer = [col.HistFixed_MaxLayer; hfl(:)];
    col.HistFixed_Transport = [col.HistFixed_Transport; (100 + 16*hfl(:))];
    col.HistFixed_Full = [col.HistFixed_Full; double(hfs(:) == nClients)];
    col.HistFixed_Zero = [col.HistFixed_Zero; double(hfs(:) == 0)];

    col.HistDyn_Served = [col.HistDyn_Served; hds(:)];
    col.HistDyn_Groups = [col.HistDyn_Groups; hdg(:)];
    col.HistDyn_MaxLayer = [col.HistDyn_MaxLayer; hdl(:)];
    col.HistDyn_Transport = [col.HistDyn_Transport; (100 + 16*hdl(:))];
    col.HistDyn_Full = [col.HistDyn_Full; double(hds(:) == nClients)];
    col.HistDyn_Zero = [col.HistDyn_Zero; double(hds(:) == 0)];
    col.HistDyn_Edges = [col.HistDyn_Edges; hde(:)];
    col.HistDyn_ExceedsFixed = [col.HistDyn_ExceedsFixed; double(hde(:) > hfe)];
    col.HistFixed_Edges = [col.HistFixed_Edges; repmat(hfe,nrow,1)];

    fprintf('%s: fixed2 %.4f, MCMF %.4f, MCMFdyn %.4f, histfix %.4f, histdyn %.4f\n', ...
        name, mean(f2s(:)), mean(fms(:)), mean(dms(:)), mean(hfs(:)), mean(hds(:)));
end

names = {'Topology','U','Round','Seed','Clients', ...
    'Fixed2_Served','Fixed2_Groups','Fixed2_MaxLayer','Fixed2_Transport','Fixed2_Full','Fixed2_Zero','Fixed2_SolverMs', ...
    'MCMFFixed_Served','MCMFFixed_Groups','MCMFFixed_MaxLayer','MCMFFixed_Transport','MCMFFixed_Full','MCMFFixed_Zero','MCMFFixed_SolverMs', ...
    'MCMFDyn_Served','MCMFDyn_Groups','MCMFDyn_MaxLayer','MCMFDyn_Transport','MCMFDyn_Full','MCMFDyn_Zero','MCMFDyn_SolverMs','MCMFDyn_BaseSolverMs','MCMFDyn_ExtraMs', ...
    'MCMFDyn_NewRelays','MCMFDyn_Dropped','MCMFDyn_Stop','MCMFDyn_Iterations','MCMFDyn_Certified','MCMFDyn_UpperAll','MCMFDyn_UpperFixed','MCMFDyn_PrecheckCalls','MCMFDyn_LocalCalls','MCMFDyn_RefineCalls', ...
    'HistFixed_Served','HistFixed_Groups','HistFixed_MaxLayer','HistFixed_Transport','HistFixed_Full','HistFixed_Zero', ...
    'HistDyn_Served','HistDyn_Groups','HistDyn_MaxLayer','HistDyn_Transport','HistDyn_Full','HistDyn_Zero','HistDyn_Edges','HistDyn_ExceedsFixed','HistFixed_Edges'};
T = table(col.Topology, col.U, col.Round, col.Seed, col.Clients, ...
    col.Fixed2_Served, col.Fixed2_Groups, col.Fixed2_MaxLayer, col.Fixed2_Transport, col.Fixed2_Full, col.Fixed2_Zero, col.Fixed2_SolverMs, ...
    col.MCMFFixed_Served, col.MCMFFixed_Groups, col.MCMFFixed_MaxLayer, col.MCMFFixed_Transport, col.MCMFFixed_Full, col.MCMFFixed_Zero, col.MCMFFixed_SolverMs, ...
    col.MCMFDyn_Served, col.MCMFDyn_Groups, col.MCMFDyn_MaxLayer, col.MCMFDyn_Transport, col.MCMFDyn_Full, col.MCMFDyn_Zero, col.MCMFDyn_SolverMs, col.MCMFDyn_BaseSolverMs, col.MCMFDyn_ExtraMs, ...
    col.MCMFDyn_NewRelays, col.MCMFDyn_Dropped, col.MCMFDyn_Stop, col.MCMFDyn_Iterations, col.MCMFDyn_Certified, col.MCMFDyn_UpperAll, col.MCMFDyn_UpperFixed, col.MCMFDyn_PrecheckCalls, col.MCMFDyn_LocalCalls, col.MCMFDyn_RefineCalls, ...
    col.HistFixed_Served, col.HistFixed_Groups, col.HistFixed_MaxLayer, col.HistFixed_Transport, col.HistFixed_Full, col.HistFixed_Zero, ...
    col.HistDyn_Served, col.HistDyn_Groups, col.HistDyn_MaxLayer, col.HistDyn_Transport, col.HistDyn_Full, col.HistDyn_Zero, col.HistDyn_Edges, col.HistDyn_ExceedsFixed, col.HistFixed_Edges, ...
    'VariableNames', names);
assert(height(T) == 40000);
writetable(T, fullfile(outdir,'per_snapshot.csv'));
fprintf('wrote %s (%d rows, %d cols)\n', fullfile(outdir,'per_snapshot.csv'), height(T), width(T));
end

function [dynServed, dynGroups, dynMaxLayer, dynEdges, dynExceeds, fixServed, fixGroups, fixMaxLayer] = hist_metrics(H, nClients)
[nR, nU] = size(H.client_num_HFLSnF);
dynServed = zeros(nR,nU); dynGroups = zeros(nR,nU); dynMaxLayer = zeros(nR,nU);
dynEdges = zeros(nR,nU); dynExceeds = zeros(nR,nU);
for u = 1:nU
    for r = 1:nR
        c = H.client_num_HFLSnF{r,u};
        d = c{1};
        dynServed(r,u) = sum(double(d));
        g = H.group_num_HFLSnF{r,u};
        gg = double(g{1});
        if isempty(gg), dynGroups(r,u) = 0; else dynGroups(r,u) = sum(gg(:)); end
        l = H.max_layer_HFLSnF{r,u};
        ll = double(l{1});
        if isempty(ll), dynMaxLayer(r,u) = 0; else dynMaxLayer(r,u) = max(ll(:)); end
        e = H.DynEdgeSet{r,u};
        dynEdges(r,u) = numel(e{1});
        dynExceeds(r,u) = double(dynEdges(r,u) > numel(H.EdgeSet));
    end
end
fixServed = double(H.client_num_HFLSnF_fix);
fixGroups = double(H.group_num_HFLSnF_fix);
fixMaxLayer = double(H.max_layer_HFLSnF_fix);
assert(isequal(size(dynServed), size(fixServed)));
assert(all(dynServed(:) <= nClients) && all(fixServed(:) <= nClients));
end
