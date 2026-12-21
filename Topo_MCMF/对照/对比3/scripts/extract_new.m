function extract_new()
%EXTRACT_NEW  Extract the new server dynamic two-stage results into a
%per-snapshot CSV and verify the fixed arm against the server fixed archive.
outdir = 'D:\1\1myworkcode\Topo_MCMF\对照\对比3\data';
if ~isfolder(outdir), mkdir(outdir); end

root = 'D:\1\1myworkcode\Topo_MCMF\对照';
dynroot = 'D:\1\1myworkcode\Topo_MCMF\对照\TopoOpt_2StageMF_MultiTopo_server\Topo_2StageMF_Dynamic_server\Results\Dynamic_2StageMF';
topos = {'Metro','OPEN','USNET','Germany50','TA2'};
N = 1000;

col = struct();
col.Topology = {}; col.U = []; col.Round = []; col.Seed = []; col.Clients = [];
keys = {'Dyn2S_FixedServed','Dyn2S_FixedGroups','Dyn2S_FixedMaxLayer','Dyn2S_FixedTransport','Dyn2S_FixedFull','Dyn2S_FixedZero','Dyn2S_FixedMs', ...
        'Dyn2S_FixedEdgesTotal','Dyn2S_FixedInitialEdges','Dyn2S_Served','Dyn2S_Groups','Dyn2S_MaxLayer','Dyn2S_Transport','Dyn2S_Full','Dyn2S_Zero','Dyn2S_Ms','Dyn2S_ExtraMs', ...
        'Dyn2S_SearchServed','Dyn2S_SearchGap','Dyn2S_Rounds','Dyn2S_AttemptsOpen','Dyn2S_AttemptsSwap','Dyn2S_AttemptsClose', ...
        'Dyn2S_AcceptedOpen','Dyn2S_AcceptedSwap','Dyn2S_AcceptedClose','Dyn2S_Candidates','Dyn2S_LossRound','Dyn2S_ReplayChanged', ...
        'Dyn2S_NewRelays','Dyn2S_DroppedRelays','Dyn2S_Edges'};
for k = 1:numel(keys), col.(keys{k}) = []; end

for t = 1:numel(topos)
    name = topos{t};
    dynfile = fullfile(dynroot,['Topo_' name],[name '_dynamic_2stage_clientonly_L8_duration200_epoch1000.mat']);
    fixfile = fullfile(root,'TopoOpt_2StageMF_MultiTopo_server','TopoOpt_2StageMF_MultiTopo_server','Results','Topo_L8_Dura200_U',['Topo_' name],[name '_two_stage_fixed_four_arms_util_L8_duration200_epoch1000.mat']);
    assert(isfile(dynfile), 'missing %s', dynfile);
    assert(isfile(fixfile), 'missing %s', fixfile);
    D = load(dynfile); F = load(fixfile);
    n = double(D.settings.NumNodes); cloud = double(D.settings.Cloud);
    nClients = numel(setdiff(1:n,cloud));
    assert(nClients == double(F.num_of_nodes)-1 && double(D.settings.Layers)==8 && double(F.num_layers)==8);
    assert(strcmp(D.settings.Topology,name) && strcmp(F.TopoOption,name));
    assert(isequal(double(F.EdgeSet), double(D.settings.EdgeSet)));
    assert(isequal(F.topology_seed_matrix, D.topology_seed_matrix));
    assert(isequal(double(F.total_util), double(D.settings.Util)));

    fs = double(D.fixed.Served); fg = double(D.fixed.Groups); fl = double(D.fixed.MaxLayer);
    ft = double(D.fixed.TransportTime); fms = 1000*double(D.fixed.Seconds);
    ds = double(D.dynamic.Served); dg = double(D.dynamic.Groups); dl = double(D.dynamic.MaxLayer);
    dt = double(D.dynamic.TransportTime); dms = 1000*double(D.dynamic.Seconds);
    dmExtra = dms - fms;
    assert(max(abs(ft(:) - (100 + 16*fl(:)))) < 1e-9);
    assert(max(abs(dt(:) - (100 + 16*dl(:)))) < 1e-9);
    assert(max(abs(fms(:) - 1000*double(D.fixed.Seconds(:)))) < 1e-9);
    assert(max(abs(fs(:) - double(F.client_num_HFLSnF_fix(:)))) == 0);
    assert(max(abs(fg(:) - double(F.group_num_HFLSnF_fix(:)))) == 0);
    assert(max(abs(fl(:) - double(F.max_layer_HFLSnF_fix(:)))) == 0);
    assert(max(abs(ft(:) - double(F.transport_time_HFLSnF_fix(:)))) < 1e-9);
    badMap = 0;
    fRelaysTotal = zeros(N,8); fInitial = zeros(N,8); newRel = zeros(N,8); dropRel = zeros(N,8); dynEdges = zeros(N,8);
    searchServed = zeros(N,8); rounds = zeros(N,8);
    att = zeros(N,8,3); acc = zeros(N,8,3);
    cand = cell(N,8);
    for u = 1:8
        for r = 1:N
            s = D.stats(r,u);
            searchServed(r,u) = s.SearchServed;
            rounds(r,u) = s.Rounds;
            att(r,u,:) = reshape(s.Attempts,1,1,3);
            acc(r,u,:) = reshape(s.Accepted,1,1,3);
            cand{r,u} = s.Candidates;
        end
    end
    for u = 1:8
        for r = 1:N
            a = D.fixed; b = D.dynamic;
            if ~isequal(a.Map{r,u}, F.actual_c2e_map_HFLSnF_fix{r,u}), badMap = badMap + 1; end
            fRelaysTotal(r,u) = numel(a.Relays{r,u});
            fInitial(r,u) = nnz(double(a.Counts{r,u}) > 0);
            newRel(r,u) = numel(setdiff(b.Relays{r,u}, a.Relays{r,u}));
            dropRel(r,u) = numel(setdiff(a.Relays{r,u}, b.Relays{r,u}));
            dynEdges(r,u) = numel(b.Relays{r,u});
        end
    end
    assert(badMap == 0, '%s: %d fixed maps differ from server archive', name, badMap);
    fprintf('%s fixed equality OK; mean fixed %.4f dyn %.4f; fixedMs %.2f dynMs %.2f\n', name, mean(fs(:)), mean(ds(:)), mean(fms(:)), mean(dms(:)));

    R = repmat((1:N)',1,8); UU = repmat((1:8)/10,N,1);
    nrow = N*8;
    col.Topology = [col.Topology; repmat({name},nrow,1)];
    col.U = [col.U; UU(:)];
    col.Round = [col.Round; R(:)];
    col.Seed = [col.Seed; 20260711 + R(:) - 1];
    col.Clients = [col.Clients; repmat(nClients,nrow,1)];

    col.Dyn2S_FixedServed = [col.Dyn2S_FixedServed; fs(:)];
    col.Dyn2S_FixedGroups = [col.Dyn2S_FixedGroups; fg(:)];
    col.Dyn2S_FixedMaxLayer = [col.Dyn2S_FixedMaxLayer; fl(:)];
    col.Dyn2S_FixedTransport = [col.Dyn2S_FixedTransport; ft(:)];
    col.Dyn2S_FixedFull = [col.Dyn2S_FixedFull; double(fs(:) == nClients)];
    col.Dyn2S_FixedZero = [col.Dyn2S_FixedZero; double(fs(:) == 0)];
    col.Dyn2S_FixedMs = [col.Dyn2S_FixedMs; fms(:)];
    col.Dyn2S_FixedEdgesTotal = [col.Dyn2S_FixedEdgesTotal; fRelaysTotal(:)];
    col.Dyn2S_FixedInitialEdges = [col.Dyn2S_FixedInitialEdges; fInitial(:)];
    col.Dyn2S_Served = [col.Dyn2S_Served; ds(:)];
    col.Dyn2S_Groups = [col.Dyn2S_Groups; dg(:)];
    col.Dyn2S_MaxLayer = [col.Dyn2S_MaxLayer; dl(:)];
    col.Dyn2S_Transport = [col.Dyn2S_Transport; dt(:)];
    col.Dyn2S_Full = [col.Dyn2S_Full; double(ds(:) == nClients)];
    col.Dyn2S_Zero = [col.Dyn2S_Zero; double(ds(:) == 0)];
    col.Dyn2S_Ms = [col.Dyn2S_Ms; dms(:)];
    col.Dyn2S_ExtraMs = [col.Dyn2S_ExtraMs; dmExtra(:)];
    col.Dyn2S_SearchServed = [col.Dyn2S_SearchServed; searchServed(:)];
    col.Dyn2S_SearchGap = [col.Dyn2S_SearchGap; searchServed(:) - ds(:)];
    col.Dyn2S_Rounds = [col.Dyn2S_Rounds; rounds(:)];
    col.Dyn2S_AttemptsOpen = [col.Dyn2S_AttemptsOpen; reshape(att(:,:,1),[],1)];
    col.Dyn2S_AttemptsSwap = [col.Dyn2S_AttemptsSwap; reshape(att(:,:,2),[],1)];
    col.Dyn2S_AttemptsClose = [col.Dyn2S_AttemptsClose; reshape(att(:,:,3),[],1)];
    col.Dyn2S_AcceptedOpen = [col.Dyn2S_AcceptedOpen; reshape(acc(:,:,1),[],1)];
    col.Dyn2S_AcceptedSwap = [col.Dyn2S_AcceptedSwap; reshape(acc(:,:,2),[],1)];
    col.Dyn2S_AcceptedClose = [col.Dyn2S_AcceptedClose; reshape(acc(:,:,3),[],1)];
    candCount = zeros(N,8);
    for u = 1:8, for r = 1:N, candCount(r,u) = numel(cand{r,u}); end, end
    col.Dyn2S_Candidates = [col.Dyn2S_Candidates; candCount(:)];
    col.Dyn2S_LossRound = [col.Dyn2S_LossRound; double(ds(:) < fs(:))];
    col.Dyn2S_ReplayChanged = [col.Dyn2S_ReplayChanged; double(searchServed(:) ~= ds(:))];
    col.Dyn2S_NewRelays = [col.Dyn2S_NewRelays; newRel(:)];
    col.Dyn2S_DroppedRelays = [col.Dyn2S_DroppedRelays; dropRel(:)];
    col.Dyn2S_Edges = [col.Dyn2S_Edges; dynEdges(:)];
end

names = [{'Topology','U','Round','Seed','Clients'}, keys];
args = cell(1,numel(keys));
for k = 1:numel(keys)
    assert(numel(col.(keys{k})) == 40000, '%s has %d rows', keys{k}, numel(col.(keys{k})));
    args{k} = col.(keys{k});
end
T = table(col.Topology,col.U,col.Round,col.Seed,col.Clients,args{:},'VariableNames',names);
assert(height(T) == 40000);
writetable(T,fullfile(outdir,'new_dynamic_two_stage.csv'));
fprintf('wrote %s (%d rows, %d cols)\n',fullfile(outdir,'new_dynamic_two_stage.csv'),height(T),width(T));
end
