function r = snapshot(s,u,epoch)
%SNAPSHOT 三组共享一份网络输入，轮替运行顺序，独立计量求解器墙钟秒数。
r.Seed = s.Seeds(epoch);
r.Util = s.Util(u);
[B,r.Time] = a68.network(s,r.Seed,r.Util);
clients = setdiff(1:s.NumNodes,s.Cloud);
r.Order = circshift(1:3,1-epoch);
results = cell(1,3);
for i = r.Order
    opt = struct('BeamWidth',s.BeamWidth,'PathsPerLayer',s.PathsPerLayer, ...
        'MinimizeMaxLayer',s.MinimizeMaxLayer,'GreedyTimeAware',s.GreedyTimeAware(i), ...
        'BeamTimeAware',s.BeamTimeAware(i));
    timer = tic;
    out = a68.solve_fixed_relay_mcmf(B,clients,s.EdgeSet,s.Cloud,[],opt);
    seconds = toc(timer);
    m = out.Search;
    m.ID = s.ID(i);
    m.SolverRuntime = seconds;
    m.MCMFCalls = out.MCMFCalls;
    m.Served = out.Served;
    m.FullRate = out.Served == numel(clients);
    m.GroupCount = out.GroupCount;
    m.ClientMap = out.ClientMap;
    m.Clients = sort([out.ClientMap{:}]);
    m.Counts = out.Counts;
    m.ReadyLayer = out.ReadyLayer;
    m.ArrivalLayer = out.ArrivalLayer;
    m.ReservedMaxLayer = out.ReservedMaxLayer;
    m.MaxLayer = out.MaxLayer;
    m.TransportTime = s.BaseRoundTime+s.LayerTime*m.MaxLayer;
    m.AggregationTime = 0;
    m.TotalTime = m.TransportTime;
    % 每组以自己的贪心结果为下限。组数和客户端名单均允许跨组变化。
    assert(m.MCMFCalls==1 && m.Served==m.WinningClients && ...
        m.GreedyClients<=m.Served && m.Served<=m.UpperBound);
    assert(numel(m.Clients)==m.Served && numel(unique(m.Clients))==m.Served ...
        && all(ismember(m.Clients,clients)) && m.GroupCount==nnz(m.Counts));
    assert(all(m.ReadyLayer<=m.ArrivalLayer) && m.ReservedMaxLayer<=s.NumLayers ...
        && m.MaxLayer==max([0 m.ArrivalLayer(m.Counts>0)]) && (m.MaxLayer==0)==(m.Served==0));
    results{i} = m;
end
r.Metrics = [results{:}];
assert(isscalar(unique([r.Metrics.UpperBound])) && results{1}.GreedyClients==results{3}.GreedyClients);
end
