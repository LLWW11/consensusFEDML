function r = ref_two_phase(c)
% The reference: Topo_opt's two-phase max-flow. Never modified, only called.
[groupNum, clientNum, maxLayer, map] = HFL_SnF_v5(c.B, c.ClientSet, c.EdgeSet, ...
    c.Cloud, c.n, c.L);
r = struct();
r.GroupNum = groupNum;
r.ClientNum = clientNum;            % per EdgeSet position
r.MaxLayer = maxLayer;
r.Map = map;                        % per EdgeSet position -> client ids
r.Served = sum(clientNum);
r.ServedClients = unique([map{:}]);
r.Relays = c.EdgeSet(clientNum > 0);
end
