function out = solve_three_level(B, clients, R, Cloud, n, L, opt)
% Two-graph MCMF replacement for the single-graph integer program.
%
%   F1  uplink reservation.  Each candidate relay injects one unit of supply of
%       capacity 1, so a relay that reaches the cloud has necessarily gathered
%       a whole model into a single unit.  Compression lives HERE, between
%       graphs, never as a non-network row inside one graph.
%
%   F2  client admission AND routing in a single min-cost flow on the residual
%       time-expanded network.  Relay outlets accept up to ComputeCapacity
%       clients because F1 already paid the single uplink unit.  Direct cloud
%       delivery draws on ONE shared budget equal to the uplink units F1 left
%       unused, and costs more, so a coverage tie always prefers aggregation.
%
% Neither graph contains a non-network constraint, so both are solved exactly
% by successive shortest paths.  No optimization toolbox is used.
if nargin < 7 || isempty(opt), opt = struct(); end
opt = fill_defaults(opt, numel(clients), L);
clients = clients(:)'; R = R(:)';
out = struct('ActiveRelay', zeros(1,0), 'ActiveSlot', zeros(1,0), ...
    'Client', zeros(1,0), 'ClientRelay', zeros(1,0), 'ClientSlot', zeros(1,0), ...
    'Direct', zeros(1,0), 'Counts', zeros(1,0), 'Covered', 0, 'Served', 0, ...
    'UplinkFlow', 0, 'Cost', 0, 'MaxLayer', 0, 'Valid', true, 'Status', 'unset');
if isempty(clients), out.Status = 'no_client'; return; end

G = te_graph(B, n, L, opt.CommCost, opt.WaitCost, opt.WaitCap, Cloud);
up = solve_level1(G, R, Cloud, n, L, n * L + 1, n * L + 2, ...
    opt.UplinkCap, opt.BIG, opt.MaxRelay);
out.ActiveRelay = up.Relay; out.ActiveSlot = up.Slot; out.UplinkFlow = up.Fval;
if up.Fval == 0, out.Status = 'no_uplink'; return; end

B2 = B;
for e = 1:numel(G.From)
    if up.Flow(e) <= 0, continue; end
    lu = floor((G.From(e) - 1) / n) + 1; lv = floor((G.To(e) - 1) / n) + 1;
    if lu ~= lv, continue; end
    a = mod(G.From(e) - 1, n) + 1; b = mod(G.To(e) - 1, n) + 1;
    B2(a, b, lu) = max(0, B2(a, b, lu) - up.Flow(e));
end

G2 = te_graph(B2, n, L, opt.CommCost, opt.WaitCost, opt.WaitCap, Cloud);
E0 = numel(G2.From);
s2 = n * L + 1; t2 = n * L + 2;
f = zeros(0,1); t = zeros(0,1); c = zeros(0,1); w = zeros(0,1);
for i = 1:numel(clients)
    f(end+1,1) = s2; t(end+1,1) = clients(i); c(end+1,1) = 1; w(end+1,1) = 0;
end
relayArc = zeros(1, up.Fval);
for j = 1:up.Fval
    node = (up.Slot(j) - 1) * n + up.Relay(j);
    f(end+1,1) = node; t(end+1,1) = t2;
    c(end+1,1) = opt.ComputeCap; w(end+1,1) = 0;
    relayArc(j) = E0 + numel(clients) + j;
end
freeUp = max(0, L * opt.UplinkCap - up.Fval);
directArcs = zeros(1, 0);
if freeUp > 0
    for l = 1:L
        f(end+1,1) = (l-1) * n + Cloud; t(end+1,1) = t2;
        c(end+1,1) = freeUp; w(end+1,1) = opt.DirectPenalty;
        directArcs(end+1) = E0 + numel(clients) + up.Fval + l;
    end
end
if isempty(f), out.Status = 'no_outlet'; return; end
FromAll = [G2.From; f]; ToAll = [G2.To; t];
fl = mcmf_ssp(FromAll, ToAll, [G2.Cap; c], [G2.Cost; w], ...
    s2, t2, numel(clients));
out.Counts = zeros(1, up.Fval);
for i = 1:numel(clients)
    if fl(E0 + i) <= 0, continue; end
    g = fl; g(E0 + i) = 0; cur = clients(i); tag = 0; isDirect = false;
    for step = 1:(n * L + 4)
        nx = 0; hit = 0;
        for e = find(g > 0)'
            if FromAll(e) == cur, nx = ToAll(e); g(e) = g(e) - 1; hit = e; break; end
        end
        if nx == 0, break; end
        cur = nx;
        k = find(relayArc == hit, 1);
        if ~isempty(k), tag = k; break; end
        if any(directArcs == hit), isDirect = true; break; end
    end
    if isDirect
        out.Direct(end+1) = clients(i);
    elseif tag > 0
        out.Client(end+1) = clients(i);
        out.ClientRelay(end+1) = up.Relay(tag);
        out.ClientSlot(end+1) = up.Slot(tag);
        out.Counts(tag) = out.Counts(tag) + 1;
    else
        out.Direct(end+1) = clients(i);
    end
end
out.Covered = numel(out.Client) + numel(out.Direct);
out.Served = out.Covered;
out.Cost = sum(fl(1:E0) .* G2.Cost) + up.Fval * opt.UplinkCost;
out.MaxLayer = max([out.ClientSlot, 1]);
if out.Covered > 0, out.Status = 'optimal'; else, out.Status = 'no_client'; end
end

function o = fill_defaults(o, M, L)
d = struct('CommCost', 10, 'WaitCost', 3, 'WaitCap', 1000, ...
    'ComputeCap', M, 'UplinkCap', M, 'UplinkCost', 15, ...
    'DirectPenalty', 1000, 'BIG', 1e5, 'MaxRelay', M);
f = fieldnames(d);
for k = 1:numel(f)
    if ~isfield(o, f{k}), o.(f{k}) = d.(f{k}); end
end
o.BIG = max(o.BIG, 20 * L * max([o.CommCost, o.WaitCost, o.UplinkCost]));
end
