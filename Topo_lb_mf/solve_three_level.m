function out = solve_three_level(B, clients, R, Cloud, n, L, opt)
% Aggregation slot and client assignment are decided TOGETHER.
%
% A relay may only upload once it has finished gathering, so its upload slot
% must be at or after the arrival of its slowest client. Reachability is
% monotone in the layer index (a client that arrives by layer l can also wait
% for layer l+1), which is exactly why the slot cannot be reserved upstream:
% the number of gathered units is produced by the assignment, not before it.
%
% So: no uplink pre-reservation. For every relay we derive the distinct
% "gathered client set" obtainable at each layer, then coordinate-descend over
% the slot vector, scoring each vector with one exact min-cost flow.
if nargin < 7 || isempty(opt), opt = struct(); end
opt = fill_defaults(opt, numel(clients), L);
clients = clients(:)'; R = R(:)';
out = struct('ActiveRelay', zeros(1,0), 'ActiveSlot', zeros(1,0), ...
    'Client', zeros(1,0), 'ClientRelay', zeros(1,0), 'ClientSlot', zeros(1,0), ...
    'Direct', zeros(1,0), 'Counts', zeros(1,0), 'Covered', 0, 'Served', 0, ...
    'UplinkFlow', 0, 'Cost', 0, 'MaxLayer', 0, 'Valid', true, 'Status', 'unset');
if isempty(clients), out.Status = 'no_client'; return; end
if isempty(R), out.Status = 'no_uplink'; return; end

G = te_graph(B, n, L, opt.CommCost, opt.WaitCost, opt.WaitCap, Cloud);
D = inf(numel(clients), n * L);
for i = 1:numel(clients)
    D(i, :) = hopdist(G.From, G.To, G.Cap, clients(i), n * L)';
end
% Which clients can reach each relay at each layer, and which reach the cloud.
reach = false(numel(clients), numel(R), L);
for j = 1:numel(R)
    for l = 1:L
        reach(:, j, l) = isfinite(D(:, (l-1) * n + R(j)));
    end
end
canDirect = false(numel(clients), L);
for l = 1:L
    canDirect(:, l) = isfinite(D(:, (l-1) * n + Cloud));
end
if ~any(reach(:)) && ~any(canDirect(:))
    out.Status = 'no_uplink'; return;
end
% A slot is admissible only if the relay, once gathered, can still reach the
% cloud from that layer. Gathering without an exit is not delivery, and the
% exit cannot be assumed before the gathering window is known.
canUp = false(numel(R), L);
cloudNodes = (0:L-1) * n + Cloud;
for j = 1:numel(R)
    for l = 1:L
        u = (l-1) * n + R(j);
        dd = hopdist(G.From, G.To, G.Cap, u, n * L);
        canUp(j, l) = any(isfinite(dd(cloudNodes)));
    end
end
% Distinct gathering outcomes per relay; a slot is kept only when it both
% gathers something and can upload.
cand = cell(1, numel(R));
for j = 1:numel(R)
    sets = {}; sl = [];
    for l = 1:L
        if ~canUp(j, l), continue; end
        s = find(reach(:, j, l))';
        if isempty(s), continue; end
        dup = false;
        for k = 1:numel(sets)
            if isequal(sets{k}, s), dup = true; break; end
        end
        if ~dup, sets{end+1} = s; sl(end+1) = l; end %#ok<AGROW>
    end
    if isempty(sl), sl = 0; end
    cand{j} = sl;
end
slots = zeros(1, numel(R));
for j = 1:numel(R)
    if isempty(cand{j}) || all(cand{j} == 0), slots(j) = 0;
    else, slots(j) = max(cand{j}); end
end
[best, bestInfo] = eval_slots(slots);
improved = true;
while improved
    improved = false;
    for j = 1:numel(R)
        for l = cand{j}
            if l == slots(j) || l == 0, continue; end
            trial = slots; trial(j) = l;
            [v, info] = eval_slots(trial);
            if v > best || (v == best && info.Cost < bestInfo.Cost)
                slots = trial; best = v; bestInfo = info; improved = true;
            end
        end
    end
end
out = bestInfo;
out.Covered = best; out.Served = best;
out.UplinkFlow = numel(bestInfo.ActiveRelay);
out.Status = ternary(best > 0, 'optimal', 'no_uplink');
out.Valid = true;
    function [v, info] = eval_slots(sl)
        info = struct('ActiveRelay', zeros(1,0), 'ActiveSlot', zeros(1,0), ...
            'Client', zeros(1,0), 'ClientRelay', zeros(1,0), ...
            'ClientSlot', zeros(1,0), 'Direct', zeros(1,0), ...
            'Counts', zeros(1,0), 'Cost', 0, 'MaxLayer', 0, ...
            'UplinkFlow', 0);
        E0 = numel(G.From);
        s2 = n * L + 1; t2 = n * L + 2;
        f = repmat(s2, numel(clients), 1); t = clients(:);
        c = ones(numel(clients), 1); w = zeros(numel(clients), 1);
        relayArc = zeros(1,0); relayIdx = zeros(1,0);
        nOut = 0;
        for j = 1:numel(R)
            if sl(j) <= 0, continue; end
            node = (sl(j) - 1) * n + R(j);
            f(end+1,1) = node; t(end+1,1) = t2;
            c(end+1,1) = opt.ComputeCap; w(end+1,1) = 0;
            nOut = nOut + 1;
            relayArc(nOut) = E0 + numel(clients) + nOut;
            relayIdx(nOut) = j;
        end
        directArc = zeros(1,0);
        freeUp = max(0, L * opt.UplinkCap - numel(relayIdx));
        if freeUp > 0
            for l = 1:L
                f(end+1,1) = (l-1) * n + Cloud; t(end+1,1) = t2;
                c(end+1,1) = freeUp; w(end+1,1) = opt.DirectPenalty;
                directArc(end+1) = E0 + numel(clients) + numel(relayIdx) + l;
            end
        end
        FromAll = [G.From; f]; ToAll = [G.To; t];
        fl = mcmf_ssp(FromAll, ToAll, [G.Cap; c], [G.Cost; w], s2, t2, numel(clients));
        v = sum(fl(E0 + (1:numel(clients))));
        info.Counts = zeros(1, numel(relayIdx));
        for i = 1:numel(clients)
            if fl(E0 + i) <= 0, continue; end
            g = fl; g(E0 + i) = 0; cur = clients(i); tag = 0; direct = false;
            for step = 1:(n * L + 4)
                nx = 0; hit = 0;
                for e = find(g > 0)'
                    if FromAll(e) == cur, nx = ToAll(e); g(e) = g(e) - 1; hit = e; break; end
                end
                if nx == 0, break; end
                cur = nx;
                k = find(relayArc == hit, 1);
                if ~isempty(k), tag = k; break; end
                if any(directArc == hit), direct = true; break; end
            end
            if direct
                info.Direct(end+1) = clients(i);
            elseif tag > 0
                info.Client(end+1) = clients(i);
                info.ClientRelay(end+1) = R(relayIdx(tag));
                info.ClientSlot(end+1) = sl(relayIdx(tag));
                info.Counts(tag) = info.Counts(tag) + 1;
            end
        end
        info.ActiveRelay = R(relayIdx(relayIdx > 0));
        info.ActiveSlot = sl(relayIdx(relayIdx > 0));
        info.Cost = sum(fl(1:E0) .* G.Cost) + numel(relayIdx) * opt.UplinkCost;
        if ~isempty(info.ClientSlot), info.MaxLayer = max(info.ClientSlot);
        else, info.MaxLayer = 0; end
    end
end

function r = ternary(c, a, b)
if c, r = a; else, r = b; end
end

function o = fill_defaults(o, M, L)
d = struct('CommCost', 10, 'WaitCost', 3, 'WaitCap', 1000, ...
    'ComputeCap', M, 'UplinkCap', M, 'UplinkCost', 15, ...
    'DirectPenalty', 1000, 'BIG', 1e5, 'MaxRelay', M);
f = fieldnames(d);
for k = 1:numel(f)
    if ~isfield(o, f{k}), o.(f{k}) = d.(f{k}); end
end
end
