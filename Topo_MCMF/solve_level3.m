function info = solve_level3(B, as, cloud, n, L, commCost, waitCost, waitCap)
% Level 3: instantiate every admitted assignment as a concrete path and
% report which ones cannot be routed. The caller shrinks the admission and
% retries, so the loop is monotone and terminates.
info = struct('Routable', zeros(1,0), 'Fail', zeros(1,0), 'Cost', 0);
G = te_graph(B, n, L, commCost, waitCost, waitCap);
N = G.NT;
% Relay outlets: the reserved slot of each relay is where it delivers.
relayOf = containers.Map('KeyType', 'double', 'ValueType', 'double');
for k = 1:numel(as.Client)
    relayOf(as.Client(k)) = as.Relay(k);
end
srcSlot = containers.Map('KeyType', 'double', 'ValueType', 'double');
for k = 1:numel(as.Client)
    srcSlot(as.Client(k)) = as.Slot(k);
end
for k = 1:numel(as.Client)
    c = as.Client(k);
    startNode = (1 - 1) * n + c;
    d = hopdist(G.From, G.To, G.Cap, startNode, N);
    target = (srcSlot(c) - 1) * n + relayOf(c);
    if isfinite(d(target))
        info.Routable(end+1) = c;
        info.Cost = info.Cost + d(target) * commCost;
    else
        info.Fail(end+1) = c;
    end
end
for k = 1:numel(as.Direct)
    c = as.Direct(k);
    d = hopdist(G.From, G.To, G.Cap, c, N);
    ok = false; best = inf;
    for l = 1:L
        v = d((l-1)*n + cloud);
        if v < best, best = v; ok = true; end
    end
    if ok && isfinite(best)
        info.Routable(end+1) = c;
        info.Cost = info.Cost + best * commCost;
    else
        info.Fail(end+1) = c;
    end
end
info.Cost = info.Cost + numel(info.Routable) * 0;
end
