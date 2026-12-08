function up = solve_level1(G, R, Cloud, n, L, s1, t1, uplinkCap, BIG, maxRelay)
% Level 1: exact uplink reservation.
% Each candidate relay contributes one token of capacity 1, so a relay that
% reaches the cloud has necessarily gathered a whole model into one unit.
% Compression is therefore modelled BETWEEN graphs, never inside one graph.
up = struct('Relay', zeros(1,0), 'Slot', zeros(1,0), 'Fval', 0, ...
    'Flow', zeros(0,1), 'Cost', 0);
if isempty(R), return; end
E0 = numel(G.From);
cl = (Cloud + ((1:L) - 1) * n)';
f = [s1 * ones(numel(R),1); cl];
t = [R(:); repmat(t1, L, 1)];
c = [ones(numel(R),1); repmat(uplinkCap, L, 1)];
w = [zeros(numel(R),1); repmat(-BIG, L, 1)];
fl = mcmf_ssp([G.From; f], [G.To; t], [G.Cap; c], [G.Cost; w], s1, t1, maxRelay);
tok = fl(1:E0);
up.Flow = tok;
up.Cost = sum(fl(E0 + (1:numel(R))) .* 0) + sum(tok .* G.Cost);
% Trace each reserved token forward to its sink to learn the reserved slot.
for k = 1:numel(R)
    if fl(E0 + k) <= 0, continue; end
    cur = R(k); g = tok; slot = 1;
    for step = 1:(n * L + 4)
        nxt = 0;
        for e = find(g > 0)'
            if G.From(e) == cur
                nxt = G.To(e); g(e) = g(e) - 1; break;
            end
        end
        if nxt == 0, break; end
        cur = nxt;
        slot = floor((cur - 1) / n) + 1;
    end
    up.Relay(end+1) = R(k);
    up.Slot(end+1) = slot;
end
up.Fval = numel(up.Relay);
end
