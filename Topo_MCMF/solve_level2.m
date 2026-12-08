function as = solve_level2(dist, clients, relays, slot, capC, directOk, directCap)
% Level 2: client admission as a bipartite b-matching solved by min-cost flow.
% Relay outlets carry capacity capC because compression already happened in
% level 1, where each active relay occupied exactly one uplink unit. Direct
% clients each consume one whole uplink unit and are priced accordingly, so
% a coverage tie is always broken in favour of aggregation.
nc = numel(clients); nr = numel(relays);
as = struct('Client', zeros(1,0), 'Relay', zeros(1,0), 'Slot', zeros(1,0), ...
    'Direct', zeros(1,0), 'Covered', 0);
if nc == 0, return; end
S2 = 1; T2 = 2; bC = 3; bR = bC + nc; bD = bR + nr; N2 = bD + 1;
f = zeros(0,1); t = zeros(0,1); c = zeros(0,1); w = zeros(0,1);
for i = 1:nc
    f(end+1,1) = S2; t(end+1,1) = bC + i - 1; c(end+1,1) = 1; w(end+1,1) = 0;
end
for j = 1:nr
    f(end+1,1) = bR + j - 1; t(end+1,1) = T2; c(end+1,1) = capC; w(end+1,1) = 0;
end
DIRECT_PENALTY = 1000;
for i = 1:nc
    for j = 1:nr
        if isfinite(dist(i, j))
            f(end+1,1) = bC + i - 1; t(end+1,1) = bR + j - 1;
            c(end+1,1) = 1; w(end+1,1) = 0;
        end
    end
end
if directCap > 0 && any(directOk)
    f(end+1,1) = bD; t(end+1,1) = T2; c(end+1,1) = directCap; w(end+1,1) = 0;
    for i = 1:nc
        if directOk(i)
            f(end+1,1) = bC + i - 1; t(end+1,1) = bD;
            c(end+1,1) = 1; w(end+1,1) = DIRECT_PENALTY;
        end
    end
end
if isempty(f), return; end
fl = mcmf_ssp(f, t, c, w, S2, T2, inf);
as.Covered = sum(fl(f == S2));
for i = 1:nc
    se = find(f == S2 & t == bC + i - 1, 1);
    if isempty(se) || fl(se) == 0, continue; end
    hit = false;
    for j = 1:nr
        e = find(f == bC + i - 1 & t == bR + j - 1, 1);
        if ~isempty(e) && fl(e) > 0
            as.Client(end+1) = clients(i);
            as.Relay(end+1) = relays(j);
            as.Slot(end+1) = slot(j);
            hit = true; break;
        end
    end
    if ~hit
        as.Direct(end+1) = clients(i);
    end
end
end
