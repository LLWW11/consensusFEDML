function [flow, fval, tcost] = mcmf_ssp(From, To, Cap, Cost, s, t, maxF)
% Successive-shortest-path min-cost flow with Johnson potentials.
if nargin < 7 || isempty(maxF), maxF = inf; end
From = From(:); To = To(:); Cap = Cap(:); Cost = Cost(:);
E = numel(From);
if E == 0, flow = zeros(0,1); fval = 0; tcost = 0; return; end
N = max([From; To; s; t]);
af = [From; To]; at = [To; From];
ac = [Cap; zeros(E,1)];
rc = Cost;
if any(Cost < 0)
    dd = inf(N,1); dd(s) = 0;
    for it = 1:N
        ch = false;
        for e = 1:E
            if ac(e) <= 0 || isinf(dd(af(e))), continue; end
            nd = dd(af(e)) + rc(e);
            if nd < dd(at(e)) - 1e-12, dd(at(e)) = nd; ch = true; end
        end
        if ~ch, break; end
    end
    dd(isinf(dd)) = 0;
    rc = Cost + dd(From) - dd(To);
end
aw = [rc; -rc];
deg = accumarray(af, 1, [N 1]);
ptr = [0; cumsum(deg)];
adj = zeros(2*E,1); fillc = zeros(N,1);
for e = 1:2*E
    u = af(e); fillc(u) = fillc(u) + 1; adj(ptr(u)+fillc(u)) = e;
end
pot = zeros(N,1);
flow = zeros(E,1); fval = 0; tcost = 0;
while fval < maxF
    dist = inf(N,1); dist(s) = 0;
    prevE = zeros(N,1); done = false(N,1);
    for it = 1:N
        best = inf; u = 0;
        for v = 1:N
            if ~done(v) && dist(v) < best, best = dist(v); u = v; end
        end
        if u == 0, break; end
        done(u) = true;
        for k = ptr(u)+1:ptr(u+1)
            e = adj(k);
            if ac(e) <= 0, continue; end
            v = at(e); nd = dist(u) + aw(e) + pot(u) - pot(v);
            if nd < dist(v) - 1e-12, dist(v) = nd; prevE(v) = e; end
        end
    end
    if isinf(dist(t)), break; end
    for v = 1:N, if ~isinf(dist(v)), pot(v) = pot(v) + dist(v); end, end
    push = maxF - fval; v = t;
    while v ~= s
        e = prevE(v); if e == 0, push = 0; break; end
        push = min(push, ac(e)); v = af(e);
    end
    if push <= 0, break; end
    v = t;
    while v ~= s
        e = prevE(v);
        if e <= E, partner = e + E; else, partner = e - E; end
        ac(e) = ac(e) - push; ac(partner) = ac(partner) + push;
        if e <= E, flow(e) = flow(e) + push; else, flow(e - E) = flow(e - E) - push; end
        v = af(e);
    end
    fval = fval + push;
end
tcost = 0;
for e = 1:E, tcost = tcost + flow(e) * Cost(e); end
end
