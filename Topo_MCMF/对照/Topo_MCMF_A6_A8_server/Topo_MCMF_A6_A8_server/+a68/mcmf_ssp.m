function [flow, fval, tcost] = mcmf_ssp(From, To, Cap, Cost, s, t, maxF)
%MCMF_SSP 按最短增广路求给定流量上限内的最小费用最大流。
% Successive-shortest-path min-cost flow with Johnson potentials.
% Negative costs are supported: the initial potentials come from Bellman-Ford
% on the initial residual graph so that every reduced cost starts nonnegative.
if nargin < 7 || isempty(maxF), maxF = inf; end
From = From(:); To = To(:); Cap = Cap(:); Cost = Cost(:);
E = numel(From);
if E == 0
    flow = zeros(0,1); fval = 0; tcost = 0; return;
end
N = max([From; To; s; t]);
af = [From; To]; at = [To; From];
ac = [Cap; zeros(E,1)];
% Reduced costs are kept consistent for both directions at all times.
rc = Cost;
if any(Cost < 0)
    dd = inf(N,1); dd(s) = 0;
    for it = 1:N
        ch = false;
        for e = 1:E
            if ac(e) <= 0 || isinf(dd(af(e))), continue; end
            nd = dd(af(e)) + rc(e);
            if nd < dd(at(e)) - 1e-12
                dd(at(e)) = nd; ch = true;
            end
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
flow = zeros(E,1); fval = 0;
while fval < maxF
    dist = inf(N,1); dist(s) = 0;
    done = false(N,1); pv = zeros(N,1); pe = zeros(N,1);
    for it = 1:N
        d = dist; d(done) = inf;
        [md, u] = min(d);
        if isinf(md), break; end
        done(u) = true;
        for k = ptr(u)+1 : ptr(u)+deg(u)
            e = adj(k);
            if ac(e) <= 0, continue; end
            v = at(e);
            r = aw(e) + pot(u) - pot(v);
            if r < 0, r = 0; end
            if dist(v) > dist(u) + r
                dist(v) = dist(u) + r; pv(v) = u; pe(v) = e;
            end
        end
    end
    if isinf(dist(t)), break; end
    fin = isfinite(dist);
    pot(fin) = pot(fin) + dist(fin);
    b = maxF - fval; v = t;
    okpath = true;
    while v ~= s
        if pe(v) == 0, okpath = false; break; end
        b = min(b, ac(pe(v))); v = pv(v);
    end
    if ~okpath || b <= 0, break; end
    v = t;
    while v ~= s
        e = pe(v);
        if e <= E
            ac(e) = ac(e) - b; ac(e+E) = ac(e+E) + b;
        else
            ac(e) = ac(e) - b; ac(e-E) = ac(e-E) + b;
        end
        v = pv(v);
    end
    fval = fval + b;
end
for e = 1:E
    flow(e) = ac(e+E);
end
tcost = sum(flow .* Cost);
end
