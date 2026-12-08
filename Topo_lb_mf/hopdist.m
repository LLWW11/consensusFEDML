function d = hopdist(From, To, Cap, starts, N)
% Multi-source shortest hop count on the residual graph (Cap > 0 arcs only).
d = inf(N,1);
d(starts) = 0;
E = numel(From);
for it = 1:N
    changed = false;
    for e = 1:E
        if Cap(e) <= 0, continue; end
        u = From(e);
        if isinf(d(u)), continue; end
        v = To(e);
        if d(v) > d(u) + 1
            d(v) = d(u) + 1; changed = true;
        end
    end
    if ~changed, break; end
end
end
