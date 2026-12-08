function [dist, prev] = bf_shortest(From, To, Cap, Cost, s, N)
% Bellman-Ford shortest paths on the residual graph (costs may be negative
% because of the big-M uplink reward). Also reports whether the source can
% reach the sink at all.
E = numel(From);
NEG = -1e15;
dist = inf(N,1); dist(s) = 0;
prevNode = zeros(N,1); prevEdge = zeros(N,1);
for it = 1:N
    changed = false;
    for e = 1:E
        if Cap(e) <= 0, continue; end
        u = From(e); v = To(e);
        if isinf(dist(u)), continue; end
        nd = dist(u) + Cost(e);
        if nd < dist(v) - 1e-12
            dist(v) = nd; prevNode(v) = u; prevEdge(v) = e; changed = true;
        end
    end
    if ~changed, break; end
end
prev = struct('Node', prevNode, 'Edge', prevEdge, 'NegInf', NEG);
end
