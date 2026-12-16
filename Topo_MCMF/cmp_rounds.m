function out = cmp_rounds(opt)
if nargin < 1, opt = struct(); end
c = make_case(opt);
r = ref_two_phase(c);
fprintf('case: %s N=%d L=%d util=%.2f seed=%d waves=%d edgeset=%s\n', ...
    c.Topo, c.n, c.L, c.Util, c.Seed, c.Waves, mat2str(c.EdgeSet));
fprintf('REF  groups=%d served=%d maxLayer=%d clientNum=%s\n', ...
    r.GroupNum, r.Served, r.MaxLayer, mat2str(r.ClientNum));
fprintf('REF  relays=%s\n', mat2str(r.Relays));
out = struct('case', c, 'ref', r);
end
