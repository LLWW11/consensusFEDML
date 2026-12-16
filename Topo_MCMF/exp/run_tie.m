addpath('D:/1/1myworkcode/Topo_opt');
% Same network, same EdgeSet, only the ORDER of ClientSet / EdgeSet changes.
% If served changes, the reference result is decided by max-flow tie-breaking,
% not by the network alone.
for u = [0.60 0.70]
  c = make_case(struct('Util',u));
  [g0, cn0] = HFL_SnF_v5(c.B, c.ClientSet, c.EdgeSet, c.Cloud, c.n, c.L);
  fprintf('util=%.2f baseline served=%d cn=%s\n', u, sum(cn0), mat2str(cn0));
  seen = [];
  for t = 1:8
    rng(1000+t);
    cs = c.ClientSet(randperm(numel(c.ClientSet)));
    [g1, cn1] = HFL_SnF_v5(c.B, cs, c.EdgeSet, c.Cloud, c.n, c.L);
    es = c.EdgeSet(randperm(numel(c.EdgeSet)));
    [g2, cn2] = HFL_SnF_v5(c.B, c.ClientSet, es, c.Cloud, c.n, c.L);
    fprintf('  trial%d clientsPerm served=%d cn=%s | edgesPerm served=%d cn=%s\n', ...
        t, sum(cn1), mat2str(cn1), sum(cn2), mat2str(cn2));
    seen(end+1) = sum(cn1);
  end
  fprintf('  served values across client permutations: %s  (unique %s)\n', ...
      mat2str(seen), mat2str(unique(seen)));
end