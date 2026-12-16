addpath('D:/1/1myworkcode/Topo_opt');
c = make_case(struct('Util',0.6));
[g, cn, ml, map] = ref_copy(c.B, c.ClientSet, c.EdgeSet, c.Cloud, c.n, c.L);
fprintf('COPY clientNum=%s group=%d served=%d maxLayer=%d\n', mat2str(cn), g, sum(cn), ml);
[g2, cn2, ml2, ~] = HFL_SnF_v5(c.B, c.ClientSet, c.EdgeSet, c.Cloud, c.n, c.L);
fprintf('REAL clientNum=%s group=%d served=%d maxLayer=%d\n', mat2str(cn2), g2, sum(cn2), ml2);
