function run_metro_mcmf()
% Metro | util = 0.6 | fixed EdgeSet: two-graph MCMF vs the old single IP.
rng(20261207);
num_of_nodes = 38; num_layers = 8; num_wave = 5; util = 0.6;
mean_time_interval = 100; duration = 200; Cloud = 18;
EdgeSet_fixed = [7 8 9 12 20 27];

[TSML_orig, adj_mat, num_of_nodes] = gen_random_tsmlg_v3( ...
    'Metro', num_of_nodes, num_layers, num_wave, 1 - util);
ClientSet = 1:num_of_nodes; ClientSet(ClientSet == Cloud) = [];
tv = gen_tsmlg_time_axis_v1(num_layers, mean_time_interval);
deadline = tv(end) - tv(1);
total = zeros(num_of_nodes, num_of_nodes, num_layers);
cur = TSML_orig; nloop = 0;
while ~all(cur(:) == 0) && nloop < 500
    nloop = nloop + 1;
    bin = double(cur >= 1);
    idle = UpdataIdleTime_v3(bin, tv, num_of_nodes, deadline, num_layers);
    total = total + double(idle >= duration);
    cur = cur - bin;
end

dij = digraph(adj_mat);
dc = distances(dij, Cloud); dc = dc(:);
cand = find(dc >= 1 & dc <= 4 & (1:num_of_nodes)' ~= Cloud);
cand = cand(:)';
opt = struct();
fprintf('=== Metro | L=%d | util=%.2f | Cloud=%d | clients=%d | candidates=%d ===\n', ...
    num_layers, util, Cloud, numel(ClientSet), numel(cand));
fprintf('  waves folded = %d, capacity sum = %d\n\n', nloop, sum(total(:)));

t0 = tic;
ev = solve_three_level(total, ClientSet, EdgeSet_fixed, Cloud, num_of_nodes, num_layers, opt);
tFix = toc(t0);
fprintf('[A. fixed EdgeSet %s]\n', mat2str(EdgeSet_fixed));
report(ev);
fprintf('  time = %.1f ms\n\n', tFix * 1000);

t0 = tic;
[bestEdges, bestEv, nEval] = search_mcmf(total, cand, Cloud, ClientSet, ...
    num_of_nodes, num_layers, opt);
tS = toc(t0);
fprintf('[B. Open/Swap/Close on the MCMF evaluator]\n');
fprintf('  best EdgeSet = %s  (%d evaluations, %.2f s, %.1f ms/eval)\n', ...
    mat2str(bestEdges), nEval, tS, tS / max(nEval, 1) * 1000);
report(bestEv);
fprintf('\n');

try
    t0 = tic;
    [g0, c0, l0, m0, d0] = HFL_SnF_v5(total, ClientSet, EdgeSet_fixed, Cloud, ...
        num_of_nodes, num_layers, struct('Method', 'constrained'));
    tO = toc(t0);
    fprintf('[C. intlinprog baseline, same fixed EdgeSet]\n');
    fprintf('  groups=%d  clients=%d  maxLayer=%d  valid=%d  cost=%.1f  time=%.1f ms\n', ...
        g0, sum(c0) + numel(d0.DirectClients), l0, d0.Valid, d0.TotalCost, tO * 1000);
catch ME
    fprintf('[C. intlinprog baseline unavailable: %s]\n', ME.message);
end

save('mcmf_metro_util06.mat', 'ev', 'bestEv', 'bestEdges', 'total', 'opt');
end

function report(ev)
fprintf('  served=%d  uplink=%d  maxLayer=%d  valid=%d  status=%s  cost=%.0f\n', ...
    ev.Served, ev.UplinkFlow, ev.MaxLayer, ev.Valid, ev.Status, ev.Cost);
s = '';
for k = 1:numel(ev.ActiveRelay)
    s = [s sprintf('n%d@L%d ', ev.ActiveRelay(k), ev.ActiveSlot(k))];
end
fprintf('  active relays: %s\n', s);
fprintf('  clients per relay: %s\n', mat2str(ev.Counts));
if isempty(ev.Direct)
    fprintf('  direct-to-cloud: none\n');
else
    fprintf('  direct-to-cloud: %d clients %s\n', numel(ev.Direct), mat2str(ev.Direct));
end
end

function [best, bestEv, nEval] = search_mcmf(B, cand, Cloud, clients, n, L, opt)
cand = cand(:)';
nEval = 0;
cur = [7 8 9 12 20 27];
cur = cur(ismember(cur, cand));
[served, bestEv] = score(cur);
best = cur;
improved = true;
while improved
    improved = false;
    for node = setdiff(cand, cur)
        [v, e2] = score([cur node]);
        if v > served
            cur = [cur node]; served = v; bestEv = e2; best = cur; improved = true;
        end
    end
    for node = setdiff(cand, cur)
        for k = 1:numel(cur)
            trial = cur; trial(k) = node;
            [v, e2] = score(trial);
            if v > served
                cur = trial; served = v; bestEv = e2; best = cur; improved = true; break;
            end
        end
    end
    for node = cur
        trial = cur(cur ~= node);
        if isempty(trial), continue; end
        [v, e2] = score(trial);
        if v >= served
            cur = trial; served = v; bestEv = e2; best = cur; improved = true;
        end
    end
end
    function [v, e2] = score(edges)
        nEval = nEval + 1;
        e2 = solve_three_level(B, clients, edges, Cloud, n, L, opt);
        v = e2.Served;
    end
end
