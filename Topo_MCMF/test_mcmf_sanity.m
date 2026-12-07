function test_mcmf_sanity()
% Small deterministic checks before touching Metro.
% 1. Two disjoint unit paths; the cheaper one must be taken first.
f = [1;1;2;3]; t = [2;3;5;5]; c = [1;1;1;1]; w = [5;2;1;1];
[fl, fv, tc] = mcmf_ssp(f, t, c, w, 1, 5);
assert(fv == 2, 'flow value wrong: %d', fv);
assert(tc == 9, 'cost wrong: %d', tc); % 1->2->5 = 6, 1->3->5 = 3
% 2. Big-M: maximise flow before minimising cost.
f2 = [1;1;2;3]; t2 = [2;3;4;4]; c2 = [1;1;1;1]; w2 = [-100;5;1;0];
[~, fv2, tc2] = mcmf_ssp(f2, t2, c2, w2, 1, 4);
assert(fv2 == 2, 'big-M should force max flow, got %d', fv2);
assert(tc2 == -94, 'big-M cost wrong: %d', tc2);
% 3. Bottleneck capacity is respected.
f3 = [1;2;3]; t3 = [2;3;4]; c3 = [5;1;5]; w3 = [1;1;1];
[~, fv3] = mcmf_ssp(f3, t3, c3, w3, 1, 4);
assert(fv3 == 1, 'bottleneck ignored: %d', fv3);
% 4. No uplink available: nothing may be delivered, however much arrives.
B = zeros(4,4,2); B(1,3,1) = 1; B(2,3,1) = 1; B(3,4,2) = 0;
ev = solve_three_level(B, [1 2], 3, 4, 4, 2);
assert(ev.Served == 0, 'delivery without uplink leaked: served=%d', ev.Served);
assert(strcmp(ev.Status, 'no_uplink'));
% 5. Two clients aggregating at a relay that can upload.
B(3,4,2) = 1;
ev = solve_three_level(B, [1 2], 3, 4, 4, 2);
assert(ev.Served == 2, 'aggregation failed: served=%d', ev.Served);
assert(isequal(ev.Counts, [2]), 'relay count wrong: %s', mat2str(ev.Counts));
assert(ev.UplinkFlow == 1, 'uplink flow wrong: %d', ev.UplinkFlow);
% 6. No relay set at all must not error.
ev = solve_three_level(B, [1 2], [], 4, 4, 2);
assert(ev.Served >= 0);
% 7. Empty client set.
ev = solve_three_level(B, [], 3, 4, 4, 2);
assert(ev.Served == 0);
disp('PASS mcmf sanity');
end
