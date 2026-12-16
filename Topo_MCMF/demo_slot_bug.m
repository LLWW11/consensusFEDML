function demo_slot_bug()
% A relay may only upload after it has gathered. Client 1 arrives at L1,
% clients 2 and 3 only at L2. Committing to L1 gathers one unit; waiting for
% L2 gathers three. The count must come from the assignment, not be reserved.
n = 5; L = 2; Cloud = 5; relay = 4; clients = [1 2 3];
B = zeros(n, n, L);
B(1, relay, 1) = 1;
B(2, relay, 2) = 1;
B(3, relay, 2) = 1;
B(relay, Cloud, 1) = 1;
B(relay, Cloud, 2) = 1;
ev = solve_three_level(B, clients, relay, Cloud, n, L, struct());
fprintf('served=%d  uplink=%d  slot=%d  counts=%s  direct=%d\n', ...
    ev.Served, ev.UplinkFlow, ev.ActiveSlot(1), mat2str(ev.Counts), numel(ev.Direct));
assert(ev.Served == 3, 'gathering window lost: served=%d', ev.Served);
assert(ev.ActiveSlot(1) == 2, 'should wait for L2, got L%d', ev.ActiveSlot(1));
disp('PASS gathering-window demo');
end
