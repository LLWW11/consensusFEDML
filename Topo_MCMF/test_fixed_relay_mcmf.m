function test_fixed_relay_mcmf()
%TEST_FIXED_RELAY_MCMF 验证同层收发、共享上云瓶颈及固定人数配额。

% 双客户端只能在最后一层收发。旧方法允许同层接入后上云。
B = zeros(4, 4, 2);
B(1, 3, 2) = 1; B(2, 3, 2) = 1; B(3, 4, 2) = 1;
ev = solve_fixed_relay_mcmf(B, [1 2], 3, 4);
assert(ev.MCMFCalls == 1 && ev.Served == 2 && ev.MaxLayer == 2);
assert(isequal(sort(ev.ClientMap{1}), [1 2]));
limited = solve_fixed_relay_mcmf(B, [1 2], 3, 4, 1);
assert(limited.Served == 1 && limited.GroupCount == 1);

% 接入可经过云节点转发，但到云的聚合结果在首次抵达时结束。
B = zeros(4, 4, 1);
B(1, 4, 1) = 1; B(4, 3, 1) = 1;
B(2, 3, 1) = 1; B(3, 4, 1) = 1;
ev = solve_fixed_relay_mcmf(B, [1 2], 3, 4);
assert(ev.Served == 2 && sum(ev.UplinkFlow) == 1);
plan = struct('Counts', 1, 'UplinkNodes', {{[3 4]}});
replay = replay_fixed_relay_maxflow(B, [1 2], 3, 4, plan);
assert(replay.Served == 1 && replay.ExactMatch && replay.MaxFlowCalls == 1);
B(4, 3, 1) = 0;
B(2, 3, 1) = 0;
replay = replay_fixed_relay_maxflow(B, [1 2], 3, 4, plan);
assert(replay.Served == 0 && ~replay.ExactMatch && replay.MaxFlowCalls == 1);

% 两组争用同一上云弧，只能有一组的代表流成功。
B = zeros(8, 8, 2);
B(1, 5, 1) = 1; B(2, 5, 1) = 1;
B(3, 6, 1) = 1; B(4, 6, 1) = 1;
B(5, 7, 2) = 1; B(6, 7, 2) = 1; B(7, 8, 2) = 1;
ev = solve_fixed_relay_mcmf(B, 1:4, [5 6], 8);
assert(ev.Served == 2 && ev.GroupCount == 1 && sum(ev.UplinkFlow) > 0);

% 云可达也不能弥补边缘代表流上云失败。空候选集允许返回零。
B(7, 8, 2) = 0;
B(1, 8, 1) = 1;
ev = solve_fixed_relay_mcmf(B, 1:4, [5 6], 8);
assert(ev.Served == 0 && ev.MCMFCalls == 1);
ev = solve_fixed_relay_mcmf(B, 1:4, [], 8);
assert(ev.Served == 0 && ev.MCMFCalls == 1);
disp('PASS fixed relay single MCMF');
end
