function m = milp_simulation_times(s,m)
%MILP_SIMULATION_TIMES 在单轮求解计时结束后计算模拟传输、聚合与总时间。
m.Transport = s.base_round_time+s.transport_time_per_layer*m.Last;
m.Aggregation = (m.Largest+m.Groups)*s.agg_time_per_clients;
m.Total = m.Transport+m.Aggregation;
end
