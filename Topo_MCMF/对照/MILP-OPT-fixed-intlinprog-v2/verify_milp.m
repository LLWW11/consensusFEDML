function verified = verify_milp(folder)
%VERIFY_MILP 重建已保存的每轮模型，逐项校验稀疏整数解和记录的界，无需求解器。
a = load(fullfile(folder,'snapshots.mat'));
assert(ismember(a.config.schema,[3 4]) && strcmp(a.timing_scope,'solver_call_wall_seconds'),'需要整档计时版归档。');
[s,cap] = milp_inputs(a.settings.TopoOption);
assert(isequaln(a.settings,s) && isequal(size(a.rows),[a.config.epochs 8]),'归档与输入不匹配。');
verified = 0;
for u=1:8
    for i=1:a.config.epochs
        row = a.rows{i,u};
        assert(row.ok && row.exitflag==1 && row.rawGap>=0 && row.rawGap<=1e-6 && ...
            abs(row.objval+row.rawGap-row.objbound)<1e-8,'未认证 %s %d %d',s.TopoOption,u,i);
        [model,k] = milp_model(s,cap(:,:,i,u));
        r = struct('status',row.status,'runtime',row.runtime,'objval',row.objval,...
            'objbound',row.objbound,'mipgap',row.mipgap,'x',zeros(size(model.obj)));
        assert(numel(unique(row.indices))==numel(row.indices) && all(row.values>0));
        r.x(row.indices) = double(row.values);
        m = milp_simulation_times(s,milp_verify(s,model,k,r));
        if a.config.schema>=4
            upper = milp_bounds(s,k);
            assert(isequal(row.upper,upper),'放宽人数上界与归档不一致。');
            if row.atBound
                assert(m.Served==upper(end) && m.Last==find(upper==upper(end),1),...
                    '达界试算不能证明两级目标最优。');
            end
        end
        assert(row.seconds==a.solver_seconds_HFLSnF_fix(i,u) && isfinite(row.seconds) && ...
            row.seconds>=row.runtime+row.verifySeconds,'单轮求解计时不一致。');
        assert(m.Objective>=max(9*s.TwoStage.Served(i,u)-s.TwoStage.Last(i,u),...
            9*s.A5.Served(i,u)-s.A5.Last(i,u)),'复核发现基线比当前解更优。');
        assert(isequaln(m,row.metrics),'复核指标与归档不一致。');
        verified = verified+1;
    end
end
% 只比较主目标和次目标。同分时组数和路径不必相同。
for p=1:size(s.Pilot,1)
    j = s.Pilot(p,2);
    if j<=a.config.epochs
        u = round(10*s.Pilot(p,1));
        m = a.rows{j,u}.metrics;
        assert(isequal([s.topology_seed_matrix(j,u),m.Served,m.Last],s.Pilot(p,3:5)),...
            '与 Metro 试算不符，请复查 U=%.1f 轮次 %d。',s.total_util(u),j);
    end
end
fprintf('%s  %d verified\n',s.TopoOption,verified);
end
