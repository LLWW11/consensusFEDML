function verified = verify_dynamic_milp(folder)
%VERIFY_DYNAMIC_MILP 用完整动态模型回放已接受的稀疏整数解，返回通过数和待复核数。
a=load(fullfile(folder,'snapshots.mat'));
[s,cap]=milp_inputs(a.settings.TopoOption);
assert(isequaln(s,a.settings) && a.config.schema==5 && a.config.budget==s.Budget);
assert(strcmp(a.timing_scope,'solver_call_wall_seconds'));
score=milp_reference(s);
verified=[0 0];
for u=1:8
    for i=1:a.config.epochs
        row=a.rows{i,u};
        if ~row.ok
            assert(isnan(a.solver_seconds_dynamic(i,u)));
            verified(2)=verified(2)+1;
            continue
        end
        assert(row.exitflag==1 && row.rawGap>=0 && row.rawGap<=1e-6 && abs(row.objval+row.rawGap-row.objbound)<1e-8);
        [model,k]=milp_model(s,cap(:,:,i,u));
        r=row;
        r.x=zeros(size(model.obj));
        assert(numel(unique(row.indices))==numel(row.indices) && all(row.values>0));
        r.x(row.indices)=double(row.values);
        m=milp_simulation_times(s,milp_verify(s,model,k,r));
        upper=milp_bounds(s,k);
        assert(isequal(row.upper,upper) && isequaln(m,row.metrics) && m.Objective>=score(i,u));
        assert(row.atBound==(m.Served==upper(end) && (m.Served==0 || m.Last==find(upper==upper(end),1))));
        assert(row.seconds==a.solver_seconds_dynamic(i,u) && row.seconds>=row.runtime+row.verifySeconds);
        verified=verified+[1 ~row.atBound];
    end
end
fprintf('%s replayed %d, needs independent audit %d\n',s.TopoOption,verified);
end
