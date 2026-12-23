function score = milp_reference(s)
%MILP_REFERENCE 只用于事后检查。动态两阶段超预算的轮次不能当成本预算的下界。
score=9*s.FixedOpt.Served-s.FixedOpt.Last;
for arm=["V2","DynamicTwo"]
    a=s.(arm);
    feasible=a.NewCount<=s.Budget;
    candidate=9*a.Served-a.Last;
    score(feasible)=max(score(feasible),candidate(feasible));
end
end
