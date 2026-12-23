function check_fixed_witness()
%CHECK_FIXED_WITNESS 仅在原仓库运行，将固定版 71 个例外解嵌入动态零预算模型回放。
root=fileparts(mfilename('fullpath'));cwd=pwd;
cleanup=onCleanup(@() cd(cwd));
cd(fullfile(root,'OPT-2'));
a=load(fullfile(fileparts(root),'MILP-OPT-fixed-intlinprog-v2','分析_固定边缘最优对照','witness.mat'));
for name=unique(string(a.top))
    [s,cap]=milp_inputs(name);
    s.Budget=0;
    fixed=s;fixed.EdgeSet=s.FixedSet;
    for j=find(string(a.top)==name)
        i=a.r(j);u=a.u(j);
        [~,old]=milp_model(fixed,cap(:,:,i,u));
        [model,k]=milp_model(s,cap(:,:,i,u));
        x=zeros(size(model.obj));v=double(a.v{j});
        for field=["x","f","g","h","y"]
            x(k.(field))=v(old.(field));
        end
        [ok,map]=ismember(old.ready,k.ready);assert(all(ok));
        x(k.z(map))=v(old.z);x(k.b(map))=v(old.b);
        r=struct('x',x,'status','OPTIMAL','objval',a.score(j),'objbound',a.score(j),'runtime',0,'mipgap',0);
        m=milp_verify(s,model,k,r);
        assert(m.NewCount==0 && m.Served==s.FixedOpt.Served(i,u) && m.Last==s.FixedOpt.Last(i,u));
    end
end
fprintf('Verified %d fixed-exception witnesses in dynamic model, K=0.\n',numel(a.r));
end
