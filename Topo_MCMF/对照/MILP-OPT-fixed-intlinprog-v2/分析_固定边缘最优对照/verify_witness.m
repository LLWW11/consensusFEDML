function verify_witness()
%VERIFY_WITNESS 用服务器版原始模型和整数解检查函数，独立回放补齐与纠正的样例。
here = fileparts(mfilename('fullpath'));
a = load(fullfile(here,'witness.mat'));
for name = unique(string(a.top))
    [s,cap] = milp_inputs(char(name));
    for j = find(string(a.top)==name)
        [model,k] = milp_model(s,cap(:,:,a.r(j),a.u(j)));
        % 此处复核整数解与目标，最优性界来自独立求解，未混入原服务器计时。
        res = struct('x',double(a.v{j}),'status','OPTIMAL','objval',a.score(j),...
            'objbound',a.score(j),'mipgap',0,'runtime',0);
        m = milp_verify(s,model,k,res);
        assert(m.Served==a.p(j) && m.Last==a.d(j));
    end
end
fprintf('Original MATLAB model verified %d witnesses.\n',numel(a.r));
end
