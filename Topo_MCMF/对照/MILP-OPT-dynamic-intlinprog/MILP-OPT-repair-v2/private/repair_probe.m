function [v,m,flags,seconds,split]=repair_probe(s,model,k,p,d,legacy,node,limits)
%REPAIR_PROBE 限制单次搜索树的规模。不可行须经两种等价式确认，资源耗尽时返回可穷尽的二分分支。
v=[];m=[];flags=[NaN NaN];seconds=0;split=[];
[work,live]=repair_cut(s,model,k,p,d);
ports=~live(k.ready);
adj=sparse(k.from,k.to,1,numel(live),numel(live));
% 分支只对当前人数和截止片生效，同一判定的子域互斥且覆盖父域。
for r=1:size(node,1)
    idx=node(r,1);
    work.lb(idx)=max(work.lb(idx),node(r,2));
    work.ub(idx)=min(work.ub(idx),node(r,3));
end
assert(all(work.lb<=work.ub));
% 每个聚合点最多吸收自身一人和此前所有物理入弧的容量，等待弧不引入新客户端。
physical=floor((k.to-1)/s.num_of_nodes)==floor((k.from-1)/s.num_of_nodes);
incoming=accumarray(k.to(physical),k.cap(physical),[numel(live),1]);
incoming=cumsum(reshape(incoming,s.num_of_nodes,[]),2);
bound=min(numel(k.x),1+incoming(k.ready));
rr=(1:numel(k.z))';
cut=sparse([rr;rr],[k.b;k.z],[ones(size(rr));-bound(:)],numel(rr),numel(work.obj));
for mode=1:2
    [a,order]=formulation(work,k,mode);
    if mode==2
        % 仅复查时收紧大常数，首次判定保留较小的原始模型以便快速找到可行解。
        a.A=[a.A;cut];a.rhs=[a.rhs;zeros(size(rr))];
        a.sense=[a.sense;repmat('<',numel(rr),1)];
        % 第二个模型同时加入客户可达性约束。任一已交付客户端必能到达一个已启用端口。
        reachable=sparse(k.ready,rr,double(~ports),numel(live),numel(k.ready));
        while true
            next=spones(reachable+adj*reachable);
            if isequal(next,reachable), break; end
            reachable=next;
        end
        coverage=sparse(numel(k.x),numel(a.obj));
        coverage(:,k.x)=speye(numel(k.x));
        coverage(:,k.z)=-reachable(k.clients,:);
        a.A=[a.A;coverage];a.rhs=[a.rhs;zeros(size(k.x))];
        a.sense=[a.sense;repmat('<',numel(k.x),1)];
    end
    eq=a.sense=='=';
    opts=optimoptions('intlinprog','Display','off','RelativeGapTolerance',0,...
        'AbsoluteGapTolerance',0,'MaxTime',limits(1),'MaxNodes',limits(2));
    % R2023b 无 Algorithm 选项。交叉检验改列序、流变量，并关闭旧版自动割。
    if legacy && isprop(opts,'Algorithm'), opts.Algorithm='legacy'; end
    if mode==2 && isprop(opts,'CutGeneration') && ...
            (~isprop(opts,'Algorithm') || strcmpi(opts.Algorithm,'legacy'))
        opts.CutGeneration='none';
    end
    % 固定代表流和启用变量后，接入部分是整数容量的单商品流。
    % 先松弛接入变量。只接受能回放的全整数向量；分数见证回退到全整数式。
    cost=zeros(size(a.obj));cost(k.z)=1;
    if isprop(opts,'MaxFeasiblePoints') && (~isprop(opts,'Algorithm') || strcmpi(opts.Algorithm,'legacy'))
        opts.MaxFeasiblePoints=1;
    end
    for pass=1:2
        if pass==1
            intcon=find(ismember(order,[k.z;k.g]));
        else
            intcon=1:numel(order);
        end
        timer=tic;
        [x,~,flag,info]=intlinprog(cost(order),intcon,a.A(~eq,order),a.rhs(~eq),...
            a.A(eq,order),a.rhs(eq),a.lb(order),a.ub(order),opts);
        seconds=seconds+toc(timer);
        flags(mode)=flag;
        if flag==-2 && isempty(x),break;end
        if flag==0 || (flag==2 && isempty(x))
            % 上限只是交还进程的信号，绝不能据此修改人数、截止片的上下界。
            split=choose_split(work,k);
            return
        end
        if ~ismember(flag,[1,2]) || isempty(x)
            error('Repair:Solver','模型 %d 返回 %d，不能判断可行性。%s',mode,flag,info.message);
        end
        if max(abs(x-round(x)))>1e-5
            if pass==1,continue;end
            error('Repair:Integer','整数误差超过容差。');
        end
        v=zeros(size(model.obj));v(order)=round(x);
        if mode==2,v(k.f)=v(k.f)-v(k.g);end
        last=max([0;find(v(k.h))]);
        v(k.y)=double((1:8)'<=last);
        m=milp_verify(s,model,k,v);
        assert(m.Served>=p && m.Last<=d,'见证未满足目标人数与截止片。');
        return
    end
end
assert(all(flags==-2));
end

function split=choose_split(work,k)
%CHOOSE_SPLIT 优先切分聚合开关及代表流。穷尽两个子域后方能排除父域。
order=[flipud(k.z);k.g;k.x;k.b;k.f;k.h];
ids=order(work.lb(order)<work.ub(order));
if isempty(ids),error('Repair:Leaf','全变量固定仍未正常求解，保留该分支。');end
j=ids(1);
split=[j,work.lb(j),work.ub(j)];
end

function [a,order]=formulation(work,k,mode)
%FORMULATION 第二式把接入流 f 换为总流 r=f+g，并显式加上 g<=r 和原接入流上界。
a=work;
order=1:numel(a.obj);
if mode==1, return; end
% 原 A_f*f + A_g*g 等价为 A_f*r + (A_g-A_f)*g。流守恒、容量和预算均不变。
a.A(:,k.g)=work.A(:,k.g)-work.A(:,k.f);
E=numel(k.f); idx=(1:E)';
D=sparse([idx;idx],[k.f;k.g],[ones(E,1);-ones(E,1)],E,numel(order));
a.A=[a.A;D;-D];
a.rhs=[a.rhs;work.ub(k.f);-work.lb(k.f)];
a.sense=[a.sense;repmat('<',2*E,1)];
a.ub(k.f)=min(k.cap,work.ub(k.f)+work.ub(k.g));
order=fliplr(order);
end
