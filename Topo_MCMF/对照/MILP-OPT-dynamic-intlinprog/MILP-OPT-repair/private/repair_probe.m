function [v,m,flags,seconds] = repair_probe(s,model,k,p,d,legacy)
%REPAIR_PROBE 判定截止 d 前能否交付至少 p 人。只有两种等价式均明确返回不可行才收紧上界。
assert(p>=1 && p<=numel(k.x) && d>=1 && d<=8);
v=[];m=[];flags=[NaN NaN];seconds=0;
work=model;
% 固定允许的最晚时间片，真实完成片由返回流重新解码。删去无法按时到云的无用环流。
live=false(s.num_of_nodes*8,1);
live(k.cloud(1:d))=true;
adj=sparse(k.from,k.to,1,numel(live),numel(live));
while true
    next=live | (adj*double(live)>0);
    if isequal(live,next), break; end
    live=next;
end
dead=~live(k.to);
ports=~live(k.ready);
work.ub([k.g(dead);k.f(dead);k.z(ports);k.b(ports);k.h(d+1:end);k.y(d+1:end)])=0;
work.lb(k.y(1:d))=1;
% 每个聚合点最多吸收自身一人和此前所有物理入弧的容量，等待弧不引入新客户端。
physical=floor((k.to-1)/s.num_of_nodes)==floor((k.from-1)/s.num_of_nodes);
incoming=accumarray(k.to(physical),k.cap(physical),[numel(live),1]);
incoming=cumsum(reshape(incoming,s.num_of_nodes,[]),2);
bound=min(numel(k.x),1+incoming(k.ready));
rr=(1:numel(k.z))';
cut=sparse([rr;rr],[k.b;k.z],[ones(size(rr));-bound(:)],numel(rr),numel(work.obj));
work.A(end+1,k.x)=-1; work.rhs(end+1)=-p; work.sense(end+1)='<';
if p==numel(k.x), work.lb(k.x)=1; end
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
        'AbsoluteGapTolerance',0,'MaxTime',Inf,'MaxNodes',Inf);
    % R2023b 无 Algorithm 选项。交叉检验改列序、流变量，并关闭旧版自动割。
    if legacy && isprop(opts,'Algorithm'), opts.Algorithm='legacy'; end
    if mode==2 && isprop(opts,'CutGeneration') && ...
            (~isprop(opts,'Algorithm') || strcmpi(opts.Algorithm,'legacy'))
        opts.CutGeneration='none';
    end
    timer=tic;
    [x,~,flag,info]=intlinprog(zeros(numel(order),1),1:numel(order),...
        a.A(~eq,order),a.rhs(~eq),a.A(eq,order),a.rhs(eq),a.lb(order),a.ub(order),opts);
    seconds=seconds+toc(timer);
    flags(mode)=flag;
    if flag==-2 && isempty(x), continue; end
    if ~ismember(flag,[1,2]) || isempty(x)
        error('Repair:Solver','模型 %d 返回 %d，不能判断可行性。%s',mode,flag,info.message);
    end
    % 可行见证足以提高下界。零目标的退出标志本身不证明原调度最优。
    assert(max(abs(x-round(x)))<=1e-5,'整数误差超过容差。');
    v=zeros(size(model.obj));
    v(order)=round(x);
    if mode==2, v(k.f)=v(k.f)-v(k.g); end
    last=max([0;find(v(k.h))]);
    v(k.y)=double((1:8)'<=last);
    m=milp_verify(s,model,k,v);
    assert(m.Served>=p && m.Last<=d,'见证未满足目标人数与截止片。');
    return
end
assert(all(flags==-2));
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
a.rhs=[a.rhs;work.ub(k.f);zeros(E,1)];
a.sense=[a.sense;repmat('<',2*E,1)];
a.ub(k.f)=min(k.cap,work.ub(k.f)+work.ub(k.g));
order=fliplr(order);
end
