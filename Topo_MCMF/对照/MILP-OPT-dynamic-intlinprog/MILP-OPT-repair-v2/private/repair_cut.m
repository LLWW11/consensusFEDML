function [work,live]=repair_cut(s,model,k,p,d)
%REPAIR_CUT 预处理可交付时间图，按单位容量必经弧强化给定人数的判定。
N=s.num_of_nodes*8;
work=model;
% 反向可达性。等待弧允许早到，晚于截止时间的弧和不能交付的环流均可删除。
adj=sparse(k.from,k.to,1,N,N);
live=reverse_reach(adj,k.cloud(d));
dead=~live(k.to);
ports=~live(k.ready);
work.ub([k.x(~live(k.clients));k.g(dead);k.f(dead);k.z(ports);k.b(ports);k.h(d+1:end);k.y(d+1:end)])=0;
work.lb(k.y(1:d))=1;
work.A(end+1,k.x)=-1;work.rhs(end+1)=-p;work.sense(end+1)='<';
available=nnz(live(k.clients));
if p==available, work.lb(k.x(live(k.clients)))=1; end
% 只检查一棵反向可达树中的容量一弧。不在树上的弧删除后不可能破坏可达性。
arcs=bfsearch(digraph(adj'),k.cloud(d),'edgetonew');
map=sparse(k.from,k.to,1:numel(k.from),N,N);
tree=full(map(sub2ind([N N],arcs(:,2),arcs(:,1))));
tree=tree(k.cap(tree)==1);
for edge=reshape(tree,1,[])
    i=k.from(edge);j=k.to(edge);
    without=adj;without(i,j)=0;
    side=live & ~reverse_reach(without,k.cloud(d));
    ids=k.x(side(k.clients));ns=numel(ids);
    if ns<=1,continue;end
    % 从该区域到云只能通过这条弧。区域内若交付多人，必须先合成唯一一组。
    inside=side(k.from)&side(k.to);
    sources=k.clients(side(k.clients));
    G=digraph([k.from(inside);repmat(N+1,ns,1)],[k.to(inside);sources],...
        [k.cap(inside);ones(ns,1)],N+1);
    slots=find(side(k.ready));
    bound=zeros(numel(slots),1);
    for q=1:numel(slots)
        bound(q)=maxflow(G,N+1,k.ready(slots(q)));
    end
    % 接入最大流放松了回云占用，至多交付一个未聚合客户或一组。
    work.A(end+1,ids)=1;work.rhs(end+1)=max([1;bound]);work.sense(end+1)='<';
    required=p-(available-ns);
    if required>=2
        work.lb(k.g(edge))=1;work.ub(k.f(edge))=0;
        valid=k.z(slots(bound>=required));
        if isempty(valid)
            % 让两套模型都看到矛盾的行，不能把空索引误当成已满足。
            work.A(end+1,1)=0;
        else
            work.A(end+1,valid)=-1;
        end
        work.rhs(end+1)=-1;work.sense(end+1)='<';
    end
end
end

function yes=reverse_reach(adj,sink)
%REVERSE_REACH 从最后允许的云时间片反向传播，同片允许多跳。
yes=false(size(adj,1),1);yes(sink)=true;
while true
    next=yes | adj*double(yes)>0;
    if isequal(next,yes),return;end
    yes=next;
end
end
