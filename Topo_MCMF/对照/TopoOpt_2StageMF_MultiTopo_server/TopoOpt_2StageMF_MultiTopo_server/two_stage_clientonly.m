function r = two_stage_clientonly(B,adj,fixed,cloud)
%TWO_STAGE_CLIENTONLY 从预设边缘出发，按 Topo_opt/LocalSearch_EdgeSet_v6 顺序严格增员。
% 动态计时含初始固定求流和排序后的实际重算，不含重建容量和事后校验。
n=size(B,1);
clients=setdiff(1:n,cloud);
limit=numel(clients);
timer=tic;
hops=distances(digraph(double(adj>0)),cloud);
pool=reshape(union(fixed,find(hops>=1 & hops<=4)),1,[]);
clock0=tic;
base=evaluate(B,clients,fixed,cloud);
base.Seconds=toc(clock0);
best=base.Served;
edges=fixed(base.Counts>0);
attempts=zeros(1,3);
accepted=zeros(1,3);
rounds=0;
% clientonly 已全员时任何动作都不可能严格增员。保留原算法最终排序重算。
while best<limit
    before=best;
    rounds=rounds+1;
    % Open 每阶段开始时固定待试列表，接受后立即更新当前集合。
    for node=setdiff(pool,edges)
        if best==limit, break; end
        [edges,best,ok]=try_move(B,clients,cloud,edges,best,[edges node]);
        attempts(1)=attempts(1)+1;
        accepted(1)=accepted(1)+ok;
    end
    % Swap 每个候选仅接受第一个增员的替换位置。
    for node=setdiff(pool,edges)
        if best==limit, break; end
        for i=1:numel(edges)
            trial=edges;
            trial(i)=node;
            [edges,best,ok]=try_move(B,clients,cloud,edges,best,trial);
            attempts(2)=attempts(2)+1;
            if ok
                accepted(2)=accepted(2)+1;
                break;
            end
        end
    end
    % Close 跳过已被空组清理移除的节点。空集合不可能增员。
    waiting=edges;
    for node=waiting
        if best==limit, break; end
        if ~ismember(node,edges) || numel(edges)==1, continue; end
        [edges,best,ok]=try_move(B,clients,cloud,edges,best,edges(edges~=node));
        attempts(3)=attempts(3)+1;
        accepted(3)=accepted(3)+ok;
    end
    if before==best, break; end
end
% 去空组或排序可能影响重新分配，分别保留搜索分数和最终真实交付。
final=evaluate(B,clients,sort(edges),cloud);
final.Seconds=toc(timer);
r=struct('Fixed',base,'Dynamic',final,'SearchServed',best,'Rounds',rounds,...
    'Attempts',attempts,'Accepted',accepted,'Candidates',pool);
for a={base,final}
    v=a{1};
    validate_client_mapping(v.Map,v.Served,clients,'动态两阶段');
    assert(isequal(cellfun(@numel,v.Map),v.Counts) && v.Groups==nnz(v.Counts));
    assert((v.MaxLayer==0)==(v.Served==0) && v.MaxLayer<=size(B,3));
end
end

function [edges,best,ok]=try_move(B,clients,cloud,edges,best,trial)
%TRY_MOVE 只看实际到云人数，成功时删除未交付任何客户端的空组。
[~,counts]=HFL_SnF_v5(B,clients,trial,cloud,size(B,1),size(B,3));
score=sum(counts);
ok=score>best;
if ok
    edges=trial(counts>0);
    best=score;
end
end

function a=evaluate(B,clients,edges,cloud)
%EVALUATE 调用同一个两阶段求解器，显式处理无有效边缘的结果。
if isempty(edges)
    groups=0; counts=zeros(1,0); last=0; map=cell(1,0);
else
    [groups,counts,last,map]=HFL_SnF_v5(B,clients,edges,cloud,size(B,1),size(B,3));
end
a.Relays=edges;
a.Map=map;
a.Counts=counts;
a.Served=sum(counts);
a.Groups=groups;
a.MaxLayer=last;
a.TransportTime=100+16*last;
a.AggregationTime=2*(max([0 counts])+groups);
a.TotalTime=a.TransportTime+a.AggregationTime;
end
