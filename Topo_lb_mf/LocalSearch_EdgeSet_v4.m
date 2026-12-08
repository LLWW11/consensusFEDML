function [OptimEdgeSet,optim_client_num,detail] = LocalSearch_EdgeSet_v4(B,adj,Cloud,clients,n,L,MinHop,MaxHop,TargetHop,options,phaseOrder)
% Original Open/Swap/Close policy. Each candidate uses ONE unified solve.
% Coverage includes direct cloud clients. Never prune a relay from client-map
% emptiness: a higher-level relay can carry aggregates from another relay.
if nargin<10, options=struct(); end
if nargin<11, phaseOrder={'open','swap','close'}; end
distance=distances(digraph(adj),Cloud);
candidates=find(distance>=MinHop & distance<=MaxHop & (1:n)~=Cloud);
current=candidates(distance(candidates)==TargetHop);
[score,detail]=evaluate(current);
changed=true;
while changed
    changed=false;
    for phase=phaseOrder
    switch phase{1}
    case 'open'
    for node=setdiff(candidates,current,'stable')
        trial=[current node]; [value,result]=evaluate(trial);
        if value>score
            current=trial; score=value; detail=result; changed=true;
        end
    end
    case 'swap'
    for node=setdiff(candidates,current,'stable')
        for k=1:numel(current)
            trial=current; trial(k)=node; [value,result]=evaluate(trial);
            if value>score
                current=trial; score=value; detail=result; changed=true; break;
            end
        end
    end
    case 'close'
    for node=current
        trial=current(current~=node); [value,result]=evaluate(trial);
        if result.Valid && value>=score
            current=trial; score=value; detail=result; changed=true;
        end
    end
    end
    end
end
OptimEdgeSet=sort(current); optim_client_num=detail.MaxFlow;
% Return metadata in final deployment order, without evaluating again.
% detail.Edges and computation IDs are independent of the sorted order.
    function [value,result]=evaluate(edges)
        [~,~,~,~,result]=HFL_SnF_v5(B,clients,edges,Cloud,n,L,options);
        value=result.CoverageScore;
    end
end
