function [group_num_HFLSnF, client_num_HFLSnF, max_layer, actual_c2e_map, detail] = ...
    HFL_SnF_v5(TSML_BdwMat, ClientSet, EdgeSet, Cloud, num_of_nodes, num_layers, options)
% 一次统一求解：options.Method='constrained' (default) or 'maxflow'.
% Both modes use add_vnode_vedge_dissipation and the same capacity/cost graph.
% constrained: one intlinprog call, maximum valid coverage then minimum cost.
% maxflow: one MATLAB maxflow call, ignores costs; invalid flow is flagged
% in detail.Valid and is NOT counted as delivered clients. No retry occurs.
% Four legacy outputs retain EdgeSet alignment; direct cloud delivery is in
% detail.DirectClients. Use detail.MaxFlow for total coverage. With L=1 there
% are no cross-slot computation nodes. Resource defaults are simulation bounds.
if nargin < 7, options = struct(); end
n = num_of_nodes; L = num_layers;
validateattributes(n, {'numeric'}, {'scalar','integer','positive'});
validateattributes(L, {'numeric'}, {'scalar','integer','positive'});
assert(size(TSML_BdwMat,1)==n && size(TSML_BdwMat,2)==n && ...
    size(TSML_BdwMat,3)>=L, 'HFL:Shape', 'Invalid bandwidth tensor size.');
validateattributes(Cloud, {'numeric'}, {'scalar','integer','>=',1,'<=',n});
ClientSet = ClientSet(:)'; EdgeSet = EdgeSet(:)';
assert(all(ismember([ClientSet EdgeSet],1:n)), 'HFL:Nodes','Invalid physical node IDs.');
assert(numel(unique(ClientSet))==numel(ClientSet) && ...
    numel(unique(EdgeSet))==numel(EdgeSet), 'HFL:Duplicate','Node sets must be unique.');
assert(~ismember(Cloud,EdgeSet), 'HFL:Cloud','Cloud cannot be a relay.');
% Single-layer graphs have no cross-slot compute nodes (document S2).
actual_c2e_map=cell(1,numel(EdgeSet)); max_layer=0;
[net,comp,s,t,dis,o] = add_vnode_vedge_dissipation(TSML_BdwMat, ...
    ClientSet,EdgeSet,Cloud,n,L,options);
[flow,rawTotal,cost,valid] = solve_flow(net,comp,t,s,t,o.Method);
used = comp(flow(comp(:,5))>0,1)'; active=unique(used,'stable');
removed=setdiff(EdgeSet,active,'stable');
if ~valid
    % A pure maximum-flow solution may count absorbed data with no upload.
    % Report it for experiments, but NEVER publish it as successful coverage.
    net.Flow=flow;
    group_num_HFLSnF=0; client_num_HFLSnF=zeros(1,numel(EdgeSet));
    detail=struct('Edges',net,'Computations',comp,'Source',s,'Sink',t, ...
        'DissipationNode',dis,'Options',o,'Method',o.Method,'SolverCalls',1, ...
        'Valid',false,'Status','invalid_aggregation','RawMaxFlow',rawTotal, ...
        'MaxFlow',0,'CoverageScore',-inf,'TotalCost',cost, ...
        'DissipationCost',sum(flow(net.Kind==5).*net.Cost(net.Kind==5)), ...
        'DirectClients',[],'ServedClients',[],'ActiveEdgeSet',[], ...
        'RemovedEdgeSet',EdgeSet);
    return;
end
total=rawTotal;
% Follow each original source unit. Dissipated units inherit the representative
% aggregate's physical route to Cloud; dissipation alone is never delivery.
left=flow;
representative=flow>0 & net.Kind~=5 & net.Kind~=6;
routeGraph=digraph(net.From(representative),net.To(representative), ...
    ones(nnz(representative),1),t);
direct=[]; served=[];
for client=ClientSet
    se=find(net.From==s & net.To==client,1);
    if isempty(se) || left(se)==0, continue; end
    mask=left>0;
    g=digraph(net.From(mask),net.To(mask),ones(nnz(mask),1),t);
    path=shortestpath(g,client,t);
    assert(~isempty(path),'HFL:Decomposition','Source flow has no sink path.');
    for h=1:numel(path)-1
        e=find(net.From==path(h) & net.To==path(h+1),1);
        left(e)=left(e)-1;
    end
    left(se)=left(se)-1;
    if any(path==dis)
        computation=path(find(path==dis,1)-1);
        suffix=shortestpath(routeGraph,computation,t);
        assert(~isempty(suffix),'HFL:Delivery','Dissipated data has no cloud representative.');
        path=[path(1:find(path==computation,1)-1),suffix];
    end
    physical=path(path<=n*L);
    max_layer=max(max_layer,max(ceil(physical/n)));
    served(end+1)=client; %#ok<AGROW>
    % Assign once to the first relay, retaining legacy disjoint client groups.
    pos=find(ismember(path,comp(:,3)),1);
    if isempty(pos)
        direct(end+1)=client; %#ok<AGROW>
    else
        row=find(comp(:,3)==path(pos),1);
        k=find(EdgeSet==comp(row,1),1);
        actual_c2e_map{k}(end+1)=client;
    end
end
client_num_HFLSnF=cellfun(@numel,actual_c2e_map);
group_num_HFLSnF=nnz(client_num_HFLSnF);
net.Flow=flow;
detail=struct('Edges',net,'Source',s,'Sink',t,'DissipationNode',dis, ...
    'Computations',comp,'ActiveEdgeSet',active,'RemovedEdgeSet',removed, ...
    'MaxFlow',total,'TotalCost',cost,'DissipationCost',sum(flow(net.Kind==5).*net.Cost(net.Kind==5)), ...
    'DirectClients',direct,'ServedClients',served,'Options',o, ...
    'Method',o.Method,'SolverCalls',1,'Valid',true,'Status','optimal', ...
    'RawMaxFlow',total,'CoverageScore',total);
% Computations columns: physical node, input layer, virtual node,
% input edge index, output edge index, dissipation edge index.
% Edge kinds: 1 communication, 2 storage, 3 compute input, 4 compute output,
% 5 dissipation, 6 dissipation trunk, 7 source, 8 cloud sink.
end

function [flow,value,cost,valid]=solve_flow(net,comp,N,s,t,method)
E=height(net); idx=(1:E)';
A=sparse([net.From;net.To],[idx;idx],[ones(E,1);-ones(E,1)],N,E);
internal=setdiff(1:N,[s t]); Aeq=A(internal,:); beq=zeros(numel(internal),1);
source=full(A(s,:));
if strcmp(method,'maxflow')
    graph=digraph(net.From,net.To,net.Capacity,N);
    [value,fg]=maxflow(graph,s,t); % Exactly ONE maxflow call, no retry.
    flow=zeros(E,1);
    for k=1:numedges(fg)
        pair=fg.Edges.EndNodes(k,:);
        e=find(net.From==pair(1) & net.To==pair(2),1);
        flow(e)=fg.Edges.Weight(k);
    end
else
    % Integer output flow is 0/1. Enforce 2*out <= input <= capacity*out.
    % Together with conservation this forces dissipation=input-1 when active,
    % and all three flows to zero when inactive. No rebuild/re-solve is needed.
    q=size(comp,1); C=sparse(2*q,E);
    for j=1:q
        in=comp(j,4); out=comp(j,5);
        C(2*j-1,in)=-1; C(2*j-1,out)=2;
        C(2*j,in)=1; C(2*j,out)=-net.Capacity(in);
    end
    bound=net.Cost'*net.Capacity;
    assert(isfinite(bound) && bound<1e12,'HFL:Scale','Cost bound too large; rescale costs.');
    % One lost integer source unit outweighs every feasible cost difference.
    objective=net.Cost-(bound+1)*source';
    opt=optimoptions('intlinprog','Display','off', ...
        'RelativeGapTolerance',0,'AbsoluteGapTolerance',0);
    [x,~,flag]=intlinprog(objective,1:E,C,zeros(2*q,1),Aeq,beq, ...
        zeros(E,1),net.Capacity,opt); % Exactly ONE constrained solve.
    assert(flag==1,'HFL:Solver','Constrained optimum was not proven.');
    flow=round(x);
    assert(all(abs(flow-x)<1e-5),'HFL:Integral','Nonintegral solution.');
    value=source*flow;
end
assert(all(flow>=0 & flow<=net.Capacity) && all(Aeq*flow==0) && ...
    source*flow==value,'HFL:Flow','Capacity/conservation violation.');
cost=net.Cost'*flow; valid=true;
for j=1:size(comp,1)
    f=flow(comp(j,4:6));
    if any(f>0) && ~(f(1)>=2 && f(2)==1 && f(3)==f(1)-1)
        valid=false;
    end
end
if strcmp(method,'constrained')
    assert(valid,'HFL:Aggregation','Constrained aggregation check failed.');
end
end
