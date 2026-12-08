function [group_num_HFLSnF, client_num_HFLSnF, max_layer, actual_c2e_map, detail] = ...
    HFL_SnF_v5(TSML_BdwMat, ClientSet, EdgeSet, Cloud, num_of_nodes, num_layers, options)
% Unified time-expanded computation/dissipation graph (document S2).
% 时空展开、添加源汇、计算节点及全局唯一耗散节点，集中于本文件。
% 注意：外层 LocalSearch 仍使用旧覆盖数目标，未实现文档全部 S1/S3。
% 多级聚合时四个旧输出按首个聚合节点归属；全部计算节点见 detail。
% Original six inputs and four outputs remain supported. Counts/map retain
% EdgeSet order; directly delivered clients are reported separately in detail.
% Optional options fields (capacities are integral model/gradient units):
% ComputeCapacity, StorageCapacity: scalar or num_nodes-by-(num_layers-1).
% CommunicationCost=1, StorageCost=1, ComputeCost=0.5, OutputCost=0,
% DissipationCost=10. Costs are per unit, NOT capacities.
% Default capacity is numel(ClientSet), a simulation bound, not measured hardware.
% Requires Optimization Toolbox (linprog). Outer local search is unchanged.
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
M = numel(ClientSet);
o = defaults(options,n,L,M);
B = TSML_BdwMat(:,:,1:L);
assert(all(~isnan(B(:)) & B(:)>=0 & (isinf(B(:)) | B(:)==floor(B(:)))), ...
    'HFL:Capacity','Bandwidth capacities must be nonnegative integral units.');
B = min(B,M);
% Single-layer graphs have no cross-slot compute nodes (document S2).
actual_c2e_map=cell(1,numel(EdgeSet)); max_layer=0;
active = EdgeSet; removed=[];
% Remove an invalid physical relay from ALL time slots, rebuild and re-solve.
while true
    [net,comp,s,t,dis] = build_graph(B,ClientSet,active,Cloud,n,L,o,M);
    [flow,total,cost] = solve_flow(net,t,s,t);
    bad=[];
    for j=1:size(comp,1)
        ids=comp(j,4:6); f=flow(ids);
        if any(f>0) && ~(f(1)>=2 && f(2)==1 && f(3)>=1)
            bad(end+1)=comp(j,1); %#ok<AGROW>
        end
    end
    if isempty(bad), break; end
    bad=unique(bad); removed=union(removed,bad);
    active=setdiff(active,bad,'stable');
end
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
    'DirectClients',direct,'ServedClients',served,'Options',o);
% Computations columns: physical node, input layer, virtual node,
% input edge index, output edge index, dissipation edge index.
% Edge kinds: 1 communication, 2 storage, 3 compute input, 4 compute output,
% 5 dissipation, 6 dissipation trunk, 7 source, 8 cloud sink.
end

function o=defaults(o,n,L,M)
assert(isstruct(o) && isscalar(o),'HFL:Options','options must be a scalar struct.');
d=struct('ComputeCapacity',M,'StorageCapacity',M,'CommunicationCost',1, ...
    'StorageCost',1,'ComputeCost',0.5,'OutputCost',0,'DissipationCost',10);
fields=fieldnames(o);
assert(all(ismember(fields,fieldnames(d))),'HFL:Options','Unknown options field.');
fields=fieldnames(d);
for k=1:numel(fields)
    key=fields{k}; if ~isfield(o,key), o.(key)=d.(key); end
    v=o.(key);
    if endsWith(key,'Capacity')
        assert(isnumeric(v) && isreal(v) && all(~isnan(v(:)) & v(:)>=0 & ...
            (isinf(v(:)) | v(:)==floor(v(:)))), 'HFL:Capacity','Invalid capacity.');
        if isscalar(v), v=repmat(v,n,max(0,L-1)); end
        assert(isequal(size(v),[n max(0,L-1)]),'HFL:Shape','Invalid resource capacity shape.');
        o.(key)=min(v,M);
    else
        validateattributes(v,{'numeric'},{'real','scalar','finite','nonnegative'});
    end
end
assert(o.DissipationCost>o.OutputCost,'HFL:Penalty', ...
    'DissipationCost must exceed OutputCost.');
end

function [net,comp,s,t,dis]=build_graph(B,clients,active,cloud,n,L,o,M)
% Each physical copy keeps its ordinary communication and storage links.
% Compute links form a parallel path across a time boundary, not free storage.
comp=zeros(numel(active)*max(0,L-1),6); count=0;
base=n*L; dis=base+size(comp,1)+1; s=dis+1; t=s+1;
u=[]; v=[]; cap=[]; cost=[]; kind=[];
for layer=1:L
    [a,b,w]=find(B(:,:,layer));
    for j=1:numel(w)
        if a(j)~=b(j)
            push(a(j)+(layer-1)*n,b(j)+(layer-1)*n,w(j),o.CommunicationCost,1);
        end
    end
    push(cloud+(layer-1)*n,t,M,0,8);
    if layer==L, continue; end
    for node=1:n
        push(node+(layer-1)*n,node+layer*n,o.StorageCapacity(node,layer),o.StorageCost,2);
    end
    for node=active
        count=count+1; c=base+count; capacity=o.ComputeCapacity(node,layer);
        in=push(node+(layer-1)*n,c,capacity,o.ComputeCost,3);
        out=push(c,node+layer*n,1,o.OutputCost,4);
        diss=push(c,dis,max(0,capacity-1),o.DissipationCost,5);
        comp(count,:)=[node layer c in out diss];
    end
end
push(dis,t,M,0,6);
for node=clients, push(s,node,1,0,7); end
net=table(u(:),v(:),cap(:),cost(:),kind(:), ...
    'VariableNames',{'From','To','Capacity','Cost','Kind'});
    function id=push(a,b,c,w,k)
        id=numel(u)+1; u(id)=a; v(id)=b; cap(id)=c; cost(id)=w; kind(id)=k;
    end
end

function [flow,value,cost]=solve_flow(net,N,s,t)
% Two LPs give lexicographic maximum flow then minimum cost. The incidence
% matrix is totally unimodular; integral capacities admit integral vertices.
E=height(net); idx=(1:E)';
A=sparse([net.From;net.To],[idx;idx],[ones(E,1);-ones(E,1)],N,E);
internal=setdiff(1:N,[s t]); Aeq=A(internal,:); beq=zeros(numel(internal),1);
source=full(A(s,:)); opt=optimoptions('linprog','Display','none','Algorithm','dual-simplex');
[x,~,flag]=linprog(-source',[],[],Aeq,beq,zeros(E,1),net.Capacity,opt);
assert(flag>0,'HFL:Solver','Maximum-flow LP failed.');
value=round(source*x);
[x,~,flag]=linprog(net.Cost,[],[],[Aeq;source],[beq;value],zeros(E,1),net.Capacity,opt);
assert(flag>0,'HFL:Solver','Minimum-cost LP failed.');
flow=round(x);
assert(max(abs(flow-x))<1e-5 && all(flow>=0 & flow<=net.Capacity) && ...
    all(Aeq*flow==0) && source*flow==value,'HFL:Integral','Invalid integral flow.');
cost=net.Cost'*flow;
end



