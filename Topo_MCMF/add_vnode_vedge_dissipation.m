function [net,comp,s,t,dis,o] = add_vnode_vedge_dissipation(B,clients,edges,cloud,n,L,o)
% Unified source/sink adapter: clients, relay set (possibly empty), and cloud.
% Communication/storage edges are preserved; computation crosses one slot.
% ComputeCapacity and StorageCapacity: scalar or n-by-(L-1).
% Cost defaults: communication=1, storage=1, compute=0.5, output=0,
% dissipation=10 (scalar or n-by-(L-1) array). Costs are separate from Capacity. Storage defaults to the
% total source supply (equivalent to unlimited storage for this experiment).
% comp columns: physical ID, layer, virtual ID, input/output/dissipation edge IDs.
if nargin<7, o=struct(); end
validateattributes(n,{'numeric'},{'scalar','integer','positive'});
validateattributes(L,{'numeric'},{'scalar','integer','positive'});
validateattributes(cloud,{'numeric'},{'scalar','integer','>=',1,'<=',n});
assert(size(B,1)==n && size(B,2)==n && size(B,3)>=L,'HFL:Shape','Invalid tensor.');
clients=clients(:)'; edges=edges(:)';
assert(all(ismember([clients edges],1:n)),'HFL:Nodes','Invalid node IDs.');
assert(numel(unique(clients))==numel(clients) && numel(unique(edges))==numel(edges), ...
    'HFL:Duplicate','Node sets must be unique.');
assert(~ismember(cloud,edges),'HFL:Cloud','Cloud cannot be a relay.');
M=numel(clients); o=defaults(o,n,L,M); B=B(:,:,1:L);
assert(isreal(B) && all(~isnan(B(:)) & B(:)>=0 & ...
    (isinf(B(:)) | B(:)==floor(B(:)))),'HFL:Capacity','Invalid bandwidth capacity.');
B=min(B,M);
[net,comp,s,t,dis]=build_graph(B,clients,edges,cloud,n,L,o,M);
end

function o=defaults(o,n,L,M)
assert(isstruct(o) && isscalar(o),'HFL:Options','options must be a scalar struct.');
d=struct('ComputeCapacity',M,'StorageCapacity',M,'CommunicationCost',1, ...
    'StorageCost',1,'ComputeCost',0.5,'OutputCost',0,'DissipationCost',10,'Method','constrained');
fields=fieldnames(o);
assert(all(ismember(fields,fieldnames(d))),'HFL:Options','Unknown options field.');
fields=fieldnames(d);
for k=1:numel(fields)
    key=fields{k}; if ~isfield(o,key), o.(key)=d.(key); end
    v=o.(key);
    if strcmp(key,'Method')
        o.Method=validatestring(v,{'constrained','maxflow'}); continue;
    end
    if endsWith(key,'Capacity')
        assert(isnumeric(v) && isreal(v) && all(~isnan(v(:)) & v(:)>=0 & ...
            (isinf(v(:)) | v(:)==floor(v(:)))), 'HFL:Capacity','Invalid capacity.');
        if isscalar(v), v=repmat(v,n,max(0,L-1)); end
        assert(size(v,1)==n && size(v,2)>=max(0,L-1),'HFL:Shape','Invalid resource capacity shape.');
        o.(key)=min(v(:,1:max(0,L-1)),M);
    elseif strcmp(key,'DissipationCost')
        validateattributes(v,{'numeric'},{'real','finite','nonnegative'});
        assert(isscalar(v) || (size(v,1)==n && size(v,2)>=max(0,L-1)), ...
            'HFL:Shape','DissipationCost must be scalar or node-by-slot.');
    else
        validateattributes(v,{'numeric'},{'real','scalar','finite','nonnegative'});
    end
end
assert(all(o.DissipationCost(:)>o.OutputCost),'HFL:Penalty', ...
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
        penalty=o.DissipationCost;
        if ~isscalar(penalty), penalty=penalty(node,layer); end
        diss=push(c,dis,max(0,capacity-1),penalty,5);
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

