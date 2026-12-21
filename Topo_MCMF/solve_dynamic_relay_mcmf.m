function [best,base,info] = solve_dynamic_relay_mcmf(B,clients,fixed,cloud,adj,opt)
%SOLVE_DYNAMIC_RELAY_MCMF 以固定 A5 为保底，用最小割筛选、局部重预约和全局接入增员。
%   adj 为未受占用影响的物理邻接矩阵。best.RelaySet 与 best.ClientMap 一一对应。
%   info 记录整轮开销。best.Search 只描述产生最终解的那次精确求解。
if nargin<6, opt=dynamic_mcmf_options(); end
clients=clients(:)'; fixed=fixed(:)';
n=size(B,1); M=numel(clients);
assert(isequal(size(adj),[n n]) && ~isempty(fixed) && M>0);
validate_options(opt);
clockAll=tic;
base=solve_fixed_relay_mcmf(B,clients,fixed,cloud,[],opt.Fixed);
baseSeconds=toc(clockAll);
base.RelaySet=fixed;
best=base;
info=struct('BaseSeconds',baseSeconds,'PrecheckSeconds',0,'LocalSeconds',0, ...
    'RefineSeconds',0,'ExtraSeconds',0,'TotalSeconds',0,'PrecheckCalls',0, ...
    'LocalCalls',0,'RefineCalls',0,'ExtraMCMFCalls',0,'RefineCandidates',0, ...
    'RefineTruncated',false,'LocalTruncated',false,'LocalCandidates',0,'WaitPruned',0, ...
    'UpperAll',M,'UpperFixed',base.Search.UpperBound,'Iterations',0, ...
    'Opens',0,'Swaps',0,'Accepted',0,'Stop','full','Trace',{{}});
if base.Served<M
    pre=tic;
    % 放宽网络允许同一边缘有多个收集口，回云只查可达性，不扣除代表流。
    hops=distances(digraph(double(adj>0)),cloud);
    pool=reshape(union(fixed,find(hops>=opt.MinHop & hops<=opt.MaxHop)),1,[]);
    G=te_graph(B,n,size(B,3),1,1,M+numel(pool),0);
    G.Cloud=cloud;
    G.Arc=sparse(G.From,G.To,(1:numel(G.From))',G.NT,G.NT);
    G.Up=upload_graph(G,G.Cap);
    reachable=isfinite(distances(flipedge(G.Up),G.NT+1));
    G.Viable=reshape(reachable(1:G.NT),n,G.L);
    G.Nodes=reshape(1:G.NT,n,G.L);
    info.UpperAll=relay_access_count(G,clients,G.Cap,ports(G,pool),M,0);
    assert(info.UpperFixed<=info.UpperAll && base.Served<=info.UpperFixed);
    info.PrecheckCalls=1;
    info.PrecheckSeconds=toc(pre);
    info.Stop='upper';
    if base.Served<info.UpperAll
        [best,info]=improve(B,G,clients,fixed,pool,base,opt,info);
    end
end
info.TotalSeconds=toc(clockAll);
info.ExtraSeconds=info.TotalSeconds-info.BaseSeconds;
info.MaxFlowCalls=base.Search.MaxFlowCalls+info.PrecheckCalls+info.LocalCalls+info.RefineCalls;
info.MCMFCalls=base.MCMFCalls+info.ExtraMCMFCalls;
info.Certified=best.Served==info.UpperAll;
info.BudgetReached=info.LocalCalls>=opt.MaxDynamicFlowCalls;
assert(best.Served>=base.Served && best.Served<=info.UpperAll);
assert(info.LocalCalls<=opt.MaxDynamicFlowCalls);
assert(numel(setdiff(best.RelaySet,fixed))<=opt.MaxNewRelays);
end

function validate_options(o)
%VALIDATE_OPTIONS 允许用零次迭代、零次替换或零预算关闭对应阶段。
for key={'MinHop','MaxHop','TopCandidates','MaxLocalRelays','DynamicBeamWidth', ...
        'DynamicPathsPerLayer','MaxFinalists'}
    validateattributes(o.(key{1}),{'numeric'},{'finite','integer','positive','scalar'});
end
for key={'MaxIterations','MaxNewRelays','MaxSwapPerCandidate','MaxDynamicFlowCalls'}
    validateattributes(o.(key{1}),{'numeric'},{'finite','integer','nonnegative','scalar'});
end
assert(o.MinHop<=o.MaxHop);
end

function nodes = ports(G,relays)
%PORTS 返回给定物理边缘全部可回云的时空收集口。
a=G.Nodes(relays,:);
nodes=a(G.Viable(relays,:));
end

function up = upload_graph(G,cap)
%UPLOAD_GRAPH 仅回云阶段将云视为吸收点，各时间片的云都有到虚拟汇的逻辑弧。
clouds=(G.Cloud:G.n:G.NT)';
keep=cap>0 & ~ismember(G.From,clouds);
up=digraph([G.From(keep);clouds],[G.To(keep);repmat(G.NT+1,G.L,1)], ...
    [G.Cost(keep);zeros(G.L,1)],G.NT+1);
end

function [best,d] = improve(B,G,clients,fixed,pool,best,o,d)
%IMPROVE 只接受严格增员的完整方案，更新后重新计算当前集合上界与割。
d.Stop='iterations';
for it=1:o.MaxIterations
    if d.LocalCalls>=o.MaxDynamicFlowCalls, d.Stop='budget'; break; end
    if numel(setdiff(best.RelaySet,fixed))>=o.MaxNewRelays, d.Stop='new_limit'; break; end
    pre=tic;
    [upper,side]=relay_access_count(G,clients,G.Cap,ports(G,best.RelaySet),numel(clients),0);
    d.PrecheckCalls=d.PrecheckCalls+1;
    assert(best.Served<=upper && upper<=d.UpperAll);
    if it==1, assert(upper==d.UpperFixed); end
    % 只有当前集合已达界时，才允许用割源侧排除单点扩展。
    useCut=upper==best.Served;
    d.PrecheckSeconds=d.PrecheckSeconds+toc(pre);
    local=tic;
    [ranked,viable,eligible]=rank_candidates(G,clients,pool,best,side,useCut,o);
    trace=struct('Before',best.Served,'CurrentUpper',upper,'UseCut',useCut, ...
        'Viable',viable,'Eligible',eligible,'Top',[ranked.Node], ...
        'Added',0,'Dropped',0,'After',best.Served,'Finalists',0,'Calls',0);
    d.Iterations=it;
    callsBefore=d.LocalCalls;
    [winners,d]=test_actions(G,clients,best,ranked,o,d);
    d.LocalSeconds=d.LocalSeconds+toc(local);
    trace.Calls=d.LocalCalls-callsBefore;
    trace.Finalists=numel(winners);
    for k=1:numel(winners)
        refine=tic;
        w=winners(k);
        % 直接重放已评分预约，再按入选的名单和组数执行提前到云。
        trial=solve_fixed_relay_mcmf(B,clients,w.Relays,G.Cloud,[],o.Fixed,w.Plan);
        trial.RelaySet=w.Relays;
        d.RefineSeconds=d.RefineSeconds+toc(refine);
        d.RefineCalls=d.RefineCalls+trial.Search.MaxFlowCalls;
        d.ExtraMCMFCalls=d.ExtraMCMFCalls+trial.MCMFCalls;
        d.RefineCandidates=d.RefineCandidates+trial.Search.UplinkCandidates;
        d.RefineTruncated=d.RefineTruncated || trial.Search.BeamTruncated;
        assert(trial.Served==w.Plan.Served && trial.Served>trace.Before);
        if trial.Served>best.Served || (trial.Served==best.Served && ...
                (trial.MaxLayer<best.MaxLayer || (trial.MaxLayer==best.MaxLayer && trial.Cost<best.Cost)))
            best=trial;
            trace.Added=w.Added;
            trace.Dropped=w.Dropped;
        end
    end
    trace.After=best.Served;
    d.Trace{it}=trace;
    d.Accepted=d.Accepted+(trace.After>trace.Before);
    if best.Served==d.UpperAll, d.Stop='upper'; break; end
    if d.LocalCalls>=o.MaxDynamicFlowCalls, d.Stop='budget'; break; end
    if isempty(ranked), d.Stop='no_candidate'; break; end
    if isempty(winners), d.Stop='no_gain'; break; end
end
end

function [ranked,nViable,nEligible] = rank_candidates(G,clients,pool,best,side,useCut,o)
%RANK_CANDIDATES 按未交付覆盖、占用冲突、到云层及路径成本排序，物理编号破同分。
missing=setdiff(clients,[best.ClientMap{:}]);
reach=isfinite(distances(digraph(G.From,G.To,[],G.NT),missing,1:G.NT));
occupied=best.IngressFlow+best.UplinkFlow>=G.Cap;
ranked=struct('Node',{},'Ready',{},'Conflicts',{},'SwapOrder',{},'Score',{});
nViable=0;
for e=setdiff(pool,best.RelaySet)
    ready=ports(G,e);
    if isempty(ready), continue; end
    nViable=nViable+1;
    if useCut, ready=ready(side(ready)); end
    if isempty(ready), continue; end
    % 等待弧充足，最晚可达收集口覆盖先前所有能到达的未交付客户端。
    last=max(ready);
    coverage=nnz(reach(:,last));
    path=shortestpath(G.Up,last,G.NT+1);
    route=path_option(G,path);
    busy=route.PathEdges(occupied(route.PathEdges));
    shared=zeros(1,numel(best.RelaySet));
    for j=find(best.Counts>0)
        shared(j)=nnz(ismember(best.UplinkPathEdges{j},busy));
    end
    % 先替换共享饱和弧的代表流，再考虑低负载的实际非空组。
    active=find(best.Counts>0);
    [~,ord]=sortrows([-shared(active)' best.Counts(active)' active'],[1 2 3]);
    order=reshape(active(ord),1,[]);
    score=[-coverage numel(busy) route.ArrivalLayer numel(route.PathEdges) e];
    ranked(end+1)=struct('Node',e,'Ready',ready,'Conflicts',order(shared(order)>0), ...
        'SwapOrder',order,'Score',score); %#ok<AGROW>
end
nEligible=numel(ranked);
if nEligible>0
    [~,idx]=sortrows(vertcat(ranked.Score));
    ranked=ranked(idx(1:min(o.TopCandidates,nEligible)));
end
end

function [winners,d] = test_actions(G,clients,best,ranked,o,d)
%TEST_ACTIONS 先对所有入选节点尝试 Open，之后按替换优先级轮转以共用预算。
winners=struct('Plan',{},'Relays',{},'Added',{},'Dropped',{},'Score',{});
for pass=0:min(o.MaxSwapPerCandidate,best.GroupCount)
    for r=1:numel(ranked)
        if d.LocalCalls>=o.MaxDynamicFlowCalls, return; end
        cand=ranked(r);
        drop=0;
        if pass>0
            drop=cand.SwapOrder(pass);
            d.Swaps=d.Swaps+1;
        else
            d.Opens=d.Opens+1;
        end
        [state,d]=local_beam(G,clients,best,cand,drop,o,d);
        if isempty(state), continue; end
        plan=state.Plan;
        plan.Served=state.Bound;
        plan.UpperBound=d.UpperAll;
        deleted=0;
        if drop>0, deleted=best.RelaySet(drop); end
        % 完整预约只按人数、预约最晚层与预约成本初排，接入费用在重放后确定。
        score=[-plan.Served max(plan.ArrivalLayer) state.Cost];
        winners(end+1)=struct('Plan',plan,'Relays',state.Relays,'Added',cand.Node, ...
            'Dropped',deleted,'Score',score); %#ok<AGROW>
        [~,ord]=sortrows(vertcat(winners.Score));
        winners=winners(ord(1:min(end,o.MaxFinalists)));
        if state.Bound==d.UpperAll && numel(winners)>=o.MaxFinalists, return; end
    end
end
end

function [winner,d] = local_beam(G,clients,best,cand,drop,o,d)
%LOCAL_BEAM 仅冻结有效的未冲突回云预约。释放旧接入流，每次上界都重新考虑全部客户端。
winner=[];
keep=find((1:numel(best.RelaySet))~=drop);
relays=[best.RelaySet(keep) cand.Node];
conf=cand.Conflicts(cand.Conflicts~=drop);
conf=conf(1:min(numel(conf),o.MaxLocalRelays-1));
[~,positions]=ismember(conf,keep);
local=[numel(relays) reshape(positions,1,[])];
K=numel(relays);
p=struct('ReadyNode',zeros(1,K),'ArrivalLayer',zeros(1,K), ...
    'PathEdges',{cell(1,K)},'Residual',G.Cap);
for k=1:numel(keep)
    j=keep(k);
    if best.Counts(j)==0 || ismember(j,conf), continue; end
    path=best.UplinkPathEdges{j};
    p.ReadyNode(k)=G.Nodes(relays(k),best.ReadyLayer(j));
    p.ArrivalLayer(k)=best.ArrivalLayer(j);
    p.PathEdges{k}=path;
    p.Residual(path)=p.Residual(path)-1;
end
assert(all(p.Residual>=0));
up=upload_graph(G,p.Residual);
choices=cell(size(local));
for t=1:numel(local)
    r=local(t);
    if t==1
        slots=cand.Ready;
    else
        slots=ports(G,relays(r));
    end
    [choices{t},pruned]=routes(G,up,slots,o.DynamicPathsPerLayer);
    d.WaitPruned=d.WaitPruned+pruned;
    if t==1 && isempty(choices{t}), return; end
    if t>1
        % 对旧边缘允许放弃预约，同时始终保留原可行路径作为分支。
        j=keep(r);
        old=struct('ReadyNode',G.Nodes(relays(r),best.ReadyLayer(j)), ...
            'ArrivalLayer',best.ArrivalLayer(j),'PathEdges',best.UplinkPathEdges{j}(:));
        choices{t}=append_unique(choices{t},old);
        choices{t}(end+1)=struct('ReadyNode',0,'ArrivalLayer',0,'PathEdges',[]);
    end
    d.LocalCandidates=d.LocalCandidates+numel(choices{t})-(t>1);
end
beam=struct('Plan',p,'Relays',relays,'Bound',0,'Cost',sum(G.Cap-p.Residual));
for t=1:numel(local)
    r=local(t);
    future=ports(G,relays(local(t+1:end)));
    successors=beam([]);
    for a=1:numel(beam)
        for choice=choices{t}
            if d.LocalCalls>=o.MaxDynamicFlowCalls, return; end
            path=choice.PathEdges;
            q=beam(a);
            if any(q.Plan.Residual(path)<1), continue; end
            q.Plan.ReadyNode(r)=choice.ReadyNode;
            q.Plan.ArrivalLayer(r)=choice.ArrivalLayer;
            q.Plan.PathEdges{r}=path;
            q.Plan.Residual(path)=q.Plan.Residual(path)-1;
            q.Cost=q.Cost+numel(path);
            % 未决边缘放宽为所有可回云收集口，完整状态即为真实最大接入人数。
            outlets=[q.Plan.ReadyNode future(:)'];
            q.Bound=relay_access_count(G,clients,q.Plan.Residual,outlets,numel(clients),0);
            d.LocalCalls=d.LocalCalls+1;
            if q.Bound<=best.Served, continue; end
            if t==numel(local)
                if isempty(winner) || q.Bound>winner.Bound || ...
                        (q.Bound==winner.Bound && q.Cost<winner.Cost)
                    winner=q;
                end
                if q.Bound==d.UpperAll, return; end
            else
                successors(end+1)=q; %#ok<AGROW>
            end
        end
    end
    if isempty(successors), return; end
    [~,idx]=sortrows([-[successors.Bound]' [successors.Cost]']);
    d.LocalTruncated=d.LocalTruncated || numel(idx)>o.DynamicBeamWidth;
    beam=successors(idx(1:min(o.DynamicBeamWidth,numel(idx))));
end
end

function [options,pruned] = routes(G,up,slots,limit)
%ROUTES 基于冻结后的容量，按收集时间从晚到早生成最短路及绕开单弧的备选路。
options=struct('ReadyNode',{},'ArrivalLayer',{},'PathEdges',{});
pruned=0;
for node=reshape(sort(slots,'descend'),1,[])
    nodes=shortestpath(up,node,G.NT+1);
    if isempty(nodes), continue; end
    first=path_option(G,nodes);
    [options,removed]=add_route(G,options,first);
    pruned=pruned+removed;
    if limit==1, continue; end
    alt=options([]);
    for edge=first.PathEdges(:)'
        path=shortestpath(rmedge(up,G.From(edge),G.To(edge)),node,G.NT+1);
        if ~isempty(path), alt=append_unique(alt,path_option(G,path)); end
    end
    [~,ord]=sort(arrayfun(@(v) numel(v.PathEdges),alt));
    for k=ord(1:min(numel(ord),limit-1))
        [options,removed]=add_route(G,options,alt(k));
        pruned=pruned+removed;
    end
end
end

function [options,removed] = add_route(G,options,item)
%ADD_ROUTE 如果只比已有路径多了起点等待，晚收集可承接所有早到的客户端。
%   仅合并完全相同的时空弧后缀。这里等待容量为客户端数加候选数，不构成瓶颈。
removed=false;
for later=options
    extra=numel(item.PathEdges)-numel(later.PathEdges);
    if extra<=0 || later.ReadyNode~=item.ReadyNode+extra*G.n, continue; end
    prefix=item.PathEdges(1:extra);
    if all(G.To(prefix)-G.From(prefix)==G.n) && isequal(item.PathEdges(extra+1:end),later.PathEdges)
        removed=true;
        return
    end
end
options=append_unique(options,item);
end

function item = path_option(G,nodes)
%PATH_OPTION 去掉逻辑汇点，把物理时空路径映射为原图弧编号。
nodes=nodes(1:end-1);
ids=full(G.Arc(sub2ind([G.NT G.NT],nodes(1:end-1),nodes(2:end))));
item=struct('ReadyNode',nodes(1),'ArrivalLayer',ceil(nodes(end)/G.n),'PathEdges',ids(:));
end

function options = append_unique(options,item)
%APPEND_UNIQUE 同一个收集时间片、同一条弧序列只保留一次。
for q=options
    if q.ReadyNode==item.ReadyNode && isequal(q.PathEdges,item.PathEdges), return; end
end
options(end+1)=item;
end
