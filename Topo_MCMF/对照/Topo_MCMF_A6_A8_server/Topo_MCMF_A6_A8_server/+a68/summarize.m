function [summary,paired,runtime] = summarize(s,snapshots,folder,history)
%SUMMARIZE 汇总新组和可选历史对照，配对顺序统一为前者减后者。
if nargin<4, history = struct(); end
withHistory = nargin==4;
r = vertcat(snapshots{:});
m = vertcat(r.Metrics);
assert(isequal([r.Seed]',repmat(s.Seeds(:),numel(s.Util),1)) && ...
    isequal([r.Util]',repelem(s.Util(:),s.EpochCount)),'快照顺序或种子不匹配。');
allArms = history;
for k = 1:3
    allArms.(s.ID(k)) = m(:,k);
end
ids = string(fieldnames(allArms))';
summaryRows = {};
pairRows = {};
timeRows = {};
contrasts = ["A6","A4";"A7","A4";"A8","A4";"A8","A6";"A8","A7";"A8","A5"];
% 汇总行用 NaN 标明跨档统计，P95 从全部逐轮记录重新计算。
for u = [s.Util NaN]
    keep = isnan(u) | [r.Util]'==u;
    for id = ids
        a = allArms.(id);
        a = a(keep);
        tag = "new";
        if isfield(history,id)
            tag = "historical";
        else
            summaryRows{end+1} = summarize_arm(a,s.Topology,u,id); %#ok<AGROW>
        end
        times = [a.SolverRuntime];
        timeRows{end+1} = struct('Topology',s.Topology,'Util',u,'ID',id,'Batch',tag, ...
            'N',numel(a),'MeanSeconds',mean(times),'MedianSeconds',median(times), ...
            'P95Seconds',prctile(times,95)); %#ok<AGROW>
    end
    for k = 1:size(contrasts,1)
        x = contrasts(k,1); y = contrasts(k,2);
        if ~isfield(allArms,y), continue; end
        a = allArms.(x); b = allArms.(y);
        pairRows{end+1} = compare_arms(a(keep),b(keep),s.Topology,u,x+"-"+y); %#ok<AGROW>
    end
    if isfield(history,'A4')
        % 交互项为二阶差分，没有单一参考名单或组数下限。
        row = compare_arms(m(keep,3),m(keep,1),s.Topology,u,"A8-A6-A7+A4");
        other = compare_arms(m(keep,2),history.A4(keep),s.Topology,u,"A7-A4");
        for f = ["ServedDelta","FullRateDelta","GroupDelta","MaxLayerDelta","TransportDelta"]
            row.(f) = row.(f)-other.(f);
        end
        for f = ["ServedDropRate","ListChangeRate","GroupDropRate","ComparableN","ComparableTimeSaved"]
            row.(f) = NaN;
        end
        pairRows{end+1} = row; %#ok<AGROW>
    end
end
summary = struct2table([summaryRows{:}]);
paired = struct2table([pairRows{:}]);
runtime = struct2table([timeRows{:}]);
if withHistory
    writetable(paired,fullfile(folder,'historical_paired.csv'));
    writetable(runtime,fullfile(folder,'runtime_by_batch.csv'));
else
    writetable(summary,fullfile(folder,'summary.csv'));
    writetable(paired,fullfile(folder,'paired.csv'));
end
end

function row = summarize_arm(a,topology,u,id)
%SUMMARIZE_ARM 汇总一组的人员、层数、消耗和时间感知搜索诊断量。
row = struct('Topology',topology,'Util',u,'ID',id,'N',numel(a));
for field = ["Served","FullRate","GroupCount","GreedyClients","WinningClients","UpperBound", ...
        "OptimalCertified","GreedyMaxLayer","ReservedMaxLayer","MaxLayer","TransportTime", ...
        "SolverRuntime","MaxFlowCalls","MCMFCalls","UplinkCandidates","BeamTruncated", ...
        "TimePrunes","TieImprovements","ContinuedAtBound"]
    row.(field) = mean([a.(field)]);
end
row.P95 = prctile([a.SolverRuntime],95);
row.TimePrunesTotal = sum([a.TimePrunes]);
row.TieImprovementsTotal = sum([a.TieImprovements]);
row.ContinuedAtBoundTotal = sum([a.ContinuedAtBound]);
end

function row = compare_arms(a,b,topology,u,contrast)
%COMPARE_ARMS 名单按客户端编号排序，允许组内重排，节时为参考组减实验组。
people = [a.Served]-[b.Served];
groups = [a.GroupCount]-[b.GroupCount];
time = [a.TransportTime]-[b.TransportTime];
same = cellfun(@isequal,{a.Clients},{b.Clients});
comparable = same & groups>=0;
row = struct('Topology',topology,'Util',u,'Contrast',contrast,'N',numel(a), ...
    'ServedDelta',mean(people),'FullRateDelta',mean(double([a.FullRate])-double([b.FullRate])), ...
    'GroupDelta',mean(groups),'MaxLayerDelta',mean([a.MaxLayer]-[b.MaxLayer]), ...
    'TransportDelta',mean(time),'ServedDropRate',mean(people<0), ...
    'ListChangeRate',mean(~same),'GroupDropRate',mean(groups<0), ...
    'ComparableN',nnz(comparable),'ComparableTimeSaved',-mean(time(comparable)));
end
