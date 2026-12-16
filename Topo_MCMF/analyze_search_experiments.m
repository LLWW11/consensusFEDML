function [summary,pairs] = analyze_search_experiments(file,draw)
%ANALYZE_SEARCH_EXPERIMENTS 从独立归档生成全量与困难样本统计，可选离线绘图。
if nargin<2, draw = true; end
d = load(file,'s','snapshots');
s = d.s;
folder = fileparts(file);
stream = RandStream('mt19937ar','Seed',314159);
ablation = strcmp(s.Name,'Ablation');
if ablation
    contrasts = [1 2;2 3;2 4;3 5;4 5;5 6;1 6];
else
    other = setdiff(1:numel(s.ID),5);
    contrasts = [repmat(5,numel(other),1),other'];
end
stats = {};
diffs = {};
for u = 1:numel(s.Util)
    r = vertcat(d.snapshots{:,u});
    m = vertcat(r.Metrics);
    greedy = [r.Greedy]';
    hard = greedy<[r.UpperBound]';
    for group = ["all","hard"]
        keep = group=="all" | hard;
        count = nnz(keep);
        % 空子集保留样本数，统计量记为 NaN。
        for i = 1:numel(s.ID)
            a = m(keep,i);
            v = nan(1,15);
            if count>0
                gain = [a.Served]'-greedy(keep);
                v = [mean([a.Served]),mean([a.Served]==s.NumNodes-1),mean([a.GroupCount]),...
                    mean([a.MaxLayer]),mean([a.TransportTime]),mean([a.SolverRuntime]),...
                    prctile([a.SolverRuntime],95),mean([a.MaxFlowCalls]),mean([a.MCMFCalls]),...
                    mean([a.UplinkCandidates]),mean([a.BeamTruncated]),mean([a.OptimalCertified]),...
                    mean(gain),mean(gain>0),mean([a.UpperBound])];
            end
            stats(end+1,:) = [{s.Util(u),group,count,s.ID(i),s.Width(i),s.Paths(i),s.Early(i)},num2cell(v)]; %#ok<AGROW>
        end
        % 同一次抽样覆盖所有配置，保留配对和交互项的相关性。
        idx = [];
        if count>0, idx = randi(stream,count,count,2000); end
        for field = ["Served","FullRate","GroupCount","MaxLayer","TransportTime","SolverRuntime"]
            if field=="FullRate"
                x = double(reshape([m.Served],size(m))==s.NumNodes-1);
            else
                x = reshape([m.(field)],size(m));
            end
            x = x(keep,:);
            delta = x(:,contrasts(:,2))-x(:,contrasts(:,1));
            labels = s.ID(contrasts(:,2))+"-"+s.ID(contrasts(:,1));
            if ablation && field=="Served"
                delta = [delta,x(:,5)-x(:,3)-x(:,4)+x(:,2)]; %#ok<AGROW>
                labels(end+1) = "A4-A2-A3+A1";
            end
            for j = 1:numel(labels)
                ci = [NaN NaN]; avg = NaN;
                if count>0
                    z = delta(:,j);
                    avg = mean(z);
                    ci = prctile(mean(reshape(z(idx),count,[]),1),[2.5 97.5]);
                end
                diffs(end+1,:) = {s.Util(u),group,count,labels(j),field,avg,ci(1),ci(2)}; %#ok<AGROW>
            end
        end
    end
end
summary = cell2table(stats,'VariableNames',{'Util','Subset','N','ID','BeamWidth','PathsPerLayer',...
    'MinimizeMaxLayer','Served','FullRate','GroupCount','MaxLayer','TransportTime','SolverRuntime',...
    'P95','MaxFlowCalls','MCMFCalls','UplinkCandidates','BeamTruncated','OptimalCertified',...
    'Gain','ImproveRate','UpperBound'});
pairs = cell2table(diffs,'VariableNames',{'Util','Subset','N','Contrast','Metric','Delta','Lower95','Upper95'});
writetable(summary,fullfile(folder,'summary.csv'));
writetable(pairs,fullfile(folder,'paired.csv'));
if draw
    plot_results(summary(string(summary.Subset)=="all",:),s,folder);
end
end

function plot_results(t,s,folder)
%PLOT_RESULTS 展示全量曲线，按参数实际取值排列，保留共享基准点。
if strcmp(s.Name,'Ablation')
    fields = {{'Served'},{'FullRate'},{'GroupCount'},{'MaxLayer','TransportTime'},{'SolverRuntime','P95'}};
    names = ["served","full","groups","early","runtime"];
    for j = 1:numel(fields)
        ids = 1:6;
        if j==4, ids = 5:6; end
        curves(t,s.Util,'Utilization',ids,s.ID(ids),fields{j},fullfile(folder,names(j)));
    end
else
    curves(t,s.Width(s.BeamIndex),'BeamWidth',s.BeamIndex,[],{'Served','FullRate'},fullfile(folder,'beam_quality'));
    curves(t,s.Width(s.BeamIndex),'BeamWidth',s.BeamIndex,[],{'SolverRuntime','MaxFlowCalls'},fullfile(folder,'beam_cost'));
    curves(t,s.Paths(s.PathIndex),'PathsPerLayer',s.PathIndex,[],{'Served','FullRate'},fullfile(folder,'path_quality'));
    curves(t,s.Paths(s.PathIndex),'PathsPerLayer',s.PathIndex,[],{'SolverRuntime','UplinkCandidates'},fullfile(folder,'path_cost'));
end
end

function curves(t,x,label,ids,legendNames,fields,base)
%CURVES 使用独立纵轴绘制各指标，导出可编辑图、位图和矢量图。
f = figure('Visible','off','Color','w','Position',[50 50 610*numel(fields) 430]);
cleanup = onCleanup(@() close(f));
tiledlayout(f,1,numel(fields),'Padding','compact');
for j = 1:numel(fields)
    ax = nexttile;
    y = t.(fields{j});
    if isempty(legendNames)
        plot(ax,x,y(ids),'-o','LineWidth',1.6);
    else
        y = reshape(y,6,[])';
        hold(ax,'on');
        styles = {'-o','--s','-^','--d','-v','--x'};
        for i = 1:numel(ids)
            plot(ax,x,y(:,ids(i)),styles{i},'LineWidth',1.4);
        end
        legend(ax,legendNames,'Location','best');
    end
    grid(ax,'on'); xticks(ax,x); xlabel(ax,label);
    unit = '';
    if ismember(string(fields{j}),["SolverRuntime","P95"]), unit = ' (s)'; end
    ylabel(ax,[fields{j} unit]);
end
base = char(base);
savefig(f,[base '.fig']);
exportgraphics(f,[base '.png'],'Resolution',200);
exportgraphics(f,[base '.pdf'],'ContentType','vector');
end
