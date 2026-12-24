function verify_matlab()
%VERIFY_MATLAB 用随包原版八时间片模型复核所有本地新增向量，只读取输入。
here=fileparts(mfilename('fullpath'));
root=fileparts(here);
data=load(fullfile(here,'补齐结果.mat'));
t=readtable(fullfile(here,'remaining_28.csv'),'TextType','string');
assert(height(t)==28 && numel(fieldnames(data.Evidence))==28);
assert(isequal(size(data.P2),[1000 8 5]) && all(data.Score2<=data.ScoreAll,'all'));
% 在临时位置加载原验证器，避免修改工程目录、搜索路径或服务器检查点。
work=tempname;
mkdir(work);
original=pwd;
guard=onCleanup(@() restore_directory(original,work)); %#ok<NASGU>
for file={'milp_model.m','milp_verify.m'}
    copyfile(fullfile(root,'private',file{1}),work);
end
cd(work);
for i=1:height(t)
    key=char(t.Key(i));
    a=load(fullfile(root,'Results_repair',char(t.Arm(i)),[key '.mat']),'job');
    [model,k]=milp_model(a.job.s,a.job.cap);
    v=double(data.Evidence.(strrep(key,'-','_')));
    m=milp_verify(a.job.s,model,k,v);
    assert(m.Served==t.Served(i) && m.Last==t.Last(i) && m.Objective==t.Score(i));
    assert(m.NewCount==t.NewCount(i) && m.Groups==t.Groups(i));
    score=data.(['Score' a.job.arm]);
    assert(score(t.Round(i),data.U==t.U(i),strcmp(data.Topology,t.Topology(i)))==m.Objective);
end
fprintf('verified %d, means %.6f %.6f %.6f %.6f\n',height(t),mean(data.P2,'all'),...
    mean(data.PAll,'all'),mean(data.Transport2,'all'),mean(data.TransportAll,'all'));
end

function restore_directory(original,work)
%RESTORE_DIRECTORY 仅清理本次自行复制的两个临时文件。
cd(original);
for file={'milp_model.m','milp_verify.m'}
    target=fullfile(work,file{1});
    if isfile(target),delete(target);end
end
rmdir(work);
end
