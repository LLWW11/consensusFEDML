function count=repair_import(jobs,root)
%REPAIR_IMPORT 先回放离线已证明的五条和本机双重核查通过的二十一条，不占用服务器求解额度。
folder=fileparts(fileparts(mfilename('fullpath')));
prev=fullfile(folder,'previous');
for arm={'OPT-2','OPT-All'}
    dst=fullfile(root,arm{1});
    if ~isfolder(dst),mkdir(dst);end
end
files=dir(fullfile(folder,'confirmed','*.mat'));
names=string({files.name});
count=0;
for i=1:numel(jobs)
    t=jobs{i};name=[t.key '.mat'];
    file=fullfile(root,['OPT-' t.arm],name);
    if t.proof==0 && ~any(names==string(name)),continue;end
    if isfile(file)
        a=load(file);
        repair_validate(t,a);
        count=count+1;
        continue
    end
    if t.proof>0
        a=repair_seed(t,file,prev);
    else
        a=load(fullfile(folder,'confirmed',name));
        a.localSeconds=a.seconds;
        a.seconds=0;a.solverSeconds=0;a.source='MATLAB+HiGHS';
    end
    repair_validate(t,a);
    milp_atomic(file,a);
    count=count+1;
end
assert(count==26,'随包的已认证任务不完整。');
fprintf('已复核随包的 %d 条结果，实际最多提交 %d 条。\n',count,numel(jobs)-count);
end
