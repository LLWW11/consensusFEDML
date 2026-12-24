function test_server_sample()
%TEST_SERVER_SAMPLE 在临时目录测试原队列中四十个大图难例，记录实测认证数和拆分进展。
[base,jobs]=repair_plan();
id=cellfun(@(j)j.id,jobs);
big=cellfun(@(t)strcmp(t.s.TopoOption,'TA2')&&ceil(t.hi/9)>ceil(t.lo/9)&&t.proof==0,jobs);
[~,ord]=sort(id+1e6*(~big));
sel=ord(1:40);
root=tempname;fprintf('TEMP=%s\n',root);
timer=tic;
repair_batch(jobs(sel),root,4,true,[3 1500],1);
r=repair_summary(root,base,jobs);
fprintf('SAMPLE n=%d closed=%d wall=%.2f\n',numel(sel),3165-r.Pending,toc(timer));
for ix=sel(:)'
    t=jobs{ix};a=load(fullfile(root,['OPT-' t.arm],[t.key '.mat']));
    if ~isempty(a.error),fprintf(2,'ERROR %s %s\n',t.key,a.error);end
end
end
