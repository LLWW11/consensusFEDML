function milp_atomic(path,data)
%MILP_ATOMIC 先把 MAT 结构或 CSV 表写入同目录临时文件，成功后替换目标。
path = char(path);
[folder,~,ext] = fileparts(path);
temp = [tempname(folder) ext];
if strcmp(ext,'.mat')
    save(temp,'-struct','data','-v7');
else
    writetable(data,temp,'Encoding','UTF-8');
end
[ok,msg] = movefile(temp,path,'f');
assert(ok,'MILP:Save','保存失败 %s',msg);
end
