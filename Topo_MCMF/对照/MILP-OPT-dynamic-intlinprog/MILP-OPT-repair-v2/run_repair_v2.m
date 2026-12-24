function report=run_repair_v2(varargin)
%RUN_REPAIR_V2 仅从本目录启动新版，默认四十进程，持续轮转直至全部完成或遇到无法判断的错误。
root=fileparts(mfilename('fullpath'));
assert(strcmpi(which('run_repair'),fullfile(root,'run_repair.m')),'请把当前目录切换到新版补算文件夹。');
report=run_repair(varargin{:});
end
