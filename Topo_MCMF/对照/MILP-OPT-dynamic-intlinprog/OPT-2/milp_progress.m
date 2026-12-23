function [queue,guard] = milp_progress(path,state,ids)
%MILP_PROGRESS 客户端异步接收已完成结果，保存中间检查点，不切分或暂停 parfor。
queue = parallel.pool.DataQueue;
pending = false(size(state.rows));
pending(ids) = true;
total = numel(ids);
start = tic;
last = tic;
listener = afterEach(queue,@receive);
% 正常返回或用户中断时均停止回调，避免迟到的消息覆盖最终归档。
guard = onCleanup(@() delete(listener));

    function receive(packet)
        %RECEIVE 只在客户端写文件，按完成顺序接收，按原轮次归档。
        i = packet{1};
        if ~pending(i), return; end
        pending(i) = false;
        state.rows{i} = packet{2};
        left = nnz(pending);
        done = total-left;
        if left==0 || (mod(done,50)~=0 && left>5 && toc(last)<30), return; end
        fprintf('%s U=%.1f 已返回 %d/%d，待返回 %d，已用 %.1f 秒\n',...
            state.name,state.u/10,done,total,left,toc(start));
        if left<=5
            for id=find(pending)'
                fprintf('  待返回 round=%d seed=%d\n',id,state.seeds(id));
            end
        end
        try
            milp_atomic(path,state);
        catch err
            warning('MILP:Progress','中间保存失败，整档结束时重新保存。%s',err.message);
        end
        last = tic;
    end
end
