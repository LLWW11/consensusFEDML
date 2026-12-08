function [OptimEdgeSet,optim_client_num,detail]=LocalSearch_EdgeSet_close_v4(B,adj,Cloud,clients,n,L,MinHop,MaxHop,TargetHop,options)
% Preserve the original Open/Close/Swap order with the shared evaluator.
if nargin<10, options=struct(); end
[OptimEdgeSet,optim_client_num,detail]=LocalSearch_EdgeSet_v4( ...
    B,adj,Cloud,clients,n,L,MinHop,MaxHop,TargetHop,options,{'open','close','swap'});
end
