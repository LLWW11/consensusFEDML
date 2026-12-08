function results=compare_single_solve(B,clients,edges,cloud,n,L,options)
% Compare the two methods on identical graph inputs. No outer search.
% Example: results=compare_single_solve(B,[1 2],3,4,4,2);
if nargin<7, options=struct(); end
methods={'maxflow','constrained'}; results=struct();
for k=1:2
 options.Method=methods{k};
 [g,c,l,m,d]=HFL_SnF_v5(B,clients,edges,cloud,n,L,options);
 results.(methods{k})=struct('Groups',g,'Counts',c,'MaxLayer',l,'Map',{m},'Detail',d);
 fprintf('%s: calls=%d, valid=%d, raw flow=%d, delivered=%d, cost=%g\n', ...
    methods{k},d.SolverCalls,d.Valid,d.RawMaxFlow,d.MaxFlow,d.TotalCost);
end
end
