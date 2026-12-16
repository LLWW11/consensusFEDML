function adj = topology_links(name)
%TOPOLOGY_LINKS 按原始编号构造双向邻接矩阵，每个并行进程只读一次表。
persistent cache
if isfield(cache,name)
    adj = cache.(name);
    return;
end
folder = fullfile(fileparts(mfilename('fullpath')),'topologies');
nodes = readtable(fullfile(folder,[name '_nodes.csv']));
links = readtable(fullfile(folder,[name '_links.csv']));
n = height(nodes);
assert(isequal(sort(nodes.NumericID),(1:n)'),'节点编号必须连续且从 1 开始。');
edges = [links.SourceID links.TargetID];
assert(all(ismember(edges(:),1:n)) && all(edges(:,1)~=edges(:,2)), '链路端点无效。');
adj = zeros(n);
adj(sub2ind([n n],edges(:,1),edges(:,2))) = 1;
adj = max(adj,adj');
assert(nnz(adj)==2*height(links) && max(conncomp(graph(adj)))==1,'链路重复或拓扑不连通。');
cache.(name) = adj;
end
