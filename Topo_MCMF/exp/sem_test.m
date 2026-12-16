addpath('D:/1/1myworkcode/Topo_opt');
% Decisive: what does adjacency(GF) actually hold after maxflow?
% Graph: 1->2 cap 3, 1->3 cap 5, 2->3 cap 4.  s=1, t=3.
S = [1 1 2]; T = [2 3 3]; W = [3 5 4];
G = digraph(S, T, W);
[mf, GF] = maxflow(G, 1, 3);
Acap = full(adjacency(G,'weighted'));
Ares = full(adjacency(GF,'weighted'));
fprintf('maxflow value = %d\n\n', mf);
fprintf('capacity matrix adjacency(G):\n'); disp(Acap);
fprintf('adjacency(GF) after maxflow:\n'); disp(Ares);
fprintf('cap - adjacency(GF):\n'); disp(Acap - Ares);
fprintf('---\n');
fprintf('If adjacency(GF) were RESIDUAL  -> expect [0 0 0;0 0 1;0 0 0]\n');
fprintf('If adjacency(GF) were FLOW      -> expect [0 3 5;0 0 3;0 0 0]\n');
fprintf('Actual matches RESIDUAL: %d\n', isequal(Ares, [0 0 0;0 0 1;0 0 0]));
fprintf('Actual matches FLOW    : %d\n', isequal(Ares, [0 3 5;0 0 3;0 0 0]));