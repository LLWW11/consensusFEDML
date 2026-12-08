function dbg_level1()
rng(20261207);
n=38; L=8; w=5; util=0.6;
[B0, adj, n] = gen_random_tsmlg_v3('Metro', n, L, w, 1-util);
tv = gen_tsmlg_time_axis_v1(L, 100); dl = tv(end)-tv(1);
total = zeros(n,n,L); cur = B0; k=0;
while ~all(cur(:)==0) && k<500
  k=k+1; bin=double(cur>=1);
  idle = UpdataIdleTime_v3(bin, tv, n, dl, L);
  total = total + double(idle>=100); cur = cur - bin;
end
G = te_graph(total, n, L, 10, 3, 1000);
R = [7 8 9 12 20 27];
up = solve_level1(G, R, 18, n, L, n*L+1, n*L+2, 2, 1e5, 6);
fprintf('R=%s\n', mat2str(R));
fprintf('Relay=%s\n', mat2str(up.Relay));
fprintf('Slot=%s\n', mat2str(up.Slot));
fprintf('Fval=%d\n', up.Fval);
tok = up.Flow; fprintf('tok sum=%d max=%d\n', sum(tok), max(tok));
for kk=1:numel(R)
  s = R(kk); g = tok; path=s;
  for it=1:40
    nx=0;
    for e=find(g>0)'
      if G.From(e)==s, nx=G.To(e); g(e)=g(e)-1; break; end
    end
    if nx==0, break; end
    s=nx; path(end+1)=nx;
  end
  fprintf('  R=%d path=%s\n', R(kk), mat2str(path));
end
end
