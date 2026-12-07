function dbg_gap()
rng(20261207);
n=38; L=8; w=5; util=0.6; Cloud=18;
[B0, adj, n] = gen_random_tsmlg_v3('Metro', n, L, w, 1-util);
CS = 1:n; CS(CS==Cloud)=[];
tv = gen_tsmlg_time_axis_v1(L,100); dl=tv(end)-tv(1);
total = zeros(n,n,L); cur=B0; k=0;
while ~all(cur(:)==0) && k<500
  k=k+1; bin=double(cur>=1);
  idle=UpdataIdleTime_v3(bin,tv,n,dl,L);
  total=total+double(idle>=100); cur=cur-bin;
end
R = [7 8 9 12 20 27];
for upc = [1 2 3 4 6]
  for cc = [4 6 8 37]
    o = struct('UplinkCap', upc, 'ComputeCap', cc);
    ev = solve_three_level(total, CS, R, Cloud, n, L, o);
    fprintf('uplinkCap=%d computeCap=%2d -> served=%2d  uplinks=%2d  counts=%s\n', ...
       upc, cc, ev.Served, ev.UplinkFlow, mat2str(ev.Counts));
  end
end
end
