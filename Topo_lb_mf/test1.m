% clear;clc;
% epoch_num = 1000;
% 
% TopoOption = 'Metro';
% num_layers = 8; 
% num_of_nodes = 38;% only available for random networks
% num_wave = 5;
% total_util = [0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8];
% % total_util = 0.5;
% mean_time_interval = 100;
% duration = 200;
% EdgeSet = [7 8 9 12 20 27];
% Cloud = 18;
% 
% group_num_HFLSnF_los = zeros(epoch_num,length(total_util));
% client_num_HFLSnF_los = zeros(epoch_num,length(total_util));
% max_layer_HFLSnF_los = zeros(epoch_num,length(total_util));
% 
% group_num_HFLSnF = cell(epoch_num,length(total_util));
% client_num_HFLSnF = cell(epoch_num,length(total_util));
% max_layer_HFLSnF = cell(epoch_num,length(total_util));
% 
% group_num_HFLnoSnF_los = zeros(epoch_num,length(total_util));
% client_num_HFLnoSnF_los = zeros(epoch_num,length(total_util));
% max_layer_HFLnoSnF_los = zeros(epoch_num,length(total_util));
% 
% group_num_HFLnoSnF = cell(epoch_num,length(total_util));
% client_num_HFLnoSnF = cell(epoch_num,length(total_util));
% max_layer_HFLnoSnF = cell(epoch_num,length(total_util));
% 
% group_num_HFLSnF_fix = zeros(epoch_num,length(total_util));
% client_num_HFLSnF_fix = zeros(epoch_num,length(total_util));
% max_layer_HFLSnF_fix = zeros(epoch_num,length(total_util));
% 
% group_num_FLnoSnF = zeros(epoch_num,length(total_util));
% client_num_FLnoSnF = zeros(epoch_num,length(total_util));
% max_layer_FLnoSnF = zeros(epoch_num,length(total_util));
% 
% group_num_FLSnF = zeros(epoch_num,length(total_util));
% client_num_FLSnF = zeros(epoch_num,length(total_util));
% max_layer_FLSnF = zeros(epoch_num,length(total_util));
% 
% group_num_HFLnoSnF_fix = zeros(epoch_num,length(total_util));
% client_num_HFLnoSnF_fix = zeros(epoch_num,length(total_util));
% max_layer_HFLnoSnF_fix = zeros(epoch_num,length(total_util));
% 
% agg_time_per_clients = 2;%一个模型的聚合时间约等于2s
% time_agg_FLnoSnF = zeros(epoch_num,length(total_util));
% time_agg_FLSnF = zeros(epoch_num,length(total_util));
% time_agg_HFLnoSnF_fix = zeros(epoch_num,length(total_util));
% time_agg_HFLnoSnF_los = zeros(epoch_num,length(total_util));
% time_agg_HFLSnF_fix = zeros(epoch_num,length(total_util));
% time_agg_HFLSnF_los = zeros(epoch_num,length(total_util));
% parfor j=1:length(total_util)
%     util = total_util(j);
%     tic;
%     for i = 1:epoch_num
%         disp(['epoch=',num2str(i)]);
% 
%         [group_num_HFLSnF{i,j}, client_num_HFLSnF{i,j}, max_layer_HFLSnF{i,j},  actual_c2e_map_HFLSnF{i,j}, DynEdgeSet{i,j},...
%         client_num_FLnoSnF(i,j), max_layer_FLnoSnF(i,j), c2cmap_FLnoSnF,...
%         client_num_FLSnF(i,j), max_layer_FLSnF(i,j), c2cmap_FLSnF,...
%         group_num_HFLnoSnF{i,j}, client_num_HFLnoSnF{i,j}, max_layer_HFLnoSnF{i,j}, actual_c2e_map_HFLnoSnF] = varParaHFL_TSMLG_v10(TopoOption, ...
%         num_layers, num_of_nodes, num_wave, util, EdgeSet, Cloud, mean_time_interval, duration);
% 
%         % num bof edges for each HFL-SnF Policy P1 - P4
%         group_num = group_num_HFLSnF{i,j};
%         group_num_HFLSnF_los(i,j) = group_num{1,1};
%         group_num_HFLSnF_fix(i,j) = group_num{1,3};
%         client_num = cellfun(@sum, client_num_HFLSnF{i,j});
%         client_num_HFLSnF_los(i,j) = client_num(1);
%         client_num_HFLSnF_fix(i,j) = client_num(3);
%         max_layer = max_layer_HFLSnF{i,j};
%         max_layer_HFLSnF_los(i,j) = max_layer{1,1};
%         max_layer_HFLSnF_fix(i,j) = max_layer{1,3};
% 
%         group_num_without_SnF = group_num_HFLnoSnF{i,j};
%         group_num_HFLnoSnF_fix(i,j) = group_num_without_SnF{1,1};
%         group_num_HFLnoSnF_los(i,j) = group_num_without_SnF{1,3};
%         client_num_per_group_noSnF = client_num_HFLnoSnF{i,j};
%         max_layer_noSnF = max_layer_HFLnoSnF{i,j};
%         max_layer_HFLnoSnF_los(i,j) = max_layer_noSnF{1,1};
%         max_layer_HFLnoSnF_fix(i,j) = max_layer_noSnF{1,3};
% 
%         if isempty(client_num_per_group_noSnF{1,3})
%             time_agg_HFLnoSnF_fix(i,j) = 2*group_num_HFLnoSnF_fix(i,j);
%         elseif isempty(client_num_per_group_noSnF{1,1})
%             time_agg_HFLnoSnF_los(i,j) = 2*group_num_HFLnoSnF_los(i,j);
%         else
%             time_agg_HFLnoSnF_fix(i,j) = 2*max(client_num_per_group_noSnF{1,3})+2*group_num_HFLnoSnF_fix(i,j);
%             time_agg_HFLnoSnF_los(i,j) = 2*max(client_num_per_group_noSnF{1,1})+2*group_num_HFLnoSnF_los(i,j);
%         end
% 
%         time_agg_FLnoSnF(i,j) = client_num_FLnoSnF(i,j)*2; 
%         time_agg_FLSnF(i,j) = client_num_FLSnF(i,j)*2; 
% 
%         client_num_per_group = client_num_HFLSnF{i,j};
%         if isempty(client_num_per_group{1,3})
%             time_agg_HFLSnF_fix(i,j) = 2*group_num_HFLnoSnF_fix(i,j);
%         elseif isempty(client_num_per_group{1,1})
%             time_agg_HFLSnF_los(i,j) = 2*group_num_HFLnoSnF_los(i,j);
%         else
%             time_agg_HFLSnF_fix(i,j) = 2*max(client_num_per_group{1,3})+2*group_num_HFLSnF_fix(i,j);
%             time_agg_HFLSnF_los(i,j) = 2*max(client_num_per_group{1,1})+2*group_num_HFLSnF_los(i,j);
%         end
%     end
% end
% 
% dirname = ['Result_2/',TopoOption,'_Wave',num2str(num_wave),...
%     '_Layer',num2str(num_layers),'_Cloud',num2str(Cloud),...
%     '_Edge',num2str(length(EdgeSet))];
% mkdir(dirname)
% filename = ['./',dirname,'/','Results','_epoch_',num2str(epoch_num),'.mat'];
% save(filename);

enum_HFLSnF_fix = mean(group_num_HFLSnF_fix);
cnum_HFLSnF_fix = mean(client_num_HFLSnF_fix);
mlayer_HFLSnF_fix = mean(max_layer_HFLSnF_fix);
aver_time_agg_HFLSnF_fix = mean(time_agg_HFLSnF_fix);

enum_HFLSnF_los = mean(group_num_HFLSnF_los);
cnum_HFLSnF_los = mean(client_num_HFLSnF_los);
mlayer_HFLSnF_los = mean(max_layer_HFLSnF_los);
aver_time_agg_HFLSnF_los = mean(time_agg_HFLSnF_los);

cnum_FLnoSnF = mean(client_num_FLnoSnF);
mlayer_FLnoSnF = mean(max_layer_FLnoSnF);
aver_time_agg_FLnoSnF = mean(time_agg_FLnoSnF);

cnum_FLSnF  = mean(client_num_FLSnF);
mlayer_FLSnF = mean(max_layer_FLSnF);
aver_time_agg_FLSnF = mean(time_agg_FLSnF);

enum_HFLnoSnF_los = mean(group_num_HFLnoSnF_los);
cnum_HFLnoSnF_los = mean(client_num_HFLnoSnF_los);
mlayer_HFLnoSnF_los = mean(max_layer_HFLnoSnF_los);
aver_time_agg_HFLnoSnF_los = mean(time_agg_HFLnoSnF_los);

enum_HFLnoSnF_fix = mean(group_num_HFLnoSnF_fix);
cnum_HFLnoSnF_fix = mean(client_num_HFLnoSnF_fix);
mlayer_HFLnoSnF_fix = mean(max_layer_HFLnoSnF_fix);
aver_time_agg_HFLnoSnF_fix = mean(time_agg_HFLnoSnF_fix);

time_HFLSnF_los = mlayer_HFLSnF_los*16+100;
time_HFLSnF_fix = mlayer_HFLSnF_fix*16+100;
time_FLSnF = mlayer_FLSnF*16+100;
time_FLnoSnF = mlayer_FLnoSnF*16+100;
time_HFLnoSnF_fix = mlayer_HFLnoSnF_fix*16+100;
time_HFLnoSnF_los = mlayer_HFLnoSnF_los*16+100;

toall_time_HFLSnF_los = time_HFLSnF_los + aver_time_agg_HFLSnF_los;
toall_time_HFLSnF_fix = time_HFLSnF_fix + aver_time_agg_HFLSnF_fix;
toall_time_FLSnF = time_FLSnF + aver_time_agg_FLSnF;
toall_time_FLnoSnF = time_FLnoSnF + aver_time_agg_FLnoSnF;
toall_time_HFLnoSnF_fix = time_HFLnoSnF_fix + aver_time_agg_HFLnoSnF_fix;
toall_time_HFLnoSnF_los = time_HFLnoSnF_los + aver_time_agg_HFLnoSnF_los;

figure(1)
plot(total_util, aver_time_agg_HFLSnF_fix,'-d',...
    total_util, aver_time_agg_HFLSnF_los,'-s',...
    total_util, aver_time_agg_FLSnF,'-x',...
    total_util, aver_time_agg_FLnoSnF,'-o',...
    total_util, aver_time_agg_HFLnoSnF_fix,'-hexagram',...
    total_util, aver_time_agg_HFLnoSnF_los,'-v');
title('Time of Aggregating')
xlabel('Utilization');
ylabel('Time of Aggregating ');
legend('HFLSnF-fix','HFLSnF-adapt','FLSnF','FLnoSnF','HFLnoSnF-fix','HFLnoSnF-adapt');
grid on;

figure(2)
plot(total_util, toall_time_HFLSnF_fix,'-d',...
    total_util, toall_time_HFLSnF_los,'-s',...
    total_util, toall_time_FLSnF,'-x',...
    total_util, toall_time_FLnoSnF,'-o',...
    total_util, toall_time_HFLnoSnF_fix,'-hexagram',...
    total_util, toall_time_HFLnoSnF_los,'-v');
title('total time')
xlabel('Utilization');
ylabel('total time');
legend('HFLSnF-fix','HFLSnF-adapt','FLSnF','FLnoSnF','HFLnoSnF-fix','HFLnoSnF-adapt');
grid on;
filename = ['result_U','.mat'];
save(filename);

% figure(1)
% plot(total_util, cnum_HFLSnF_fix,'-d',...
%     total_util, cnum_FLSnF,'-x',...
%     total_util, cnum_FLnoSnF,'-o',...
%     total_util, cnum_HFLnoSnF,'-v'
% xlabel('Utilization');
% ylabel('Num of Aggregated Clients');
% legend('HFL-SnF-fix','FL-SnF','FL-E2E','HFL-E2E')
% 
% figure(2)
% plot(total_util, enum_HFLSnF_fix,'-d',...
%     total_util, enum_HFLnoSnF,'-v');
% xlabel('Utilization');
% ylabel('Num of Aggregated Edges');
% legend('HFL-SnF-fix','HFL-E2E');
% 
% figure(2)
% plot(total_util, time_HFLSnF_fix,'-d',...
%     total_util, time_FLSnF,'-x',...
%     total_util, time_FLnoSnF,'-o',...
%     total_util, time_HFLnoSnF,'-v');
% xlabel('Utilization');
% ylabel('Num of Aggregated Clients');
% legend('HFL-SnF-fix','FL-SnF','FL-E2E','HFL-E2E')
% 
%
% % 
% y3 = [time_FLnoSnF;time_HFLnoSnF;time_FLSnF;time_HFLSnF_fix];
% figure(3)
% bar(total_util,y3);
% xlabel('Utilization');
% ylabel('Time');
% legend('FL-E2E','HFL-E2E','FL-SnF','HFL-SnF-fix')
%
% % 
% % 
% figure(3)
% plot(Utilization, mlayer_HFLSnF_fix,'-d',...
%     Utilization, mlayer_FLnoSnF,'-o',...
%     Utilization, mlayer_HFLnoSnF,'-v');
% xlabel('Utilization');
% ylabel('Num of Max Layers');
% legend('HFL-SnF-fix','FL-E2E','HFL-E2E')
%
% y1 = [cnum_FLnoSnF;cnum_HFLnoSnF;cnum_HFLSnF_fix];
% figure(1)
% bar(total_util,y1);
% xlabel('Utilization');
% ylabel('Num of Aggregated Clients');
% legend('FL-E2E','HFL-E2E','HFL-SnF-fix')
% 
% y2 = [enum_HFLnoSnF;enum_HFLSnF_fix];
% figure(2)
% bar(total_util,y2);
% xlabel('Utilization');
% ylabel('Num of Aggregated Edges');
% legend('HFL-E2E','HFL-SnF-fix')
% 
%
% time = [1.952 2.176 2.432 2.688 2.848 3.072];
% for i = 1:length(mlayer_HFLSnF_fix)
%     time_HFLSnF_fix(i) = mlayer_HFLSnF_fix(i)*time(i)+10;
%     time_FLnoSnF(i) = mlayer_FLnoSnF(i)*time(i)+10;
%     time_HFLnoSnF(i) = mlayer_HFLnoSnF(i)*time(i)+10;
% end
% 
% y3 = [time_FLnoSnF;time_HFLnoSnF;time_HFLSnF_fix];
% figure(3)
% bar(total_util,y3);
% xlabel('Utilization');
% ylabel('ddl');
% legend('FL-E2E','HFL-E2E','HFL-SnF-fix')
%
% ctime_HFLSnF_fix = cumsum(time_HFLSnF_fix);
% ctime_FLnoSnF = cumsum(time_FLnoSnF);
% ctime_HFLnoSnF = cumsum(time_HFLnoSnF);
% figure(4)
% plot(A, accf_HFLSnF,'-d',...
%     B, accf_FLnoSnF,'-o',...
%     C, accf_HFLnoSnF,'-v');
% xlabel('time');
% ylabel('acc');
% legend('HFL-SnF-fix','FL-E2E','HFL-E2E')
