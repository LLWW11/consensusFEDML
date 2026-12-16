% TEST_U 固定层数和模型传输时长，扫描网络利用率。
clear; clc;
settings = struct();
settings.Topology = 'Metro'; % Metro、OPEN、USNET9（或 USNET）、Germany50、TA2
settings.EpochCount = 1000;
settings.Util = (1:8) / 10; % 0.1 到 0.8，保证第六档精确匹配另外两个入口的 0.6。
settings.NumLayers = 8;
settings.ModelDuration = 200;
run_metro_sweep(settings, 'util', [mfilename('fullpath') '.m']);
