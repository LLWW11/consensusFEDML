% TEST_F 固定网络利用率和层数，扫描模型传输时长 duration。
clear; clc;
settings = struct();
settings.Topology = 'Metro'; % Metro、OPEN、USNET9（或 USNET）、Germany50、TA2
settings.EpochCount = 1000;
settings.Util = 0.6;
settings.NumLayers = 8;
settings.ModelDuration = 50:50:500;
run_metro_sweep(settings, 'duration', [mfilename('fullpath') '.m']);
