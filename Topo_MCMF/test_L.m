% TEST_L 固定网络利用率和模型传输时长，扫描时空图层数。
clear; clc;
settings = struct();
settings.Topology = 'Metro'; % Metro、OPEN、USNET9（或 USNET）、Germany50、TA2
settings.EpochCount = 1000;
settings.Util = 0.6;
settings.NumLayers = 3:1:10;
settings.ModelDuration = 200;
run_metro_sweep(settings, 'num_layers', [mfilename('fullpath') '.m']);
