%% STN model code implementation (including objective function and solving process)
% Parameters: load_parameter (read from Excel in the upper-level code)
% Input: External electricity prices (read in the upper-level code)
% Output: Optimal solutions for variables in the STN model
% Detailed model reference: lu_Data-driven_2021: R. Lu, R. Bai, Y. Huang, Y. Li, J. Jiang, and Y. Ding, "Data-driven real-time price-based demand response for industrial facilities energy management,” Appl. Energy, vol. 283, p. 116291, Feb. 2021.
%给定该天24小时电价 Price 和工艺参数 load_parameter，求各设备逐小时用电与物料流，最小化电费成本

%% Other parameters
NOFMACHINES = size(load_parameter, 1); % Number of machines，load_parameter的每一行对应一台机器/一道工序
NOFINTERVALS = 24; % Number of time intervals
NOFPOINTS = (size(load_parameter, 2) - 1) / 2; % Number of maximum working points 每台机器可选择的工况数，由参数表列数计算得到，参数表列结构是“工况对：每个工况有一对系数列（产量系数 g_np 与能耗系数 e_np）”+末列库存上限

%% Variable setup

%工况指设备在某一小时内所处的运行模式。在每个工况下，设备有固定的能耗系数 e_np 和产量系数 g_np（见 e_np, g_np），表示“选了这个工况，该小时能耗/产量是多少”。
% Machine operating status 用 0-1 变量 I_hnp(p, n, t) 表示“第 n 台设备在第 t 小时是否选择第 p 个工况”
I_hnp = binvar(NOFPOINTS, NOFMACHINES, NOFINTERVALS, 'full');

% Energy consumption of machines 各机器逐小时能耗
E_hn = sdpvar(NOFMACHINES, NOFINTERVALS, 'full');

% Material quantity (0 time interval for initial value, set to 0, followed by values at 1-24 time intervals)  各机器的物料库存，第1列是初值，其余列为1–24小时末的库存水平。
S_hn = sdpvar(NOFMACHINES, NOFINTERVALS + 1, 'full');

%% Constraints
%% Basic Constraints (保持 STN 生产逻辑)
Constraints = [];
% 1. 唯一工况
temp = reshape(sum(I_hnp), NOFMACHINES, NOFINTERVALS);
Constraints = [Constraints, temp == ones(NOFMACHINES, NOFINTERVALS)];

% 2. 能耗计算
temp_e = reshape(sum(I_hnp .* repmat(e_np', 1, 1, 24)), NOFMACHINES, NOFINTERVALS);
Constraints = [Constraints, E_hn == temp_e];

% 3. 物料平衡与库存逻辑
Constraints = [Constraints, S_hn(:, 1) == S_0];
temp_g = reshape(sum(I_hnp .* repmat(g_np', 1, 1, 24)), NOFMACHINES, NOFINTERVALS);
Constraints = [Constraints, S_hn(1:end-1, 2:end) - S_hn(1:end-1, 1:end-1) - ...
    temp_g(1:end-1, 1:end) + temp_g(2:end, 1:end) == 0];
Constraints = [Constraints, S_hn(end, 2:end) - S_hn(end, 1:end-1) - ...
    temp_g(end, 1:end) == 0];

% 4. 库存边界
Constraints = [Constraints, 0 <= S_hn, S_hn <= repmat(S_max, 1, NOFINTERVALS + 1)];

% 5. 产量目标约束 (核心：确保 24h 结束时任务完成)
Constraints = [Constraints, S_0 + S_tar - S_hn(:, end) <= 0];

ops = sdpsettings('debug', 0, 'solver', 'GUROBI', 'verbose', 0);


