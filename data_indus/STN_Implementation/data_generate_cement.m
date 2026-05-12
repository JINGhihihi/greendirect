%% Generate multi-day data for reverse optimization using an existing cement plant model and parameters from the literature.
% Assume internal parameters are the same for each day, but external electricity prices vary, resulting in different production schedules.

% Refer to the paper: Golmohamadi-2020-robust
% H. Golmohamadi, R. Keypour, B. Bak-Jensen, J. R. Pillai, and M. H. Khooban, “Robust Self-Scheduling of Operational Processes for Industrial Demand Response Aggregators,” IEEE Trans. Ind. Electron., vol. 67, no. 2, 2020.

% Read parameters from Excel
filename = "load_parameters_Golmo_milp.xlsx";
output_csv_name = 'stn_flexibility_cement.csv'; 
load_parameter = xlsread(filename);

% Energy consumption coefficients in MWh/h
e_np = 1e-3 * load_parameter(:, 2 : 2 : end);

% Material production coefficients in kton/h
g_np = 1e-3 * load_parameter(:, 1 : 2 : end - 1);

% Material maximum/minimum values (0), with raw materials having minimal restrictions in kton
S_max = 1e-3 * load_parameter(:, end);
S_max(end) = 4 * 48;

% Initial material values
% S_0 = 0.5 * S_max;
% S_0(end) = 0;
S_0 = zeros(size(S_max)); 
S_0(1) = 0.5 * S_max(1); 

% Material target values (variation)
S_tar = zeros(size(S_max));
S_tar(end) = 1e-3 * 250 * 23; % The bottleneck stage needs to work for 23 hours.

% Read prices 读取电价得到Price_days(24*31)，31天的逐小时电价
data_price;

%% Generate electricity usage data
% 调用 stn_model_milp一次， 构建 stn 模型
stn_model_milp;

% Initialize Loop Variables
num_days = size(Price_days, 2);
Price_Loop_Data = Price_days; % 24 x 31

% 结果矩阵初始化
Monthly_Flex_Data = []; % For CSV [Day, Hour, P_opt, P_max, P_min]
E_primal_days = [];     % For MAT [24 x 31]

%% 30-Day (or 31-Day) Outer Loop
for day = 1:num_days
    fprintf('正在辨识 Day %d / %d 的可行域... \n', day, num_days);
    
    Current_Price = Price_Loop_Data(:, day); 
    
    % --- 第一步：日经济调度 (Baseline) ---
    Z_primal = sum(E_hn) * Current_Price;
    sol = optimize(Constraints, Z_primal, ops);
    
    P_opt_day = value(sum(E_hn, 1)); 
    
    % Accumulate for .mat file (Transpose to column vector)
    E_primal_days = [E_primal_days, P_opt_day'];
    
    % --- 第二步：物理边界扫描 (基于产量目标约束) ---
    % 此时直接使用原始 Constraints (包含 S_tar 约束)，不加额外的电耗限制
    P_max_day = zeros(1, 24);
    P_min_day = zeros(1, 24);

    for tau = 1:24
        % 寻找该时刻最大物理功耗
        optimize(Constraints, -sum(E_hn(:, tau)), ops);
        P_max_day(tau) = value(sum(E_hn(:, tau)));
        
        % 寻找该时刻最小物理功耗
        optimize(Constraints, sum(E_hn(:, tau)), ops);
        P_min_day(tau) = value(sum(E_hn(:, tau)));
    end
    
    % 存储数据
    % Format: [Day, Hour, P_optimal, P_max, P_min]
    Day_Data = [repmat(day, 24, 1), (1:24)', P_opt_day', P_max_day', P_min_day'];
    Monthly_Flex_Data = [Monthly_Flex_Data; Day_Data];
end

%% Save Results (CSV)
Result_Table = table(Monthly_Flex_Data(:,1), Monthly_Flex_Data(:,2), ...
    Monthly_Flex_Data(:,3), Monthly_Flex_Data(:,4), Monthly_Flex_Data(:,5), ...
    'VariableNames', {'Day', 'Hour', 'P_optimal', 'P_max', 'P_min'});

stn_script_dir = fileparts(mfilename('fullpath'));
output_path = fullfile(stn_script_dir, '..', output_csv_name);
writetable(Result_Table, output_path);
fprintf('Results saved to: %s\n', output_path);


%% Differentiate between training and cross-validation sets 区分训练集和交叉验证集

% First 21 days for training, last 10 days for cross-validation
E_primal_days_train = E_primal_days(:, 1 : 21); %24 × 21
E_primal_days_cv = E_primal_days(:, 22 : end); %24 × 21
Price_days_train = Price_days(:, 1 : 21); %24 × 10
Price_days_cv = Price_days(:, 22 : end); %24 × 10

%% Save the data
% 将训练集和测试机的电价（输入特征）和对应的最优负荷（标签/输出）保存为 dataset_cement.mat 文件。

% Get the directory of the current script
current_dir = fileparts(mfilename('fullpath'));
parent_dir = fileparts(current_dir); % Save to the parent directory (data_set)
save_path = fullfile(parent_dir, "dataset_cement.mat");

save(save_path, "E_primal_days", "E_primal_days_train", "Price_days_train", ...
    "E_primal_days_cv", "Price_days_cv");


%% 可视化
csv_path = fullfile(current_dir, '..', 'stn_flexibility_cement.csv');
data = readtable(csv_path);

% 提取指定天的数据 (例如第24天，对应7月24日)
target_day = 24;
day_data = data(data.Day == target_day, :);
hours = day_data.Hour;

% 绘图
figure('Color', 'w');
hold on;
grid on;

% 1. 绘制物理边界 (阴影区域)
% 使用 fill 函数填充 P_min 和 P_max 之间的区域
x_fill = [hours; flipud(hours)];
y_fill = [day_data.P_min; flipud(day_data.P_max)];
fill(x_fill, y_fill, [0.8 0.9 1], 'EdgeColor', 'none', 'DisplayName', 'Feasible Region');

% 2. 绘制边界线
plot(hours, day_data.P_max, 'b--', 'LineWidth', 1.5, 'DisplayName', 'P_{max} (Physical Limit)');
plot(hours, day_data.P_min, 'r--', 'LineWidth', 1.5, 'DisplayName', 'P_{min} (Mandatory Load)');

% 3. 绘制最优调度
plot(hours, day_data.P_optimal, 'k-o', 'LineWidth', 2, 'MarkerFaceColor', 'k', 'DisplayName', 'P_{optimal} (Scheduled)');

% 美化
xlabel('Hour');
ylabel('Power (MW)');
title(['Day July ', num2str(target_day), ': Industrial Process Flexibility Envelope']);
legend('Location', 'best');
xlim([1 24]);
ylim([0 max(day_data.P_max) * 1.1]);

hold off;
