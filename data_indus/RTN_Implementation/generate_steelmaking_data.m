%% Generate data using the RTN model for 3DR
E_primal_days = [];
output_csv_name = 'rtn_flexibility_steelmaking.csv'; 

% Initialize 31-day result container
% [Day, Hour, P_optimal, P_max, P_min]
Monthly_Flex_Data = []; 

% Build RTN Model Structure (Variables & Constraints)
% Note: main_basic_rtn defines 'E_T' (Energy consumption) and 'cons_basic_rtn' (Constraints)
% It uses 'delta' and 'NOF_INTERVAL' which are set in 'add_param_and_var' called by it.
% We need to make sure 'price' is updated inside the loop.
NOF_HEAT = 20; % 每天需要完成的冶炼炉数
disp("NOF_HEAT: " + NOF_HEAT);

% Pre-load model structure (without solving)
% Set a dummy day_index for initialization (required by add_param_and_var)
day_index = 1; 
main_basic_rtn; 

% The model uses 'price' variable in objective 'cost = E_T * price'. 
% We will update 'cost' manually in the loop.

num_days = 31;
Price_days = param.price_days; % Load price data from param structure

for day_index = 1:num_days
    disp("Processing Day " + day_index + " / " + num_days);
    
    % Update Price for the current day
    price_24h = Price_days(:, day_index);
    
    % 1. Baseline Optimization (Economic Dispatch)
    % --------------------------------------------
    % User requested to use only 24h energy for cost calculation
    cost_obj = E_T(1:24) * price_24h; 
    
    sol = optimize(cons_basic_rtn, cost_obj, ops);
    
    if sol.problem == 0
        P_opt_day = value(E_T(1:24)); % Take only first 24 hours
    else
        warning(['Solver problem on day ' num2str(day_index) ': ' sol.info]);
        P_opt_day = zeros(1, 24);
    end
    
    % Accumulate for .mat file
    E_primal_days = [E_primal_days, P_opt_day'];
    
    % 2. Physical Bounds (Feasibility Region)
    % ---------------------------------------
    P_max_day = zeros(1, 24);
    P_min_day = zeros(1, 24);
    
    % We only calculate feasibility for the first 24 hours
    for tau = 1:24
        % Maximize consumption at hour tau
        % Keep the original constraints (including production targets)
        optimize(cons_basic_rtn, -E_T(tau), ops);
        P_max_day(tau) = value(E_T(tau));
        
        % Minimize consumption at hour tau
        optimize(cons_basic_rtn, E_T(tau), ops);
        P_min_day(tau) = value(E_T(tau));
    end
    
    % Store Data: [Day, Hour, P_optimal, P_max, P_min]
    Day_Data = [repmat(day_index, 24, 1), (1:24)', P_opt_day', P_max_day', P_min_day'];
    Monthly_Flex_Data = [Monthly_Flex_Data; Day_Data];
end

%% Save Flexibility Results to CSV
Result_Table = table(Monthly_Flex_Data(:,1), Monthly_Flex_Data(:,2), ...
    Monthly_Flex_Data(:,3), Monthly_Flex_Data(:,4), Monthly_Flex_Data(:,5), ...
    'VariableNames', {'Day', 'Hour', 'P_optimal', 'P_max', 'P_min'});

% Save to parent directory (data_indus)
current_dir = fileparts(mfilename('fullpath'));
csv_path = fullfile(current_dir, '..', output_csv_name);
writetable(Result_Table, csv_path);
disp(['Flexibility results saved to: ' csv_path]);


%% Differentiate between training and testing sets

Price_days = param.price_days;

% First 21 days for training, last 10 days for CV
E_primal_days_train = E_primal_days(:, 1 : 21);
E_primal_days_cv = E_primal_days(:, 22 : end);
Price_days_train = Price_days(:, 1 : 21);
Price_days_cv = Price_days(:, 22 : end);

% Get the directory of the current script
current_dir = fileparts(mfilename('fullpath'));
parent_dir = fileparts(current_dir); % Save to the parent directory (data_set)
save_path = fullfile(parent_dir, "dataset_steelmaking.mat");

save(save_path, "E_primal_days", "E_primal_days_train", "Price_days_train", ...
    "E_primal_days_cv", "Price_days_cv");

%% 可视化 
% 确保使用当前脚本生成的 CSV 文件
csv_path = fullfile(current_dir, '..', output_csv_name); 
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
title(['Day July ', num2str(target_day), ': Steelmaking Process Flexibility Envelope']); 
legend('Location', 'best'); 
xlim([1 24]); 
if ~isempty(day_data.P_max)
    ylim([0 max(day_data.P_max) * 1.1]); 
end

hold off;
