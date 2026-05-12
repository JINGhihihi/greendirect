%% RTN Demo for Day July 24
% This script runs the RTN model for a specific day (July 24) and visualizes the results
% following the style of stn_demo.m.

clc; clear; close all;

%% 1. Settings
day_index = 23; % July 24 corresponds to the 23rd day in the dataset (assuming July 2 start or similar indexing)
NOF_HEAT = 20;  % Set production target (number of heats)

%% 2. Run Optimization
% Calling the main RTN script. This will load parameters, define variables, and solve the MILP.
% Variables like 'result', 'param', 'index_resource_device', etc. will be available in the workspace.
disp('Running RTN Optimization...');
main_basic_rtn;
disp('Optimization Completed.');

%% 3. Process Results for Visualization

% 3.1 Extract Resource States for Devices
% R_RT dimensions: [NOF_RESOURCE, NOF_INTERVAL + 1]
% We take columns 2:end because column 1 is the initial state (t=0).
% index_resource_device contains the indices for the device resources.
R_device_val = result.R_RT(index_resource_device, 2:end); % Size: [NOF_PROCESS, 31]

% 3.2 Calculate Power Consumption per Device
% Identify if nominal_power is row or column and align it to [NOF_PROCESS, 1]
P_rated = param.nominal_power;
if size(P_rated, 2) > 1
    P_rated = P_rated'; % Ensure column vector [N, 1]
end

% Calculate power: (1 - R) * P_rated
% R=1 means idle (0 power), R=0 means working (P_rated power)
% We replicate P_rated to match the time dimension
P_val_31h = (1 - R_device_val) .* repmat(P_rated, 1, NOF_INTERVAL);

% 3.3 Handle Time Wrap-around (31 hours -> 24 hours)
% The RTN model uses a 31-hour horizon where hours 25-31 correspond to hours 1-7 of the next day.
% We add the consumption of hours 25-31 back to hours 1-7 for the daily profile.
P_val_24h = P_val_31h(:, 1:24);
P_val_24h(:, 1:7) = P_val_24h(:, 1:7) + P_val_31h(:, 25:31);

% 3.4 Get Price Data (for the specific day)
Price_24h = param.price_days(:, day_index);

%% 4. Plotting (Style inspired by stn_demo.m)

% Figure setup
figureUnits = 'centimeters';
figureWidth = 20;
figureHeight = figureWidth * 1.6 / 4;
set(gcf, 'Units', figureUnits, 'Position', [10 10 figureWidth figureHeight]);

% 4.1 Plot Stacked Bar Chart (Left Axis) - Energy Consumption
% Transpose P_val_24h to [24, NOF_PROCESS] for bar function
bar_handle = bar(P_val_24h', 0.4, 'stacked');
hold on;

y1 = ylabel('Energy Consumption (MW)', 'FontSize', 13.5, 'FontName', 'Times New Roman', 'FontWeight', 'bold');
x1 = xlabel('Hour', 'FontSize', 13.5, 'FontName', 'Times New Roman', 'FontWeight', 'bold');

% 4.2 Plot Price (Right Axis)
yyaxis right
% Note: Assuming Price is in $/MWh. Adjust scaling if necessary.
plot(1:24, Price_24h, "-.g", 'linewidth', 2);
ax = gca;
ax.YColor = 'black';
y2 = ylabel('Electricity Price ($/MWh)', 'FontSize', 13.5, 'FontName', 'Times New Roman', 'FontWeight', 'bold');

% 4.3 Formatting
xlim([0.5, 24.5]);
xticks(1:24);
xticklabels(string(1:24));
ax.FontSize = 13.5;
ax.FontName = 'Times New Roman';
grid on;

% 4.4 Legend
process_names = {'EAF', 'AOD', 'LF', 'CC'};

% Combine for legend
legend([bar_handle, ax.Children(1)], ... % ax.Children(1) should be the plot line
    [process_names, {'Price'}], ...
    'fontsize', 13.5, ...
    'Location', 'EastOutside', ...
    'Orientation', 'vertical', ...
    'FontName', 'Times New Roman');

title(['Typical load RTN (steelmaking)'], 'FontSize', 14, 'FontName', 'Times New Roman');
% saveas(gcf, 'rtn_schedule_july24.png');
exportgraphics(gcf, 'Typical_load_RTN (steelmaking).pdf', 'ContentType', 'vector');
