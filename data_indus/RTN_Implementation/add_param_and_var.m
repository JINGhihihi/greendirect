% This code segment pertains to the setting of parameters and the definition of variables for the RTN model. It includes setting various parameters and variables within the model, as well as defining resource consumption and task start times.
% 
% In this code snippet, the parameters of the RTN model are first set, including the time interval, the number of hours data is used for, and the price. The original parameters are then loaded, and based on these parameters, information such as the number of tasks and resources is set. Subsequently, the resource consumption change matrix μ is defined, representing the consumption and restoration of resources during task execution.
% 
% Finally, variables within the model are defined. Among them, RT represents the values of resources at different time points, and NIT indicates whether task i starts execution at time point t.
% 
% This code segment lays the foundation for modeling the RTN model, defining the necessary parameters and variables within the model, and providing a basis for subsequent model solving and optimization.

%% Parameters of the RTN model
yalmip("clear"); % clear the YALMIP model without wiping command window progress
% Binding time interval, hour - 5 min = 5/60 hour
delta = 60 / 60; %时间步长1h
NOFHOUR = 31; %调度总时长31h
% We use 31 hours of data instead of 24 hours because production in an iron plant is uninterrupted,
% and follows a specific sequence. For example, after task 1 is completed, task 2 may take 4 hours to complete the batch.
% Therefore, to complete production tasks within 24 hours, task 1 needs to be completed by 19:00, which would prevent nighttime production.
% In reality, production in an iron plant spans across days, so task 1 should be allowed to run at hour 24. A method that minimally changes the code framework
% is to extend the day to 31 hours, and then consider production from hours 25-31 as part of hours 1-6. This is the approach we have adopted.
NOF_INTERVAL = NOFHOUR / delta; %时间总步数31

% Load the original parameters 各工序的加工时间、转移时间以及最大等待时间
load("param_zhang_2017.mat");

% Energy price of day_index
temp = param.price_days(:, day_index); % 取出day_index天的电价
price = [temp; temp(1 : NOFHOUR-24)]; %将这 24 小时电价与当天的前 7 小时电价拼接起来，用了当天的前7小时电价来代表次日的前7小时电价

% Number of processes 工序数
NOF_PROCESS = length(param.nominal_power);

% Processing time slots 将加工时间转化为离散时间步长
param.processing_slot = ceil(param.processing_time / delta / 60);

% Maximum waiting time of final product: NOF_INTERVAL (relaxed) 将最后一个工序的最大等待时间设置为整个调度周期长度，因为最终产品生产出来后，可以在成品库里存放任意长时间（直到调度结束）
param.processing_slot(end) = NOF_INTERVAL;

%% Number/index of tasks (processing, transfer) for each heat 对每道工序，每炉钢水都都包括加工和转移两个任务，排列方式[Process 1, Heat 1, Processing][Process 1, Heat 1, Transfer][Process 1, Heat 2, Processing]...[Process 2, Heat 1, Processing]...
NOF_TASK = NOF_PROCESS * (NOF_HEAT * 2);
index_task_processing = 1 : (NOF_HEAT * 2) : NOF_TASK; %每个工序process第一炉Heat1的加工任务索引
index_task_transfer = 2 : (NOF_HEAT * 2) : NOF_TASK; %每个工序第一炉的转移任务索引

%% Number/index of resources (device, mat_s, mat_d)
% - [Process 1, Device ] (工序1的设备)
%- [Process 1, Heat 1, mat_s ]（每一炉都会有加工后物料
%- [Process 1, Heat 1, mat_d ] 和转移完待加工物料）
%- [Process 1, Heat 2, mat_s ]
%- [Process 1, Heat 2, mat_d ]
%- ...
%- [Process 2, Device ]
%- ...
NOF_RESOURCE = NOF_PROCESS * (1 + NOF_HEAT * 2); % 总资源数 : 工序数 × (1 + 炉数 × 2)
index_resource_device = 1 : (1 + NOF_HEAT * 2) : NOF_RESOURCE; % 每个工序的 设备资源 索引
index_resource_mat_s = 2 : (1 + NOF_HEAT * 2) : NOF_RESOURCE; % Index of the first heat 每个工序 第一炉的中间产物 索引
index_resource_mat_d = 3 : (1 + NOF_HEAT * 2) : NOF_RESOURCE; % Index of the first heat 每个工序 第一炉的待加工物料 索引

% Index of resource_mat_s_heat 所有工序、所有炉次的中间产物索引
temp = 1 : NOF_RESOURCE - 1;
for process_index = 1 : NOF_PROCESS
    % Reduce the device indices
    temp(index_resource_device(process_index)) = 2; % 2 is the first index for mat_s
    % Reduce the mat_d indices
    for heat_index = 1 : NOF_HEAT
        temp(index_resource_mat_d(process_index) + (heat_index - 1) * 2) = 2;
    end
end
% Reduce the redundant elements
index_resource_mat_s_heat = unique(temp);

% Index of resource_mat_d_heat 所有工序、所有炉次的待加工物料索引
temp = 1 : NOF_RESOURCE;
for process_index = 1 : NOF_PROCESS
    % Reduce the device indices
    temp(index_resource_device(process_index)) = 3; % 3 is the first index for mat_d
    % Reduce the mat_s indices
    for heat_index = 1 : NOF_HEAT
        temp(index_resource_mat_s(process_index) + (heat_index - 1) * 2) = 3;
    end
end
% Reduce the redundant elements
index_resource_mat_d_heat = unique(temp);

%% mu(r, i, theta): Change of resource r by task i after theta time slots
% Largest duration of the tasks
max_tau = max(param.processing_slot(1, :));

% Initialize the mu matrix 任务 i 在启动后的第 tau 个时间间隔对资源 r 的产生（正值）或消耗（负值）
MU_RIT = zeros(NOF_RESOURCE, NOF_TASK, 1 + max_tau);

% 循环遍历每个工序和每个炉次，定义加工任务和转移任务对资源的影响
for process_index = 1 : NOF_PROCESS
    for heat_index = 1 : NOF_HEAT
        %% A.Processing task 加工任务
        % 1.设备资源
        % 任务启动瞬间 ( theta=1 )，设备资源减少 1，MU_RIT(..., 1) = -1
        MU_RIT(index_resource_device(process_index), ...
            index_task_processing(process_index) + (heat_index - 1) * 2, 1) = -1;
        % 任务完成时 ( theta=1+processing_slot )，设备资源增加 1，MU_RIT(..., 1 + tau) = 1
        MU_RIT(index_resource_device(process_index), ...
            index_task_processing(process_index) + (heat_index - 1) * 2, ...
            1 + param.processing_slot(1, process_index)) = 1; % Tau slots after t
        
        % 2.转移后待加工物料
        % 任务启动瞬间 ( theta=1 )，消耗上一道工序的待加工物料 ( mat_d )，MU_RIT(..., 1) = -1
        if process_index > 1 % 第一道工序不扣除原材料，默认无限原材料
            MU_RIT(index_resource_mat_d(process_index - 1) + (heat_index - 1) * 2, ...
                index_task_processing(process_index) + (heat_index - 1) * 2, 1) = -1;
        end
        % 3.加工后物料
        % 任务完成时 ( theta=1+processing_slot )，产出本工序的中间产物 ( mat_s )，MU_RIT(..., 1 + tau) = 1
        MU_RIT(index_resource_mat_s(process_index) + (heat_index - 1) * 2, ...
            index_task_processing(process_index) + (heat_index - 1) * 2, ...
            1 + param.processing_slot(1, process_index)) = 1;
        
        %% B.Transfer task 转移任务
        % 转移任务启动瞬间 ( theta=1 )，消耗刚生产出来的中间产物 ( mat_s ),MU_RIT(..., 1) = -1
        MU_RIT(index_resource_mat_s(process_index) + (heat_index - 1) * 2, ...
            index_task_transfer(process_index) + (heat_index - 1) * 2, 1) = -1;
        
        % 转移完成时 ( theta=1+transfer_slot )，产出下一道工序所需的待加工物料 ( mat_d ),MU_RIT(..., 1 + param.processing_slot(2, ...)) = 1
        MU_RIT(index_resource_mat_d(process_index) + (heat_index - 1) * 2, ...
            index_task_transfer(process_index) + (heat_index - 1) * 2, ...
            1 + param.processing_slot(2, process_index)) = 1;
    end
end

%% Variables

% Value of resource i at time t
R_RT = binvar(NOF_RESOURCE, NOF_INTERVAL + 1, 'full');

% Starting time flag of task i: 1 for starting at t
N_IT = binvar(NOF_TASK, NOF_INTERVAL, 'full');
