%% basic rtn model
%通过控制任务i的开始时间Ni,t，并管理资源量R_RT(r, t)的平衡，在满足工艺约束的前提下，实现用电成本最低

%R_RT(r, t)：资源状态。表示资源 r 在时刻 t 是否可用（对于机器是空闲状态，对于物料是库存量），=1表示可用（空闲），=0表示不可用（被占用，正在生产）。
%N_IT(i, t)：任务启动变量 (二进制)。如果在时刻 t 启动任务 i，则为 1，否则为 0。
%MU_RIT(r, i, tau)：结构参数。表示任务 i 在启动后的第 θ 个时间间隔对资源 r 的产生（正值）或消耗（负值）。
%max_tau：任务执行的最大持续时间

%% read parameters & define variables
add_param_and_var;

%% The original rtn model
cons_basic_rtn = [];

%% initial resources (0) 初始化t=0时设备、物料的状态
% device resources: 1 设备初始可用
cons_basic_rtn = [cons_basic_rtn, R_RT(index_resource_device, 1) == 1];
% resource_mat_s/d resources: 0 中间物料（Heat）初始为0
%每个工序都要先加工，再转移，加工消耗mat_d，产出mat_s，转移消耗mat_s，产出mat_d，最后的 mat_d 就是我们卖给客户的产品
cons_basic_rtn = [cons_basic_rtn, R_RT(index_resource_mat_s_heat, 1) == 0]; %mat_s是加工后的物料
cons_basic_rtn = [cons_basic_rtn, R_RT(index_resource_mat_d_heat, 1) == 0]; %mat_d 是“待加工料”，它会被下一个工序消耗掉


%% resource balance (1) 资源平衡约束
% temp(r, i, t)是把N_IT(i, t)复制了NOF_RESOURCE次，表示任务i在t时刻是否启动
temp = reshape(N_IT, 1, NOF_TASK, NOF_INTERVAL);% temp: temporary variable; reshape to 3 dimensions 
temp = repmat(temp, NOF_RESOURCE, 1, 1);% repmat the first dimension for dot product
% for t <= max_tau, sum from t = 1 to time_index 累加从时刻1到t的所有任务影响
for time_index = 1 : max_tau
    temp1 = MU_RIT(:, :, 1 : time_index) .* temp(:, :, time_index : -1 : 1);% dot product
    % to prevent matrix reduction
    if time_index > 1
        temp1 = sum(temp1, 3);% sum together
    end
    temp1 = sum(temp1, 2);% sum together
    cons_basic_rtn = [cons_basic_rtn, R_RT(:, time_index + 1) == R_RT(:, time_index) + temp1];
end

% for t > max_tau, sum from t = (time_index - max_tau) to time_index 只累加最近max_tau个时间窗口内的任务影响
for time_index = (max_tau + 1) : NOF_INTERVAL
    temp1 = MU_RIT .* temp(:, :, time_index : -1 : time_index - max_tau);% dot product
    temp1 = sum(temp1, 2);temp1 = sum(temp1, 3);% sum together
    cons_basic_rtn = [cons_basic_rtn, R_RT(:, time_index + 1) == R_RT(:, time_index) + temp1];
end

%% to be added in other parts: electricity consumption (2)

%% Task execution 任务执行约束
% tasks are executed the proper number of times (3, 4, 5)
cons_basic_rtn = [cons_basic_rtn, sum(N_IT, 2) == 1];% sum the second dimension

%% Transfer time 传输时间约束
% immediate transfer (6) 立即传输
cons_basic_rtn = [cons_basic_rtn, R_RT(index_resource_mat_s_heat, :) == 0];

% waiting time limit (7) in number of time slots: NOF_PROCESS*NOF_HEAT x 1 等待时间约束：积等待时间 + 传输时间 ≤ 最大允许等待时间
temp1 = repmat(param.processing_slot(2, :), NOF_HEAT, 1);% for the transfer time
temp1 = reshape(temp1, size(index_resource_mat_d_heat'));
temp2 = repmat(param.processing_slot(3, :), NOF_HEAT, 1);% for the max waiting time
temp2 = reshape(temp2, size(index_resource_mat_d_heat'));
cons_basic_rtn = [cons_basic_rtn, sum(R_RT(index_resource_mat_d_heat, 2 : end), 2) + temp1 <= temp2];

%% Product Delivery (8) 产品交付约束
% final products by the end of the time horizon 最后一个工序对应的所有批次产品在调度结束end时刻的状态为1
cons_basic_rtn = [cons_basic_rtn, R_RT(index_resource_mat_d_heat(end - NOF_HEAT + 1 : end), end) == 1];


%% hourly electricity consumption (2) 目标函数
temp = repmat(param.nominal_power', 1, NOF_INTERVAL);% form a matrix for nonimal power
E_T = sum((1 - R_RT(index_resource_device, 2 : end)) .* temp) * delta;

%% Objective
% minimize the total energy cost
cost = E_T * price;

%% solve
ops = sdpsettings('debug',1,'solver','GUROBI', 'verbose', 0); % Set verbose to 0 to reduce clutter




