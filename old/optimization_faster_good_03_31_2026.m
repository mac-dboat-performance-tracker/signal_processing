% define a function that processes one set of data
function [loss,error] = process_data(data,stroke_count,w1,w2,w3,w4,...
    filter_order,cutoff_ratio,min_peak_height,min_peak_prominence,...
    threshold, min_peak_distance,min_peak_width,max_peak_width,make_plot)
    % extract our data arrays from the data matrix
    time_s = data(:,1);
    acc_vec = data(:,2:4);
    quat_vec = data(:,5:end);
    % because our optimization operates with data type double, filter_order
    % will be a double not an integer. we need to do the conversion before
    % passing into our butterworth filter function
    % butterworth filter for Z-acceleration
    [b, a] = butter(int16(filter_order), cutoff_ratio);
    acc_z_lp = filter(b,a,acc_vec(:,3));
    % find peaks
    [peaks, p_loc] = findpeaks(-acc_z_lp,'MinPeakProminence',...
        min_peak_prominence,'MinPeakHeight',min_peak_height,...
        'Threshold',threshold,'MinPeakDistance',min_peak_distance,...
        'MinPeakWidth',min_peak_width,'MaxPeakWidth',max_peak_width);
    peak_count = length(peaks);
    % calibrate acceleration
    acc_vec = quatrotate(quatconj(quat_vec(1,:)),acc_vec);
    % get global acceleration from calibrated local acceleration values
    acc_vec = quatrotate(quat_vec,acc_vec);
    % distance between IMU and the tip of the paddle. our pull length is
    % calculated based on the total displacement of the paddle's tip over the
    % stroke
    tip_to_imu = 1.06;
    % the starting coordinate of the paddle's tip in calibration position
    tip_coord = [tip_to_imu,0,0];
    % calibrate tip coordinate (apply the take the conjugate of the first
    % quaternion value and apply it; this works because the user is instructed
    % to hold the paddle in calibration position (tip pointing straight down)
    % when pressing the start button)
    tip_coord = quatrotate(quatconj(quat_vec(1,:)),tip_coord);
    % find the troughs for each peak
    [~, t_loc] = findpeaks(acc_z_lp);
    % initialize array for our pull lengths
    p_len = zeros(size(p_loc));
    % initialize arrays that store the time index of the start of every stroke
    % and the time index of the end of every stroke
    stroke_start = zeros(size(p_loc));
    stroke_end = zeros(size(p_loc));
    % iterate over each peak
    for i = 1:length(p_loc)
        % to find the 2 closest peaks, we take the difference between the index
        % of the peak and each trough
        p_t_loc_diff = p_loc(i) - t_loc;
        % for each peak, start with finding the trough with the lowest positive
        % value.
        % note that troughs with a positive difference are before the peak
        min_pos = min(p_t_loc_diff(p_t_loc_diff>0));
        % troughs with a negative difference are before the peak
        max_neg = max(p_t_loc_diff(p_t_loc_diff<0));
        % if there are no troughs before the first peak, subtracting the peak
        % by all the troughs will result in all negative values and min_pos 
        % will be empty
        if isempty(min_pos)
            stroke_start(i) = 1;
            % if there are no troughs before, we can't do:
            % "post_trough = pre_trough + 1". we have to manually find
            % post_trough.
            if isempty(max_neg)
                stroke_end(i) = length(time_s);
            else
                post_trough = find(p_t_loc_diff==max_neg);
                % get the time index of the post trough
                stroke_end(i) = t_loc(post_trough);
            end
        else
            % find the index of the trough before the peak
            pre_trough = find(p_t_loc_diff==min_pos);
            % the index of the trough after the peak is simple +1 of the 
            % trough before the peak
            post_trough = pre_trough + 1;
            % get the time index of the pre trough
            stroke_start(i) = t_loc(pre_trough);
            % if the index of the post trough is greater than the size of the list
            % of troughs, this means there are no troughs after the last peak
            if post_trough > length(t_loc)
                stroke_end(i) = length(time_s);
            else
                % get the time index of the post trough
                stroke_end(i) = t_loc(post_trough);
            end
        end   
        % get the time index interval between the 2 troughs
        interval = stroke_start(i):stroke_end(i);
        % get the time, acceleration and quaternion values for this interval
        acc_int = acc_vec(interval,:);
        time_int = time_s(interval,:);
        quat_int = quat_vec(interval,:);
        % calculate the velocity position with double integration (using
        % cumtrapz())
        vel_int = cumtrapz(time_int, acc_int); % assume zero initial velocity
        pos_int = cumtrapz(time_int, vel_int) + quatrotate(quat_int,tip_coord);
        % to find the pull length, we calculate the displacement between the
        % starting position and the ending position over this interval
        pos_diff = pos_int(end,:) - pos_int(1,:);
        % our pull length is the magnitude of this displacement
        p_len(i) = vecnorm(pos_diff,2);
    end
    % stroke metrics
    % mean pull length
    mean_p_len = mean(p_len);
    % variance in pull length
    var_p_len = var(p_len);
    % time between each stroke (we convolve with a difference kernel [1,-1])
    time_diff = conv(time_s(p_loc),[1,-1],"valid");
    % average time difference
    mean_time_diff = mean(time_diff);
    % variance in time difference
    var_time_diff = var(time_diff);
    % inverse of time difference average (stroke rate should be this)
    inv_mean_time_diff = 1./mean_time_diff;
    % inverse of each time difference value
    inv_time_diff = 1./time_diff;
    % average of the inverse of the time differences
    mean_inv_time_diff = mean(inv_time_diff);
    % for the losses, we will do L2 loss (square each loss term)
    % w1, w2, w3 and w4 are the weights for each loss term
    % stroke count loss
    error = stroke_count-peak_count;
    loss_stroke_count = error^2;
    if isnan(loss_stroke_count)
        loss_stroke_count = 1e8;
    end
    loss_weighted_stroke_count = w1 * loss_stroke_count;
    % harmonic and arithmetic mean difference loss
    loss_har_arith_diff = (inv_mean_time_diff-mean_inv_time_diff)^2;
    % note: maybe we don't have to square this?
    if isnan(loss_har_arith_diff)
        loss_har_arith_diff = 1e8;
    end
    loss_weighted_har_arith_diff = w2 * loss_har_arith_diff;
    % time difference between strokes variance divided by mean loss
    loss_time_diff_var = var_time_diff / mean_time_diff;
    if isnan(loss_time_diff_var)
        loss_time_diff_var = 1e8;
    end
    loss_weighted_time_diff_var = w3 * loss_time_diff_var;
    % pull length variance divided by mean loss
    loss_p_len_var = var_p_len / mean_p_len;
    if isnan(loss_p_len_var)
        loss_p_len_var = 1e8;
    end
    loss_weighted_p_len_var = w4 * loss_p_len_var;
    % calculate the loss
    loss = loss_weighted_stroke_count+ loss_weighted_har_arith_diff...
        + loss_weighted_time_diff_var + loss_weighted_p_len_var;
    % if make_plot is True, we will generate outputs and figures
    if make_plot
        % plot the filterd acceleration, detected peaks and pull length
        figure
        findpeaks(-acc_z_lp,'MinPeakProminence',min_peak_prominence)
        title('Peaks - Low Pass Filtered Flipped Z-axis Acceleration')
        hold on
        plot(p_loc,p_len,'-o')
        legend('Filtered Signal (m/s^2)', 'Detected Peaks', 'Pull Length (m)', 'Location', 'southwest')
        hold off
        % output the metric values
        mean_p_len
        var_p_len
        mean_time_diff
        var_time_diff
        inv_mean_time_diff
        mean_inv_time_diff
        peak_count
        error
    end
end

% define a function that processes all data
function [loss,error] = process_all_data(dataset,stroke_counts,w1,w2,w3,w4, ...
    filter_order,cutoff_ratio,min_peak_height,min_peak_prominence,...
    threshold,min_peak_distance,min_peak_width,max_peak_width)
    % initialize the total loss
    loss = 0;
    % intialize stroke count error array
    error = zeros(length(dataset),1);
    % we don't want our function to generate plots during the optimization
    % process
    make_plot = false;
    % iterate over each file's data and process it
    for i = 1:length(dataset)
        % get the data matrix
        data = dataset{i};
        % get ground truth stroke count
        stroke_count = stroke_counts(i);
        % call our signal processing function
        [loss_i,error(i)] = process_data(data,stroke_count,w1,w2,w3,w4,...
            filter_order,cutoff_ratio,min_peak_height,...
            min_peak_prominence,threshold,min_peak_distance,...
            min_peak_width,max_peak_width,make_plot);
        % add the loss
        loss = loss + loss_i;
    end
end

% define a function to pre-process our data
function [dataset,stroke_counts,file_names] = preprocess(data_folder)
    % get all csv files in data folder, pre_process and add to a cell array
    listing = dir([data_folder,'/*.csv']);
    % convert to table
    tbl = struct2table(listing);
    % get the file names
    file_names = tbl{:,"name"};
    % initialize a cell array for each file's data
    dataset = cell(length(file_names),1);
    % initialize an array for the stroke counts
    stroke_counts = zeros(length(file_names),1);
    % iterate over each csv file and pre-process the data
    for i = 1:length(file_names)
        % get the csv file path by combining folder name with file name
        csv_path = [data_folder, '/', file_names{i}];  
        % read the raw data
        T = readtable(csv_path);
        % separate the acceleration data
        T_acc = T(T.data_type==0,{'time_us','value_1','value_2','value_3'}); 
        T_acc = rmmissing(T_acc); % in case we have NaN values
        % separate the rotation data
        T_rot = T(T.data_type==1,{'time_us','value_1','value_2','value_3','value_4'});
        T_rot = rmmissing(T_rot); % incase we have NaN values   
        % clean and pre-process the data
        start_time_acc = T_acc{1,"time_us"};
        % note to self: T(rows,vars) extracts into another table, T{rows,vars}
        % extracts into an array/single value
        % shift by start_time_rot
        T_acc.time_us = T_acc.time_us - start_time_acc;
        T_rot.time_us = T_rot.time_us - start_time_acc;
        % Quaternion interpolation
        % filter T_acc to keep only rows within the time bounds of T_rot. this
        % ensures that there is always a quaternion value before and after the
        % acceleration time point which we want to get the interpolated value at.
        time_min = min(T_rot.time_us);
        time_max = max(T_rot.time_us);
        valid_idx = T_acc.time_us >= time_min & T_acc.time_us <= time_max;
        T_acc = T_acc(valid_idx, :);
        % discretize returns the index i such that:
        % T_rot.time_us(i) <= T_acc.time_us < T_rot.time_us(i+1)
        % this allows us to find the 2 quaternion data points just prior to and 
        % just after each acceleration data point
        lower_idx = discretize(T_acc.time_us, T_rot.time_us);
        upper_idx = lower_idx + 1;
        % extract the data values as a table
        T_lower = T_rot(lower_idx, :);
        T_upper = T_rot(upper_idx, :);
        % get the lower and upper quaternions by extracting values 1-4, and
        % normalizing it
        q_lower = quatnormalize(T_lower{:,{'value_1','value_2','value_3','value_4'}});
        q_upper = quatnormalize(T_upper{:,{'value_1','value_2','value_3','value_4'}});
        % get the interval fraction ( (t-lower)/(upper-lower) )
        int_fract = (T_acc{:,"time_us"} - T_lower{:,'time_us'}) ./ ...
            (T_upper{:,'time_us'} - T_lower{:,'time_us'});
        % find the interpolated quaternion value for each acceleration data point
        quat_vec = quatinterp(q_lower,q_upper,int_fract);
        % the reason we do this is because our sensor returns quaternion values and
        % acceleration values at different points in time. although the difference
        % is small, it is still a source for error
        % Create arrays from table
        time_s = T_acc{:,"time_us"}/1e6; % get time vector in seconds
        acc_local = T_acc{:,{'value_1','value_2','value_3'}}; % get local acceleration
        % create the data matrix
        data = zeros(length(time_s),8); % 1 for time, 3 for acc and 4 for quat
        data(:,1) = time_s;
        data(:,2:4) = acc_local;
        data(:,5:end) = quat_vec;
        % add to our cell array of data
        dataset{i} = data;
        % get ground truth stroke counts from the csv file path
        path_parsed = split(csv_path,'/');
        file_name = path_parsed{end};
        file_parsed = split(file_name,'.');
        base_name = file_parsed{1};
        base_parsed = split(base_name,'_');
        stroke_count = str2double(base_parsed{2});
        stroke_counts(i) = stroke_count;
    end
end
%% particle swarm optimization
% define the data folder
data_folder = 'official_data';
% select the weights for each loss term
w1 = 1; % stroke count loss
w2 = 0; % harmonic and arithmetic mean difference loss
w3 = 0; % time difference between strokes variance divided by mean loss
w4 = 10; % pull length variance divided by mean loss
% pre-process our data
[dataset,stroke_counts,file_names] = preprocess(data_folder);
% redefine our function so that its only parameters are the ones we want to
% optimize
fun_1 = @(x) process_all_data(dataset,stroke_counts,w1,w2,w3,w4,x(1),...
    x(2),x(3),x(4),x(5),x(6),x(7),x(8));
% bounds for our variables
lb = [1, 0.01, -Inf, 0, 0, 0, 0, 6];
ub = [15, 0.08, 5, 5, 5, 5, 5, Inf];
% optimization configurations
options = optimoptions('particleswarm','SwarmSize',50,'HybridFcn',...
    @fmincon,'PlotFcn', @pswplotbestf,'UseParallel',true);
% run the particle swarm optimization
rng default  % For reproducibility
nvars = 8;
[x,fval,exitflag,output,points] = particleswarm(fun_1,nvars,lb,ub,options)

%% test our optimal model parameters on one dataset
% select dataset
i = 5;
data = dataset{i};
stroke_count = stroke_counts(i);
file_name = file_names{i}
% we want to see outputs
make_plot = true;
% define the function as only a function of the optimized parameters
fun_2 = @(x) process_data(data,stroke_count,w1,w2,w3,w4,x(1),x(2),x(3),...
    x(4),x(5),x(6),x(7),x(8),make_plot);
% call the processing single data set function
[loss,error] = fun_2(x);
% mean abs error
mean_abs_error = mean(abs(error))
% mean square error
mean_sq_error = mean(error.^2)

%% test our optimal model parameters on all datasets
% call the processing all datasets function
[loss,error] = fun_1(x);
% mean abs error
mean_abs_error = mean(abs(error))
% mean square error
mean_sq_error = mean(error.^2)