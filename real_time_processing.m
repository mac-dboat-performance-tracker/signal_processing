% define function to generate metrics and plots for the current signal
function [acc_z_lp,peaks, p_loc,peak_count,p_len,time_diff,...
    inv_time_diff,mean_p_len,mean_time_diff,inv_mean_time_diff,...
    mean_inv_time_diff] = ...
    process_signal(signal,b,a,min_peak_height,min_peak_prominence,...
    threshold,min_peak_distance,min_peak_width,max_peak_width)
    % note: we need signal to be a [n,8] matrix, where n are the signal
    % samples, and the 8 colummns are for: time (1), x, y and z local
    % acceleration (3), x, y and z global acceleration (3), and w, i, j and
    % k quaternions (4)
    time_s = signal(:,1);
    acc_local = signal(:,2:4);
    acc_global = signal(:,5:7);
    quat_vec = signal(:,8:end);

    acc_z_lp = filter(b,a,acc_local(:,3));
    % find peaks
    [peaks, p_loc] = findpeaks(-acc_z_lp,'MinPeakProminence',...
        min_peak_prominence,'MinPeakHeight',min_peak_height,...
        'Threshold',threshold,'MinPeakDistance',min_peak_distance,...
        'MinPeakWidth',min_peak_width,'MaxPeakWidth',max_peak_width);
    
    % distance between IMU and the tip of the paddle. our pull length is
    % calculated based on the total displacement of the paddle's tip over the
    % stroke
    tip_to_imu = 1.06;
    % the starting coordinate of the paddle's tip in calibration position
    tip_coord = [tip_to_imu,0,0];
    % calibrate tip coordinate (apply the conjugate of the first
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
        acc_int = acc_global(interval,:);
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
    % stroke count
    peak_count = length(peaks);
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
end

% define a function to pre-process our data
function signal = preprocess_signal(acc,rot,start_time,start_rot)
    % remove any rows that have missing data
    acc = rmmissing(acc);
    rot = rmmissing(rot);
    % we want the first value to be a quaternion value, so we can do
    % proper interpolation at the time of the first acceleration value
    if ~isempty(start_rot)
        % append the previous latest set of quaternion values
        rot = [start_rot;rot];
    end
    % shift by start_time_rot so time starts at 0 for acceleration matrix
    acc(:,1) = acc(:,1) - start_time;
    rot(:,1) = rot(:,1) - start_time;
    % discretize returns the index i such that:
    % T_rot.time_us(i) <= T_acc.time_us < T_rot.time_us(i+1)
    % this allows us to find the 2 quaternion data points just prior to and 
    % just after each acceleration data point
    lower_idx = discretize(acc(:,1), rot(:,1));
    % if start_rot is empty, this menas this signal section is the first.
    % if this is the case, we remove the acceleration values that start
    % before the first quaternion value
    valid = ~isnan(lower_idx);
    acc = acc(valid, :);
    lower_idx = lower_idx(valid);
    upper_idx = lower_idx + 1;
    % get the lower and upper rotation matrices
    rot_lower = rot(lower_idx,:);
    rot_upper = rot(upper_idx,:);
    % get the lower and upper quaternions by extracting columns 2-5, and
    % normalizing it
    q_lower = quatnormalize(rot_lower(:,2:5));
    q_upper = quatnormalize(rot_upper(:,2:5));
    % get the interval fraction ( (t-lower)/(upper-lower) )
    int_fract = (acc(:,1) - rot_lower(:,1)) ./ ...
    (rot_upper(:,1) - rot_lower(:,1));
    % find the interpolated quaternion value for each acceleration data point
    quat_vec = quatinterp(q_lower,q_upper,int_fract);
    % calibrate acceleration
    acc_global = quatrotate(quatconj(quat_vec(1,:)),acc(:,2:4));
    % get global acceleration from calibrated local acceleration values
    acc_global = quatrotate(quat_vec,acc_global);
    % Create our signal matrix
    signal = zeros(size(acc,1),11);
    signal(:,1) = acc(:,1)/1e6; % get time vector in seconds
    signal(:,2:4) = acc(:,2:4); % get local acceleration
    signal(:,5:7) = acc_global; % get global acceleration
    signal(:,8:11) = quat_vec; % get interpolated quaternion values
end
%%
% load our trained parameters
parameters = load('parameters.mat');
x = parameters.x;
% assign the model parameters to the corresponding variables
filter_order = x(1);
cutoff_ratio = x(2);
min_peak_height = x(3);
min_peak_prominence = x(4);
threshold = x(5);
min_peak_distance = x(6);
min_peak_width = x(7);
max_peak_width = x(8);

% define our Butterworth low pass filter
% because our optimization operates with data type double, filter_order
% will be a double not an integer. we need to do the conversion before
% passing into our butterworth filter function
% butterworth filter for Z-acceleration
[b, a] = butter(int16(filter_order), cutoff_ratio);

% define a function for pre-processing the current signal
csv_path = 'official_data/fast_15.csv';
% read the raw data
T = readtable(csv_path);
% separate the acceleration data
acc = T{T.data_type==0,{'time_us','value_1','value_2','value_3'}}; 
% separate the rotation data
rot = T{T.data_type==1,{'time_us','value_1','value_2','value_3','value_4'}};
% get the first acceleration time value
start_time = acc(1,1);
% initialize an empty matrix for our signal
signal = [];
% get the first quaternion value
start_rot = rot(1,:);
% initialize our figure
figure
hold on;
% block size determines how many signal points to process per iteration
block_size = 20;
% max_idx prevents us from accessing points outside our signal index if the
% number of new signal samples is less than block_size
max_idx = size(rot,1);
for i = 1:floor(size(acc,1)/block_size)
    % Define the start and end times for the current block
    start_idx = (i-1)*block_size + 1;
    end_idx = min(i*block_size,max_idx); % min() prevents out of bound indexing
    block_start = rot(start_idx, 1);
    block_end   = rot(end_idx, 1);
    % Create the logical mask for the acc array
    rot_idx = (rot(:,1) >= block_start) & (rot(:,1) <= block_end);
    acc_idx = (acc(:,1) >= block_start) & (acc(:,1) <= block_end);
    % note: it is important that the time stamp of the last quaternion
    % value is after the last acceleration value to allow for proper
    % quaternion interpolation at the last acceleration time stamp
    % pre-process our data
    rot_interval = rot(rot_idx,:);
    acc_interval = acc(acc_idx,:);
    signal_i = preprocess_signal(acc_interval,rot_interval,start_time,start_rot);
    % the last quaternion value is now the starting quaternion value for
    % the next signal part
    start_rot = rot_interval(end,:);
    % append our new signal parts to our whole signal matrix
    signal = [signal; signal_i];
    % process our new signal
    [acc_z_lp,peaks, p_loc,peak_count,p_len,time_diff,inv_time_diff,...
        mean_p_len,mean_time_diff,inv_mean_time_diff,mean_inv_time_diff] = ...
        process_signal(signal,b,a,min_peak_height,min_peak_prominence,...
        threshold,min_peak_distance,min_peak_width,max_peak_width);
    % update our plot
    cla; 
    hold on;
    % plot the filtered signal
    plot(-acc_z_lp, 'Color', [0 0.447 0.741]);
    % plot the detected peaks
    plot(p_loc, peaks, 'v', 'Color', [0 0.447 0.741],...
        'MarkerFaceColor', [0 0.447 0.741]);
    % plot the pull length
    plot(p_loc, p_len, '-o', 'Color', [0.7 0.4 0.9]);
    % plot the stroke rate
    plot(p_loc(2:end), inv_time_diff, '-o', 'Color', [1.0,0.55,0.0]);
    title('Peaks - Low Pass Filtered Flipped Z-axis Acceleration')
    legend('Filtered Signal (m/s^2)', 'Detected Peaks',...
        'Pull Length (m)', 'Stroke Rate (strokes/s)', 'Location', 'southwest')
    % define the string for our text box
    metrics_str = sprintf('Stroke Count: %d\nMean Pull Length: %.2f\nMean Stroke Rate: %.2f',...
        peak_count, mean_p_len, inv_mean_time_diff);
    % draw the text box with stroke count, pull length and stroke rate
    % metrics
    text(0.28, 0.13, metrics_str, 'Units', 'normalized', ...
        'VerticalAlignment', 'top', 'HorizontalAlignment', 'left', ...
        'BackgroundColor', 'white', 'EdgeColor', 'black', ...
        'FontWeight', 'bold', 'FontSize', 9, 'Margin', 5);
    drawnow;
end

