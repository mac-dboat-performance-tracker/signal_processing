% read the raw data
T = readtable('fast_15.csv');
% separate the acceleration data
T_acc = T(T.data_type==0,{'time_us','value_1','value_2','value_3'}); 
T_acc = rmmissing(T_acc); % in case we have NaN values
% separate the rotation data
T_rot = T(T.data_type==1,{'time_us','value_1','value_2','value_3','value_4'});
T_rot = rmmissing(T_rot); % incase we have NaN values

%% clean and pre-process the data
start_time_acc = T_acc{1,"time_us"};
start_time_rot = T_rot{1,"time_us"};
% note to self: T(rows,vars) extracts into another table, T{rows,vars}
% extracts into an array/single value

% shift by start_time_rot
T_acc.time_us = T_acc.time_us - start_time_acc;
T_rot.time_us = T_rot.time_us - start_time_acc;

%% Quaternion interpolation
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
%% Create arrays from table
time_s = T_acc{:,"time_us"}/1e6; % get time vector in seconds
acc_local = T_acc{:,{'value_1','value_2','value_3'}}; % get local acceleration

%% find peaks
vec_acc = acc_local;
% butterworth filter for Z-acceleration
fs = 50; % what if data doesn't come at regular time intervals?
fc = 1.25; % how do we choose a good cutoff frequency if we don't know how fast user paddles?
order = 5;
[b, a] = butter(order, fc/(fs/2));

% our testing shows that butteworth filter produces better results than the
% FIR filter.

% we also varied the cutoff frequency and we found that a cutoff of 1Hz for
% a sampling rate of 50Hz gives the best results. However, we must consider
% how this will change depending on how fast or slow the user paddles. A 
% potential solutions for this challenge is adaptive filtering. 

% in addtion, we test different values for the filter order to determine
% the minimum filter order that will still give us accurate results. we
% want to make sure the delays are still acceptable for real-time
% processing.

% figure
% freqz(b,a)

acc_z_lp = filter(b,a,vec_acc(:,3));

% Flipped Z-acceleration'
% threshold for how much a local maximum has to standout to be considered a
% peak
min_peak_prominence = 4;
% note: value of 5 misses the slower paddles (lower peaks)
% note: value of 3 catches the slower paddles but also included noise (2
% additional samples)
% value of 4 is perfect (for "slow_fast_slow_fast_5each" example)
% value of 4 is also good for "fast_slow_fast_slow_10each" example

[peaks, p_loc] = findpeaks(-acc_z_lp,'MinPeakProminence',min_peak_prominence);
peak_count = length(peaks)

% note: the reason why we flip (multiply the z acc values by -1) is because
% of how our IMU is positioned on the paddle. When the paddler rows (pull
% the paddle towards them), the IMU moves in the negative z-axis direction
%% Calibrate the values
% calibrate acceleration
acc_vec = quatrotate(quatconj(quat_vec(1,:)),acc_local);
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
%% Find the 2 closest troughs to each peak and calculate pull length
% to find the pull length of each stroke, we want to do a double integral
% on the acceleration values over the time range of the stroke (assuming
% starting velocity is zero). However, we don't know when the stroke starts
% and when it ends. Through empirical experimentation, we find that using
% the time interval between the closest trough prior to the peak and the 
% closest trough after the peak, the double integral results in relatively 
% accurate position values over time.

% find the troughs for each peak
[troughs, t_loc] = findpeaks(acc_z_lp);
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
    % if there are no troughs before the first peak, subtracting the peak
    % by all the troughs will result in all negative values and min_pos 
    % will be empty
    if isempty(min_pos)
        stroke_start(i) = 1;
    else
        % find the index of the trough before the peak
        pre_trough = find(p_t_loc_diff==min_pos);
        % get the time index of the pre trough
        stroke_start(i) = t_loc(pre_trough);
    end
    % the index of the trough after the peak is simple +1 of the trough
    % before the peak
    post_trough = pre_trough + 1;
    % if the index of the post trough is greater than the size of the list
    % of troughs, this means there are no troughs after the last peak
    if post_trough > length(t_loc)
        stroke_end(i) = length(time_s);
    else
        % get the time index of the post trough
        stroke_end(i) = t_loc(post_trough);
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

% plot the filterd acceleration, detected peaks and pull length
figure
findpeaks(-acc_z_lp,'MinPeakProminence',min_peak_prominence)
title('Peaks - Low Pass Filtered Flipped Z-axis Acceleration')
hold on
plot(p_loc,p_len,'-o')
legend('Filtered Signal (m/s^2)', 'Detected Peaks', 'Pull Length (m)', 'Location', 'northeast')
hold off

%% stroke metrics
% mean pull length
mean_p_len = mean(p_len)
% time between each stroke (we convolve with a difference kernel [1,-1])
time_diff = conv(time_s(p_loc),[1,-1],"valid");
% average time difference
mean_time_diff = mean(time_diff)

% % find the time index of the start of the first stroke and end of the last
% % stroke
% first_stroke_start = stroke_start(1);
% last_stroke_end = stroke_end(end);
% % find the total time
% total_time = time_s(last_stroke_end) - time_s(first_stroke_start)
% % stroke rate
% stroke_rate = peak_count / total_time

% inverse of time difference average (stroke rate should be this)
inv_mean_time_diff = 1/mean_time_diff
% inverse of each time difference value
inv_time_diff = 1./time_diff;
% average of the inverse of the time differences
mean_inv_time_diff = mean(inv_time_diff)