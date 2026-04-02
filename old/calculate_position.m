% read the raw data
T = readtable('moderate_5_strokes.csv');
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
% 1. Filter T_acc to keep only rows within the time bounds of T_rot
% This handles your requirement to remove rows higher or lower than all values in T_rot
timeMin = min(T_rot.time_us);
timeMax = max(T_rot.time_us);

validIdx = T_acc.time_us >= timeMin & T_acc.time_us <= timeMax;
T_acc_filtered = T_acc(validIdx, :);

% 2. Find the "Lower" neighbor index
% discretize returns the index 'i' such that T_rot.time_us(i) <= T_acc_filtered.time_us < T_rot.time_us(i+1)
lowerIdx = discretize(T_acc_filtered.time_us, T_rot.time_us);

% 3. Define the "Upper" neighbor index
% Since we filtered the bounds, upperIdx is simply lowerIdx + 1
upperIdx = lowerIdx + 1;

% 4. (Optional) Extract the actual rows if you want to align them into a single table
T_lower = T_rot(lowerIdx, :);
T_upper = T_rot(upperIdx, :);

% get lower and upper quaternions
q_lower = quatnormalize(T_lower{:,{'value_1','value_2','value_3','value_4'}});
q_upper = quatnormalize(T_upper{:,{'value_1','value_2','value_3','value_4'}});
% get the interval fraction
int_fract = (T_acc_filtered{:,"time_us"} - T_lower{:,'time_us'}) ./ ...
    (T_upper{:,'time_us'} - T_lower{:,'time_us'});

% Combine everything into one aligned table
quat_vec = quatinterp(q_lower,q_upper,int_fract);

%% Get position
time_s = T_acc_filtered{:,"time_us"}/1e6; % get time vector in seconds
acc_local = T_acc_filtered{:,{'value_1','value_2','value_3'}}; % get local acceleration
acc_vec = quatrotate(quatconj(quat_vec),acc_local); % get global acceleration

% int_kernel = 1/2*[1;1]; % create integration kernel
% diff_kernel = [1;-1]; % create differentiation kernel
% 
% % get the time difference between each sample
% time_diff = conv(time_s,diff_kernel,'valid');
% 
% % calculate the velocity vector
% acc_int = conv2(acc_vec,int_kernel,'valid');
% vel_change = acc_int.*time_diff;
% vel_vec = cumsum(vel_change,1);
% 
% % calculate the position vector
% vel_int = conv2(vel_vec,int_kernel,'valid');
% pos_change = vel_int.*time_diff(2:end);
% pos_vec = cumsum(pos_change,1);

vel_vec = cumtrapz(time_s, acc_vec);
pos_vec = cumtrapz(time_s, vel_vec);

%% Animation logic for pos_vec
figure;
grid on;
hold on;
xlabel('X Position');
ylabel('Y Position');
zlabel('Z Position');
title('Animated 3D Trajectory');

% Set axis limits based on data range to prevent "jumping" during animation
% axis([min(pos_vec(:,1)) max(pos_vec(:,1)) ...
%       min(pos_vec(:,2)) max(pos_vec(:,2)) ...
%       min(pos_vec(:,3)) max(pos_vec(:,3))]);
axis([-5 5 -5 5 -5 5]);
view(3); % Set to 3D view

% Create a handle for the animated line
h = animatedline('Color', 'b', 'LineWidth', 1.5);
% Create a marker for the "current" position
head = plot3(pos_vec(1,1), pos_vec(1,2), pos_vec(1,3), 'ro', 'MarkerFaceColor', 'r');

for k = 1:length(pos_vec)
    % Add point to the trail
    addpoints(h, pos_vec(k,1), pos_vec(k,2), pos_vec(k,3));
    
    % Update the "head" marker position
    set(head, 'XData', pos_vec(k,1), 'YData', pos_vec(k,2), 'ZData', pos_vec(k,3));
    
    % Force MATLAB to render the frame
    drawnow 
    % Small pause to control playback speed (adjust as needed)
    % pause(0.01) 
end

%% find peaks
% note: in this code, the acceleration values used to calculate peaks are
% GLOBAL instead of local acceleration (like in stroke_count_new.m)
vec_acc = acc_vec;
% butterworth filter for Z-acceleration
fs = 50; % what if data doesn't come at regular time intervals?
fc = 1; % how do we choose a good cutoff frequency if we don't know how fast user paddles?
order = 3;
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
% figure
% findpeaks(acc_z_lp)
% title('Peaks - Low Pass Filtered Z-axis Acceleration')
% 
% [pks, loc] = findpeaks(acc_z_lp);
% peak_count = length(pks)

% Flipped Z-acceleration'
% threshold for how much a local maximum has to standout to be considered a
% peak
min_peak_prominence = 4;
% note: value of 5 misses the slower paddles (lower peaks)
% note: value of 3 catches the slower paddles but also included noise (2
% additional samples)
% value of 4 is perfect (for "slow_fast_slow_fast_5each" example)
% value of 4 is also good for "fast_slow_fast_slow_10each" example

figure
% subplot(2,1,1)
findpeaks(-acc_z_lp,'MinPeakProminence',min_peak_prominence)
title('Peaks - Low Pass Filtered Flipped Z-axis Acceleration')

[pks, loc] = findpeaks(-acc_z_lp,'MinPeakProminence',min_peak_prominence);
peak_count = length(pks)