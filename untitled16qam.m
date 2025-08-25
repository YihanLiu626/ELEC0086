% OFDM Performance Comparison: QPSK vs 16-QAM
clear; clc; close all;

% Parameters
N = 100;
num_trials = 1000;
SNR_dB_range = 0:5:50;
SER_qpsk = zeros(size(SNR_dB_range));
SER_16qam = zeros(size(SNR_dB_range));

% Define constellations
constellation_qpsk = [1+1j, 1-1j, -1+1j, -1-1j] / sqrt(2);

% Generate 16-QAM constellation
constellation_16qam = [];
for x = [-3, -1, 1, 3]
    for y = [-3, -1, 1, 3]
        constellation_16qam = [constellation_16qam, x + 1j*y];
    end
end
constellation_16qam = constellation_16qam / sqrt(10);

% Function to simulate SER
function SER_avg = simulate_SER(constellation, SNR_dB_range, N, num_trials)
    SER_avg = zeros(size(SNR_dB_range));
    
    for idx = 1:length(SNR_dB_range)
        SNR_dB = SNR_dB_range(idx);
        SNR_linear = 10^(SNR_dB / 10);
        sigma2 = 1 / SNR_linear;
        SER_total = 0;
        
        for trial = 1:num_trials
            % Generate random symbols from constellation
            s_idx = randi(length(constellation), N, 1);
            s = constellation(s_idx).';
            
            % IFFT
            x = ifft(s);
            
            % Random channel impulse response
            L = 8;
            h = (randn(L, 1) + 1j * randn(L, 1)) / sqrt(2 * L);
            
            % Time domain convolution
            y_time_full = conv(x, h);
            y_time = y_time_full(1:N);
            
            % Add AWGN
            noise = sqrt(sigma2/2) * (randn(N, 1) + 1j*randn(N, 1));
            y_time_noisy = y_time + noise;
            
            % Channel estimation using pilot
            pilot_freq = ones(N, 1);
            pilot_time = ifft(pilot_freq);
            y_pilot_full = conv(pilot_time, h);
            y_pilot = y_pilot_full(1:N);
            y_pilot_noisy = y_pilot + sqrt(sigma2/2) * (randn(N, 1) + 1j*randn(N, 1));
            Y_pilot = fft(y_pilot_noisy);
            H_est = Y_pilot ./ fft(pilot_time);
            
            % Frequency domain equalization
            Y_freq = fft(y_time_noisy);
            S_hat = Y_freq ./ H_est;
            
            % Symbol detection
            distances = abs(S_hat - constellation);
            [~, min_idx] = min(distances, [], 2);
            detected = constellation(min_idx).';
            
            % Count errors
            errors = sum(detected ~= s);
            SER_total = SER_total + errors / N;
        end
        
        SER_avg(idx) = SER_total / num_trials;
    end
end

% Run simulations
fprintf('Running QPSK simulation...\n');
SER_qpsk = simulate_SER(constellation_qpsk, SNR_dB_range, N, num_trials);

fprintf('Running 16-QAM simulation...\n');
SER_16qam = simulate_SER(constellation_16qam, SNR_dB_range, N, num_trials);

% Plotting
figure('Position', [100, 100, 800, 600]);
semilogy(SNR_dB_range, SER_qpsk, '-o', 'LineWidth', 2, 'MarkerSize', 8, 'DisplayName', 'QPSK');
hold on;
semilogy(SNR_dB_range, SER_16qam, '-s', 'LineWidth', 2, 'MarkerSize', 8, 'DisplayName', '16-QAM');
xlabel('SNR (dB)', 'FontSize', 12);
ylabel('Symbol Error Rate (SER)', 'FontSize', 12);
title('SER vs. SNR: QPSK vs. 16-QAM in OFDM', 'FontSize', 14);
grid on;
legend('show', 'Location', 'best', 'FontSize', 12);
xlim([min(SNR_dB_range), max(SNR_dB_range)]);
ylim([1e-5, 1]);

% Display constellation diagrams
figure('Position', [200, 200, 1200, 500]);

% QPSK constellation
subplot(1, 2, 1);
scatter(real(constellation_qpsk), imag(constellation_qpsk), 100, 'ro', 'filled');
grid on;
axis equal;
xlabel('In-Phase', 'FontSize', 12);
ylabel('Quadrature', 'FontSize', 12);
title('QPSK Constellation', 'FontSize', 14);
xlim([-1.5, 1.5]);
ylim([-1.5, 1.5]);

% 16-QAM constellation
subplot(1, 2, 2);
scatter(real(constellation_16qam), imag(constellation_16qam), 100, 'bs', 'filled');
grid on;
axis equal;
xlabel('In-Phase', 'FontSize', 12);
ylabel('Quadrature', 'FontSize', 12);
title('16-QAM Constellation', 'FontSize', 14);
xlim([-1.5, 1.5]);
ylim([-1.5, 1.5]);

% Display results summary
fprintf('\nSimulation Results Summary:\n');
fprintf('============================\n');
fprintf('SNR Range: %d to %d dB (step: %d dB)\n', min(SNR_dB_range), max(SNR_dB_range), SNR_dB_range(2)-SNR_dB_range(1));
fprintf('Number of trials: %d\n', num_trials);
fprintf('Number of subcarriers: %d\n', N);
fprintf('QPSK constellation points: %d\n', length(constellation_qpsk));
fprintf('16-QAM constellation points: %d\n', length(constellation_16qam));

% Show final SER values
fprintf('\nFinal SER values at highest SNR (%d dB):\n', max(SNR_dB_range));
fprintf('QPSK: %.2e\n', SER_qpsk(end));
fprintf('16-QAM: %.2e\n', SER_16qam(end));