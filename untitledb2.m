% OFDM with Repetition Coding (Rate 1/3) Simulation  — FIXED
clear; clc; close all;

% Parameters
N = 100;                        % Number of OFDM subcarriers
num_trials = 1000;
SNR_dB_range = 0:5:50;
constellation = [1+1j, 1-1j, -1+1j, -1-1j] / sqrt(2);  % QPSK (column later)
constellation = constellation(:);                      % 4×1
L = 8;                                                % channel taps

SER_uncoded = zeros(length(SNR_dB_range), 1);
SER_coded   = zeros(length(SNR_dB_range), 1);

for idx = 1:length(SNR_dB_range)
    SNR_dB = SNR_dB_range(idx);
    sigma2 = 10^(-SNR_dB / 10);                       % Es=1 → σ² = 10^{-SNR/10}
    ser1 = 0;
    ser2 = 0;

    for trial = 1:num_trials
        % --------- Random QPSK symbols (freq domain) ----------
        s_idx = randi(4, N, 1);
        s     = constellation(s_idx);                 % N×1

        % --------- Quasi-static multipath channel ----------
        h = (randn(L,1)+1j*randn(L,1)) / sqrt(2*L);   % unit power across taps
        H = fft([h; zeros(N-L,1)]);                   % N×1 frequency response
        H_safe = H; H_safe(abs(H_safe)<1e-10) = 1e-10;

        % ================= UNCODED =================
        % time signal via circular convolution: y = ifft(H.*fft(x))
        x  = ifft(s);
        n  = sqrt(sigma2/2) * (randn(N,1) + 1j*randn(N,1));
        y  = ifft(H .* fft(x)) + n;

        % FFT + ZF equalization
        Y     = fft(y);
        S_hat = Y ./ H_safe;

        % Nearest-neighbour detection (expand constellation to N×4)
        dist_unc = abs(repmat(S_hat,1,4) - repmat(constellation.',N,1)).^2;
        [~, kmin] = min(dist_unc,[],2);
        det_unc = constellation(kmin);
        ser1 = ser1 + sum(det_unc ~= s)/N;

        % ================= REPETITION CODE (rate 1/3) =================
        % Send the SAME N-symbol OFDM block 3 times; combine after EQ
        Z_accum = zeros(N,1);
        w_accum = zeros(N,1);                         % for MRC weights

        for r = 1:3
            xr = ifft(s);
            nr = sqrt(sigma2/2) * (randn(N,1) + 1j*randn(N,1));
            yr = ifft(H .* fft(xr)) + nr;
            Yr = fft(yr);

            % ZF equalization with protection (keep complex phase!)
            Zr = Yr ./ H_safe;

            % ---- choose one of the following combining rules ----
            % 1) Simple average:
            % Z_accum = Z_accum + Zr;  w_accum = w_accum + 1;

            % 2) MRC (recommended): weight by |H|^2
            w = abs(H).^2;
            Z_accum = Z_accum + w .* Zr;
            w_accum = w_accum + w;
        end

        Z_bar = Z_accum ./ max(w_accum,1e-10);        % combined soft symbol

        % Decision after combining
        dist_cod = abs(repmat(Z_bar,1,4) - repmat(constellation.',N,1)).^2;
        [~, kmin_c] = min(dist_cod,[],2);
        det_cod = constellation(kmin_c);
        ser2 = ser2 + sum(det_cod ~= s)/N;
    end

    SER_uncoded(idx) = ser1/num_trials;
    SER_coded(idx)   = ser2/num_trials;
end

% Plot
figure;
semilogy(SNR_dB_range, SER_uncoded, '-o', 'LineWidth', 2, 'MarkerSize', 7); hold on;
semilogy(SNR_dB_range, SER_coded,   '-s', 'LineWidth', 2, 'MarkerSize', 7);
xlabel('SNR (dB)'); ylabel('Symbol Error Rate (SER)');
title('B2: OFDM SER — Uncoded vs Repetition Coded (Rate 1/3)');
legend('Uncoded OFDM','Repetition code (MRC combine)','Location','best'); grid on; hold off;

% Optional: print table
fprintf('\nSNR(dB)\tSER_uncoded\tSER_coded\n');
for i = 1:length(SNR_dB_range)
    fprintf('%2d\t\t%.3e\t%.3e\n', SNR_dB_range(i), SER_uncoded(i), SER_coded(i));
end