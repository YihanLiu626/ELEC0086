%% ==============================================================
%  Additional Simulations for OFDM
%  A) 16-QAM vs QPSK
%  B) Different pulse shapes f(t) -> g[k] -> Circulant channel -> SER
%  --------------------------------------------------------------
%  All symbols are unit-average-power; channel is L-ray Rayleigh.
%  Equalization: ZF per subcarrier (with small-value protection).
% ==============================================================

clear; clc; close all; rng('default');

%% Common Parameters
N           = 128;                  % OFDM subcarriers
L_mean      = 6;                    % Poisson mean #paths
num_trials  = 400;                  % Monte Carlo trials
SNRdB_list  = 0:5:50;               % 10*log10(1/sigma^2)

% QPSK & 16QAM constellations (unit average power)
QPSK = (1/sqrt(2))*[ 1+1j; 1-1j; -1+1j; -1-1j ];
% 16QAM (Gray-like grid), normalize to unit power
reIm = [-3 -1 1 3];  [Re,Im] = meshgrid(reIm,reIm);
QAM16_raw = Re(:) + 1j*Im(:);
QAM16 = QAM16_raw ./ sqrt(mean(abs(QAM16_raw).^2));

% ----------------- Helper: nearest-neighbour detection -----------------
detect_nn = @(z,const) const(argmin(abs(z - const.').^2,2)); % returns column
function_idx = 1; % dummy to allow nested function at end

%% ------------------------- A) 16-QAM vs QPSK --------------------------
SER_QPSK  = zeros(size(SNRdB_list));
SER_16QAM = zeros(size(SNRdB_list));

for iS = 1:numel(SNRdB_list)
    sigma2 = 10.^(-SNRdB_list(iS)/10);
    err_q = 0; err_16 = 0;  tot = 0;

    for t = 1:num_trials
        % ---------- Channel (circulant via FFT of time taps) ----------
        L = max(1, poissrnd(L_mean));
        h = (randn(L,1)+1j*randn(L,1)) / sqrt(2*L);  % unit power
        H = fft([h; zeros(N-L,1)]);

        % ---------- QPSK frame ----------
        s_q = QPSK(randi(numel(QPSK), N, 1));
        x_q = ifft(s_q);
        n_q = sqrt(sigma2/2)*(randn(N,1)+1j*randn(N,1));
        y_q = ifft(H.*fft(x_q)) + n_q;
        z_q = fft(y_q) ./ max(abs(H),1e-10);
        s_q_hat = detect_nn(z_q, QPSK);
        err_q = err_q + sum(s_q_hat~=s_q);

        % ---------- 16QAM frame ----------
        s_16 = QAM16(randi(numel(QAM16), N, 1));
        x_16 = ifft(s_16);
        n_16 = sqrt(sigma2/2)*(randn(N,1)+1j*randn(N,1));
        y_16 = ifft(H.*fft(x_16)) + n_16;
        z_16 = fft(y_16) ./ max(abs(H),1e-10);
        s_16_hat = detect_nn(z_16, QAM16);
        err_16 = err_16 + sum(s_16_hat~=s_16);

        tot = tot + N;
    end

    SER_QPSK(iS)  = err_q  / tot;
    SER_16QAM(iS) = err_16 / tot;
end

% ---- Plot SER curves (QPSK vs 16QAM) ----
figure('Color','w');
semilogy(SNRdB_list, SER_16QAM, '-s', 'LineWidth',1.6);
grid on; xlabel('SNR (dB)'); ylabel('SER');
title('OFDM SER: 16-QAM');
legend('16-QAM','Location','southwest');

% ---- Constellation snapshots for 16QAM at 0/25/50 dB ----
SNR_plot = [0 25 50];
figure('Color','w');
for k = 1:numel(SNR_plot)
    SNRdB = SNR_plot(k); sigma2 = 10.^(-SNRdB/10);

    % channel
    L = max(1, poissrnd(L_mean));
    h = (randn(L,1)+1j*randn(L,1)) / sqrt(2*L);
    H = fft([h; zeros(N-L,1)]);

    % 16QAM one frame
    s = QAM16(randi(numel(QAM16), N,1));
    x = ifft(s);
    n = sqrt(sigma2/2)*(randn(N,1)+1j*randn(N,1));
    y = ifft(H.*fft(x)) + n;
    z = fft(y) ./ max(abs(H),1e-10);

    subplot(1,3,k);
    scatter(real(z), imag(z), 12, 'filled'); axis square; grid on;
    xlim([-4 4]/sqrt(mean(abs(QAM16_raw).^2))); ylim([-4 4]/sqrt(mean(abs(QAM16_raw).^2)));
    xlabel('Real'); ylabel('Imag');
    title(sprintf('16-QAM, SNR=%d dB', SNRdB));
end

%% ----------------- B) Different pulse shapes: Tri / Gau / Sinc -----------------
% 我们通过 g[k] = sum_{ell} alpha_ell * f(k - tau_ell)（k=0..Ktap），
% 把第一列嵌入 N 点循环信道：H = fft([g0..gK, zeros])
% 对 OFDM 做等化检测，求 SER–SNR 曲线。

T      = 1;           % symbol duration（单位化）
Ktap   = 4;           % 取前 Ktap+1 个离散抽头（其余置零）
tau_max = 2;          % τ_ell ~ U[0,2]

% 定义三种 f(t)
f_tri = @(x) max(1-abs(x),0);                   % triangular, support |x|<1
sigma_g = 0.6;  f_gauss = @(x) exp(-x.^2/(2*sigma_g^2));      % Gaussian
f_sinc = @(x) sinc(x);                          % MATLAB sinc = sin(pi x)/(pi x)

% 一个通用的 SER 评估器
pulse_list   = {f_tri, f_gauss, f_sinc};
pulse_names  = {'Triangular','Gaussian','Sinc'};
SER_pulse    = zeros(numel(pulse_list), numel(SNRdB_list));

for ip = 1:numel(pulse_list)
    f = pulse_list{ip};

    for iS = 1:numel(SNRdB_list)
        sigma2 = 10.^(-SNRdB_list(iS)/10);
        err = 0; tot = 0;

        for t = 1:num_trials
            % --- 随机 L-ray ---
            L = max(1, poissrnd(L_mean));
            alpha = (randn(L,1)+1j*randn(L,1))/sqrt(2*L);
            tau   = tau_max*rand(L,1);          % τ in [0,2]

            % --- 计算 g_k = sum alpha * f(kT - τ_ell), k=0..Ktap ---
            g = zeros(Ktap+1,1);
            for k = 0:Ktap
                x = k*T - tau;                   % L×1
                g(k+1) = sum(alpha .* f(x));
            end

            % --- 构造循环信道并传输 QPSK OFDM ---
            H = fft([g; zeros(N-(Ktap+1),1)]);

            s = QPSK(randi(numel(QPSK), N,1));
            x = ifft(s);
            n = sqrt(sigma2/2)*(randn(N,1)+1j*randn(N,1));
            y = ifft(H.*fft(x)) + n;
            % ✅ 用"复数 H"进行等化
            H_safe = H;
            H_safe(abs(H_safe) < 1e-12) = 1e-12;   % 小值保护
            z = fft(y) ./ H_safe;                  % 保留相位信息

            s_hat = detect_nn(z, QPSK);
            err = err + sum(s_hat~=s); tot = tot + N;
        end

        SER_pulse(ip,iS) = err / tot;
    end
end

% ---- Plot SER for the three pulses ----
figure('Color','w');
plotstyle = {'-o','-s','-^'};
for ip = 1:numel(pulse_list)
    semilogy(SNRdB_list, SER_pulse(ip,:), plotstyle{ip}, 'LineWidth',1.6); hold on;
end
grid on; xlabel('SNR (dB)'); ylabel('SER');
title('OFDM SER with Different Pulse Shapes f(t)');
legend(pulse_names,'Location','southwest');

%% ------------------------ Utility function ------------------------
function I = argmin(A, dim)
% return argmin indices along dimension dim
[~,I] = min(A,[],dim);
end