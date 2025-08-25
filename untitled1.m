%% 1.1 L-Ray Equal-Power Rayleigh Fading Channel Simulation (Tasks 1.1.1–1.1.5)
clear; clc; close all;
rng('default');

lambda = 5;
num_realizations = 10;

% Figure: two rows (top amplitude overlay, bottom phase overlay)
fig = figure('Color','w');
tiledlayout(2,1,'TileSpacing','compact','Padding','compact');

ax1 = nexttile;  % amplitude overlay
hold(ax1,'on'); grid(ax1,'on');
title(ax1,'Channel Impulse Response (Amplitude Overlay)');
xlabel(ax1,'Time Delay (\tau)'); ylabel(ax1,'|\alpha|');

ax2 = nexttile;  % phase overlay
hold(ax2,'on'); grid(ax2,'on');
title(ax2,'Channel Impulse Response (Phase Overlay)');
xlabel(ax2,'Time Delay (\tau)'); ylabel(ax2,'Phase \angle\alpha (rad)');

for k = 1:num_realizations
    % ---- 1.1.1: L ~ Poisson(lambda)
    L = poissrnd(lambda); if L==0, L=1; end

    % ---- 1.1.2: complex fading coeffs (Rayleigh amp + uniform phase)
    sigma = sqrt(1/(2*L));                                     % E[|alpha|^2] ≈ 1/L
    amplitudes = sigma * sqrt(randn(1,L).^2 + randn(1,L).^2);  % toolbox-free Rayleigh
    phases     = 2*pi*rand(1,L);
    alpha      = amplitudes .* exp(1j*phases);

    % ---- 1.1.3: delays in [0,2]
    tau = 2 * rand(1, L);

    % Sort for nicer stems
    [tau_sorted, idx] = sort(tau);
    alpha_sorted      = alpha(idx);

    % ---- Overlay plots (all realizations on same axes) ----
    stem(ax1, tau_sorted, abs(alpha_sorted), 'filled', ...
         'DisplayName', sprintf('Realisation %d (L=%d)', k, L));
    stem(ax2, tau_sorted, angle(alpha_sorted), 'filled', ...
         'HandleVisibility','off');  
     
    % Print instantaneous total power (should be ~1 on average)
    fprintf('Realisation %2d: L=%d, sum|alpha|^2=%.4f\n', k, L, sum(abs(alpha).^2));
end

xlim(ax1,[0 2]); xlim(ax2,[0 2]);
legend(ax1,'Location','northeastoutside'); 
%% 1.2 Simulation of QPSK symbols
% Parameters
N = 100;                  % Generate N independent QPSK symbols
rng('default');            % For reproducibility

% 1) Generate 2N random bits
bits = randi([0 1], 2*N, 1);
b0 = bits(1:2:end);        % Odd bits → MSB
b1 = bits(2:2:end);        % Even bits → LSB

% 2) Gray mapping
% 00 -> 45°   ( +1 + j )/√2
% 01 -> 135°  ( -1 + j )/√2
% 11 -> 225°  ( -1 - j )/√2
% 10 -> 315°  ( +1 - j )/√2
idx = b0*2 + b1;           % Convert 2 bits to integer 0..3
map = [ 1+1j,  -1+1j,  1-1j,  -1-1j ]/sqrt(2);   % Index order corresponds to 00,01,10,11
s = map(idx + 1).';        % N×1 complex symbol vector (normalized to unit average power)

% 3) Check average power (should ≈ 1)
avgP = mean(abs(s).^2);
fprintf('Average symbol power = %.4f (should be ~1)\n', avgP);

% 4) Plot constellation diagram
figure;
scatter(real(s), imag(s), 16, 'filled');   % Real vs Imaginary
grid on; axis square; xlim([-2 2]); ylim([-2 2]);
xlabel('Real Part'); ylabel('Imaginary Part');
title('QPSK Constellation');

% 5) Show the first few bit pairs and their corresponding symbols
disp(table(b0(1:8), b1(1:8), s(1:8), ...
    'VariableNames', {'MSB','LSB','Symbol'}));
%% 1.3 Simulation of the Input–Output Relationship (strict Toeplitz version)
% 1.3.1: compute g_{m,n} from the rectangular pulse, build Toeplitz G
% 1.3.2: generate complex AWGN n ~ CN(0,σ^2)
% 1.3.3: y = G*s + n
% 1.3.4: detection with s_tilde = y_m / g_{m,m} and SER
% 1.3.5: plot SER vs 10log10(1/σ^2) and average over channel randomness

% --- reuse N and s (Sec 1.2) and lambda (Sec 1.1) ---
if ~exist('N','var') || ~exist('s','var') || ~exist('lambda','var')
    error('Please run Sections 1.1 and 1.2 first (need lambda, N, s).');
end

T = 1;                              % symbol duration used in f(t)
rect = @(x) abs(x) < (T/2);         % rectangular pulse indicator
SNRdB_list = 0:5:50;                % x-axis = 10log10(1/σ^2)
num_trials = 1000;                  % average over channel randomness
SER = zeros(size(SNRdB_list));

for iS = 1:numel(SNRdB_list)
    sigma2 = 10.^(-SNRdB_list(iS)/10);      % Es=1 ⇒ σ^2 = 10^{-SNR/10}
    ser_sum = 0; valid = 0;

    for t = 1:num_trials
        % ---------------- 1.3.1: obtain g_{m,n} ----------------
        % Draw a random L-ray channel as in Section 1.1
        L = max(1, poissrnd(lambda));
        amp  = sqrt(1/(2*L)) * sqrt(randn(1,L).^2 + randn(1,L).^2);
        phi  = 2*pi*rand(1,L);
        alpha = amp .* exp(1j*phi);         % complex gains
        tau   = 2*rand(1,L) * T;            % delays in [0,2T]

        % Compute g_k = sum_ell α_ell * f(kT - τ_ell), for k = 0..N-1
        gk = zeros(N,1);
        for k = 0:N-1
            % which paths fall into the rectangular pulse window at lag k
            mask = rect(k*T - tau);         % logical 1×L
            if any(mask)
                gk(k+1) = sum(alpha(mask));
            end
        end

        % Build Toeplitz matrix G with first column/row as per definition
        first_col = gk;                     % [g0 g1 ... g_{N-1}]^T
        first_row = [gk(1).' , zeros(1,N-1)];
        G = toeplitz(first_col, first_row);

        % Protect against ill-conditioned diagonal (g_{m,m}=g0≈0)
        g0 = gk(1);
        if abs(g0) < 1e-10
            continue;                       % redraw this channel
        end

        % ---------------- 1.3.2: generate noise ----------------
        n = sqrt(sigma2/2) * (randn(N,1) + 1j*randn(N,1));  % CN(0,σ^2)

        % ---------------- 1.3.3: generate y_m -----------------
        y = G*s + n;

        % ---------------- 1.3.4: detection & SER --------------
        z = y / g0;                         % since g_{m,m} = g0 for all m
        % QPSK hard-decision (nearest constellation by quadrant)
        s_hat = ( (2*(real(z)>=0)-1) + 1j*(2*(imag(z)>=0)-1) ) / sqrt(2);

        ser_sum = ser_sum + mean(s_hat ~= s);
        valid   = valid + 1;
    end

    SER(iS) = ser_sum / max(valid,1);
end

% ---------------- 1.3.5: plot SER curve -----------------------
figure('Color','w');
semilogy(SNRdB_list(:), SER(:), 'o-','LineWidth',1.2);
grid on;
xlabel('10 log_{10}(1/\sigma^2)  (dB)');
ylabel('SER');
title('Single-Carrier SER vs SNR (Rectangular Pulse, Toeplitz Channel)');
%% 1.4 Simulation of the OFDM System (strictly following 1.4.1–1.4.6)

clear; clc;

%% Parameters
N = 100;                       
lambda = 5;                 
num_trials = 1000;           
SNR_dB_range = 0:5:50;      %SNR
SER_avg = zeros(size(SNR_dB_range));  % SER

%% SNR points simulation
for idx = 1:length(SNR_dB_range)
    SNR_dB = SNR_dB_range(idx);
    sigma2 = 10^(-SNR_dB / 10);
    SER_total = 0;

    for trial = 1:num_trials
        % 1.4.2 Generate QPSK symbols (s) in frequency domain
        bits = randi([0 1], 2, N);
        s = (2*bits(1,:) - 1 + 1j*(2*bits(2,:) - 1)) / sqrt(2);  % QPSK 
        s = s(:); 

        % 1.4.1 Obtain the circulant channel matrix (via g)
        L = poissrnd(lambda);                  
        alpha = (randn(L,1) + 1j*randn(L,1)) / sqrt(2*L);  % Rayleigh
        tau = randi([0 N-1], L, 1);            
        g = zeros(N,1);
        for l = 1:L
            g(mod(tau(l),N)+1) = g(mod(tau(l),N)+1) + alpha(l);
        end

        % G（using fft ）
        G_freq = fft(g);

        % 1.4.2 Generate the IFFT of s
        s_time = ifft(s);

        % 1.4.3 Obtain y = G*IFFT(s) + n
        noise = sqrt(sigma2/2) * (randn(N,1) + 1j*randn(N,1));
        y_time = ifft(G_freq .* fft(s_time)) + noise;

        % 1.4.4 Obtain the FFT of y
        y_freq = fft(y_time);

        % 1.4.5 Equalization & Detection
        s_hat = y_freq ./ G_freq;
        const = [1+1j, 1-1j, -1+1j, -1-1j] / sqrt(2);
        dist_matrix = abs(s_hat - const);         
        [~, idx_detected] = min(dist_matrix, [], 2);
        s_decoded = const(idx_detected).';

        % 9. error symbols
        errors = sum(s_decoded ~= s);
        SER_total = SER_total + errors / N;
    end

   % Average SER at this SNR
    SER_avg(idx) = SER_total / num_trials;
    fprintf('SNR = %2d dB, SER = %.4e\n', SNR_dB, SER_avg(idx));
end

%% 1.4.6 Plot SER vs SNR
figure;
semilogy(SNR_dB_range, SER_avg, '-o', 'LineWidth', 1.5);
xlabel('SNR (dB)');
ylabel('Symbol Error Rate (SER)');
title('QPSK SER vs SNR over OFDM with Circulant Channel');
grid on;
%% Extra: Received Constellation Diagrams at SNR = 10, 25, 50 dB
SNR_plot = [10, 25, 50];
figure('Color','w');
% Define QPSK constellation points (Gray mapping, unit power)
const_points = [1+1j, 1-1j, -1+1j, -1-1j] / sqrt(2);
for k = 1:numel(SNR_plot)
    SNRdB = SNR_plot(k);
    sigma2 = 10.^(-SNRdB/10);

    % symbols (freq) & IFFT
    bits = randi([0 1], 2*N, 1);
    b0 = bits(1:2:end); b1 = bits(2:2:end);
    idx = b0*2 + b1;
    s_freq = const_points(idx+1).'; 
    s_time = ifft(s_freq);

    % circulant channel (one realization)
    L = max(1, poissrnd(lambda));
    alpha = sqrt(1/(2*L))*(randn(1,L)+1j*randn(1,L));
    tau   = randi([0 N-1],1,L);
    g = zeros(N,1);
    for ell=1:L
        g(mod(tau(ell),N)+1) = g(mod(tau(ell),N)+1) + alpha(ell);
    end
    H = fft(g);

    % transmit & receive
    n = sqrt(sigma2/2)*(randn(N,1)+1j*randn(N,1));
    y_time = ifft(H .* fft(s_time)) + n;
    y_freq = fft(y_time);

    % equalize
    H_safe = H; H_safe(abs(H)<1e-10) = 1e-10;
    z = y_freq ./ H_safe;

    % plot constellation
    subplot(1,3,k);
    scatter(real(z), imag(z), 25, 'filled');
    grid on; axis square; xlim([-2 2]); ylim([-2 2]);
    xlabel('Real'); ylabel('Imag');
    title(sprintf('Constellation (SNR = %d dB)', SNRdB));
end
%% B1: Pilot-based channel estimation (reuse N, lambda, num_trials, SNR_dB_range)
SER_B1 = zeros(size(SNR_dB_range));
const_points = [1+1j, 1-1j, -1+1j, -1-1j]/sqrt(2);

for iS = 1:numel(SNR_dB_range)
    sigma2 = 10.^(-SNR_dB_range(iS)/10);
    err = 0; tot = 0;
    for t = 1:num_trials
        % --- quasi-static channel for pilot+data ---
        L = max(1, poissrnd(lambda));
        alpha = sqrt(1/(2*L))*(randn(1,L)+1j*randn(1,L));
        tau   = randi([0 N-1],1,L);
        g = zeros(N,1);
        for ell = 1:L, g(mod(tau(ell),N)+1) = g(mod(tau(ell),N)+1)+alpha(ell); end
        H = fft(g);

        % --- Pilot OFDM symbol (freq all-ones) ---
        Xp = ones(N,1);                 % known pilot in frequency
        xp_time = ifft(Xp);
        np = sqrt(sigma2/2)*(randn(N,1)+1j*randn(N,1));
        yp_time = ifft(H.*fft(xp_time)) + np;
        Yp = fft(yp_time);
        H_hat = Yp ./ Xp;               % LS estimate

        % --- Data OFDM symbol ---
        bits = randi([0 1], 2*N,1);
        b0=bits(1:2:end); b1=bits(2:2:end); idx=b0*2+b1;
        S = const_points(idx+1).';
        s_time = ifft(S);
        n = sqrt(sigma2/2)*(randn(N,1)+1j*randn(N,1));
        y_time = ifft(H.*fft(s_time)) + n;
        Y = fft(y_time);

        % Equalize with estimated channel
        H_safe = H_hat; H_safe(abs(H_safe)<1e-10)=1e-10;
        Z = Y ./ H_safe;

        % Hard decision
        Zrep = repmat(Z,1,4); D = abs(Zrep-const_points).^2;
        [~,imin]=min(D,[],2); S_hat = const_points(imin).';
        err = err + sum(S_hat~=S);  tot = tot + N;
    end
    SER_B1(iS)=err/tot;
end

figure('Color','w'); semilogy(SNR_dB_range,SER_B1,'o-','LineWidth',1.3); grid on;
xlabel('SNR (dB)'); ylabel('SER'); title('B1: OFDM with Pilot-based Channel Estimation');
%% B3: Drop worst subcarriers (masking) and transmit on good ones only
keep_ratio = 0.7;                 % keep top 70% strongest subcarriers
SER_B3 = zeros(size(SNR_dB_range));
rate_eff = zeros(size(SNR_dB_range));  % effective rate = keep_ratio

for iS = 1:numel(SNR_dB_range)
    sigma2 = 10.^(-SNR_dB_range(iS)/10);
    err=0; tot=0;
    for t=1:num_trials
        % channel
        L=max(1,poissrnd(lambda));
        alpha=sqrt(1/(2*L))*(randn(1,L)+1j*randn(1,L));
        tau=randi([0 N-1],1,L); g=zeros(N,1);
        for ell=1:L, g(mod(tau(ell),N)+1)=g(mod(tau(ell),N)+1)+alpha(ell); end
        H=fft(g);

        % choose good carriers
        [~,ord] = sort(abs(H),'descend');
        K = round(keep_ratio*N);
        good = false(N,1); good(ord(1:K)) = true;

        % map data only on good carriers, zeros on bad ones
        bits = randi([0 1], 2*K, 1);
        b0=bits(1:2:end); b1=bits(2:2:end); idx=b0*2+b1;
        S_good = const_points(idx+1).';
        S = zeros(N,1); S(good) = S_good;

        % transmit
        x_time = ifft(S);
        n = sqrt(sigma2/2)*(randn(N,1)+1j*randn(N,1));
        y_time = ifft(H.*fft(x_time)) + n;
        Y = fft(y_time);

        % equalize only on good carriers
        H_safe = H; H_safe(abs(H)<1e-10)=1e-10;
        Z = Y ./ H_safe;

        % decision on good carriers
        Zg = Z(good);
        Zrep = repmat(Zg,1,4); D = abs(Zrep - const_points).^2;
        [~,imin]=min(D,[],2); S_hat = const_points(imin).';
        err = err + sum(S_hat ~= S_good);
        tot = tot + K;
    end
    SER_B3(iS)=err/tot;
    rate_eff(iS)=keep_ratio;      % 若需要"提速"，可把 good 上改为 16QAM 提高每载波比特数
end

figure('Color','w'); semilogy(SNR_dB_range,SER_B3,'o-','LineWidth',1.3); grid on;
xlabel('SNR (dB)'); ylabel('SER');
title(sprintf('B3: OFDM with worst %d%% subcarriers dropped', round((1-keep_ratio)*100)));
fprintf('B3 effective rate = %.0f%% of full-band QPSK\n', 100*keep_ratio);