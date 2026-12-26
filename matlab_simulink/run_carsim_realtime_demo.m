function res = run_carsim_realtime_demo(caseID, runLiveCarSim, collectDir)
% RUN_CARSIM_REALTIME_DEMO Run Pure-MATLAB 100 Hz Causal Joint Estimation with Local CarSim 2024.1
%
% Usage in MATLAB R2025b:
%   % Option A: Replay existing CarSim 2024.1 + Simulink .mat file at 100 Hz step-by-step:
%   res = run_carsim_realtime_demo("5.1.2", false);
%   res = run_carsim_realtime_demo("5.1.4", false);
%
%   % Option B: Launch LIVE CarSim 2024.1 + Simulink simulation via collect_zwr(caseID)
%   %           and immediately run 100 Hz online Physics-Guided vs Pure Data-Driven estimation:
%   res = run_carsim_realtime_demo("5.1.2", true);

    if nargin < 1 || isempty(caseID), caseID = "5.1.2"; end
    if nargin < 2 || isempty(runLiveCarSim), runLiveCarSim = false; end
    thisDir = fileparts(mfilename('fullpath'));
    repoRoot = fileparts(thisDir);
    if nargin < 3 || isempty(collectDir)
        collectDir = fullfile(fileparts(repoRoot), 'ZWR_Simulink_Collect');
    end

    addpath(thisDir);
    weightsDir = fullfile(repoRoot, 'weights');
    physMat = fullfile(weightsDir, 'physics_guided_full_matlab.mat');
    baseMat = fullfile(weightsDir, 'pure_data_baseline_matlab.mat');
    assert(isfile(physMat) && isfile(baseMat), 'Missing weights/*.mat! Pull weights from GitHub first.');

    if runLiveCarSim
        assert(isfolder(collectDir), 'ZWR_Simulink_Collect folder not found: %s', collectDir);
        oldPwd = pwd;
        cObj = onCleanup(@()cd(oldPwd));
        cd(collectDir);
        fprintf('[Live CarSim 2024.1] Running Simulink co-simulation for case %s ...\n', caseID);
        matFile = collect_zwr(string(caseID));
    else
        caseFolder = fullfile(collectDir, 'data', char(caseID));
        dList = dir(fullfile(caseFolder, '*.mat'));
        assert(~isempty(dList), 'No .mat found in %s. Pass runLiveCarSim=true to run CarSim.', caseFolder);
        matFile = fullfile(dList(end).folder, dList(end).name);
    end

    fprintf('Loading CarSim trajectory: %s\n', matFile);
    D = load(matFile);
    t_raw = double(D.t_y(:));
    Y_raw = double(D.Y);
    U_raw = double(D.U);
    outNames = upper(string(D.channels.output(:)));
    inNames  = upper(string(D.channels.input(:)));

    % Causal 10-ms anti-alias boxcar downsampling (1000 Hz -> 100 Hz)
    idx100 = 1:10:numel(t_raw);
    N = numel(idx100);
    t100 = t_raw(idx100);
    Y100 = zeros(N, size(Y_raw, 2));
    Y100(1, :) = Y_raw(1, :);
    for k = 2:N
        iEnd = idx100(k);
        iStart = max(1, iEnd - 9);
        Y100(k, :) = mean(Y_raw(iStart:iEnd, :), 1);
    end
    U100 = U_raw(idx100, :);

    i_sw  = find(outNames == "STEER_SW", 1);
    i_avz = find(outNames == "AVZ", 1);
    i_ax  = find(outNames == "AX", 1);
    i_ay  = find(outNames == "AY", 1);
    i_vx  = find(outNames == "VX", 1);
    i_bt  = find(outNames == "BETA", 1);
    i_avy = [find(outNames=="AVY_L1",1), find(outNames=="AVY_R1",1), find(outNames=="AVY_L2",1), find(outNames=="AVY_R2",1)];
    i_mdr = [find(outNames=="MY_DR_L1",1), find(outNames=="MY_DR_R1",1), find(outNames=="MY_DR_L2",1), find(outNames=="MY_DR_R2",1)];
    i_mux = [find(inNames=="IMP_MUX_L1",1), find(inNames=="IMP_MUX_R1",1), find(inNames=="IMP_MUX_L2",1), find(inNames=="IMP_MUX_R2",1)];

    estPhys = JointEstimatorMATLAB(physMat);
    estBase = JointEstimatorMATLAB(baseMat);

    beta_phys = zeros(N, 1); mu_phys = zeros(N, 4);
    beta_base = zeros(N, 1); mu_base = zeros(N, 4);

    tic;
    for k = 1:N
        op = estPhys.step(Y100(k,i_sw), Y100(k,i_avz), Y100(k,i_ax), Y100(k,i_ay), Y100(k,i_avy), Y100(k,i_mdr));
        ob = estBase.step(Y100(k,i_sw), Y100(k,i_avz), Y100(k,i_ax), Y100(k,i_ay), Y100(k,i_avy), Y100(k,i_mdr));
        beta_phys(k) = op.beta_deg; mu_phys(k, :) = op.mu_4wheel;
        beta_base(k) = ob.beta_deg; mu_base(k, :) = ob.mu_4wheel;
    end
    elapsed = toc;

    beta_gt = Y100(:, i_bt);
    mu_gt   = U100(:, i_mux);
    vm = (Y100(:, i_vx) / 3.6 >= 3.0) & ((t100 - t100(1)) >= 0.30);

    fprintf('Completed %d causal 100 Hz steps in %.3f s (%.3f ms/step, %.1fx real-time)!\n', ...
        N, elapsed, 1000*elapsed/N, (N*0.01)/elapsed);
    fprintf('  [Pure Data-Driven Baseline] beta MAE = %.3f deg | 4-wheel mu MAE = %.4f\n', ...
        mean(abs(beta_base(vm) - beta_gt(vm))), mean(abs(mu_base(vm,:) - mu_gt(vm,:)), 'all'));
    fprintf('  [Physics-Guided Proposed  ] beta MAE = %.3f deg | 4-wheel mu MAE = %.4f\n', ...
        mean(abs(beta_phys(vm) - beta_gt(vm))), mean(abs(mu_phys(vm,:) - mu_gt(vm,:)), 'all'));

    % Plot 6-panel Midterm Defense comparison figure
    fig = figure('Color', 'w', 'Position', [100, 100, 1280, 560], 'Name', sprintf('CarSim %s Physics-Guided Joint Estimation', caseID));
    tiledlayout(fig, 2, 3, 'TileSpacing', 'compact', 'Padding', 'compact');

    nexttile(1); plot(t100, Y100(:, i_vx), 'Color', [0 0.44 0.75], 'LineWidth', 1.5);
    grid on; title('纵向车速'); xlabel('时间 / s'); ylabel('车速 (km/h)');

    nexttile(2); plot(t100, Y100(:, i_ax)*9.80665, 'Color', [0 0.44 0.75], 'LineWidth', 1.5);
    grid on; title('纵向加速度'); xlabel('时间 / s'); ylabel('a_x (m/s^2)');

    nexttile(3); hold on;
    plot(t100, beta_gt, 'k-', 'LineWidth', 1.8, 'DisplayName', 'CarSim 参考真值');
    plot(t100, beta_base, '--', 'Color', [0 0.44 0.75], 'LineWidth', 1.4, 'DisplayName', '纯数据驱动基线');
    plot(t100, beta_phys, '-', 'Color', [0.75 0 0], 'LineWidth', 1.8, 'DisplayName', '本文物理知识引导');
    grid on; legend('Location', 'best'); title('质心侧偏角估计结果对比'); xlabel('时间 / s'); ylabel('\beta (°)');

    nexttile(4); plot(t100, Y100(:, i_sw), 'Color', [0 0.44 0.75], 'LineWidth', 1.5);
    grid on; title('方向盘转角'); xlabel('时间 / s'); ylabel('转角 (°)');

    nexttile(5); plot(t100, Y100(:, i_ay)*9.80665, 'Color', [0 0.44 0.75], 'LineWidth', 1.5);
    grid on; title('侧向加速度'); xlabel('时间 / s'); ylabel('a_y (m/s^2)');

    nexttile(6); hold on;
    plot(t100, mean(mu_gt(:,1:2), 2), 'k-', 'LineWidth', 1.8, 'DisplayName', '前轴路面参考真值');
    plot(t100, mean(mu_base(:,1:2), 2), '--', 'Color', [0 0.44 0.75], 'LineWidth', 1.4, 'DisplayName', '纯数据驱动基线');
    plot(t100, mean(mu_phys(:,1:2), 2), '-', 'Color', [0.75 0 0], 'LineWidth', 1.8, 'DisplayName', '本文物理知识引导');
    ylim([0.10, 1.10]); grid on; legend('Location', 'best');
    title('路面峰值附着系数估计结果对比'); xlabel('时间 / s'); ylabel('\mu');

    res.t = t100;
    res.beta_gt = beta_gt; res.mu_gt = mu_gt;
    res.beta_base = beta_base; res.mu_base = mu_base;
    res.beta_phys = beta_phys; res.mu_phys = mu_phys;
end
