function outFile = run_live_simulink_carsim_py(caseID, pyExePath, outFile)
% RUN_LIVE_SIMULINK_CARSIM_PY Live CarSim 2024.1 + Simulink + Python-PyTorch In-the-Loop Co-Simulation!
%
% Uses ONLY Simulink's CarSim 2024.1 interface (reusing Zhao Wenrui's driver/torque/road inputs,
% bypassing all of his estimation outputs/scopes), and mounts an in-memory 100 Hz Python callback
% block directly onto CarSim S-Function's output bus to run our PyTorch estimator live in Python!
% Never modifies any original .slx, .par, or .sim file on disk.

    thisDir = fileparts(mfilename('fullpath'));
    repoRoot = fileparts(thisDir);
    wsRoot = fileparts(repoRoot);
    zwrDir = fullfile(wsRoot, 'ZWR_Simulink_Collect');
    pySrcDir = fullfile(repoRoot, 'src');

    if nargin < 2 || isempty(pyExePath)
        pyExePath = 'D:\Miniconda3\envs\vision_est\python.exe';
    end
    if nargin < 3 || isempty(outFile)
        resDir = fullfile(repoRoot, 'results', 'live_carsim_cosim');
        if ~isfolder(resDir), mkdir(resDir); end
        tsStr = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
        outFile = fullfile(resDir, sprintf('LiveCosim_S%s_%s.mat', erase(char(caseID), '.'), tsStr));
    end

    % 1. Configure MATLAB -> Python (PyTorch CUDA) out-of-process bridge
    pe = pyenv;
    if pe.Status == "NotLoaded"
        pe = pyenv('Version', pyExePath, 'ExecutionMode', 'OutOfProcess');
    end
    fprintf('[PythonEnv] %s (Status=%s)\n', char(pe.Executable), char(pe.Status));

    if count(py.sys.path, pySrcDir) == 0
        insert(py.sys.path, int32(0), pySrcDir);
    end
    pyBridge = py.importlib.import_module('python_simulink_bridge');
    msg = char(pyBridge.init_bridge(repoRoot));
    fprintf('[PyTorchBridge] %s\n', msg);
    clear py_simulink_1khz_to_100hz_step; % Reset persistent 10-ms ring buffer & tick counter!

    % 2. Prepare CarSim 2024.1 & Simulink environment verbatim (reusing ZWR_Simulink_Collect)
    oldDir = pwd;
    oldPath = path;
    resetEnvObj = onCleanup(@()restore_env(oldDir, oldPath));

    addpath(zwrDir, thisDir, '-begin');
    [cfg, channels] = prepare_zwr_case(char(caseID), []);
    if ~isfolder(cfg.work), mkdir(cfg.work); end
    localSim = fullfile(cfg.work, 'simfile.sim');
    copyfile(cfg.simfile, localSim);
    cd(cfg.work);
    addpath(cfg.codeDir, cfg.sourceDir, cfg.solverPath, thisDir, '-begin');

    assert(isequal(fileread(localSim), fileread(cfg.simfile)) && strcmpi(which('simfile.sim'), localSim), ...
        'simfile.sim mismatch in working folder.');
    assert(strcmpi(fileparts(which('vs_sf')), cfg.solverPath), 'Wrong CarSim S-Function solver path.');

    params = read_original_init_vars(cfg.initPath);
    warnState = warning('off', 'all');
    restoreWarnObj = onCleanup(@()warning(warnState));
    mdl = cfg.model;
    if bdIsLoaded(mdl), close_system(mdl, 0); end
    load_system(cfg.slx);
    closeCleanObj = onCleanup(@()safe_close_unmodified(mdl));

    cs = [mdl '/CarSim S-Function'];
    rt = [mdl '/Rate Transition'];
    pa = get_param(rt, 'PortHandles');
    pb = get_param(cs, 'PortHandles');
    hier = get_param(pa.Outport(1), 'SignalHierarchy');
    busNames = {hier.Children.SignalName};

    % Disable passive Scopes & fix R2025b duplicate disabled Goto tag if present
    scopes = find_system(mdl, 'LookUnderMasks', 'all', 'FollowLinks', 'off', 'BlockType', 'Scope', 'Commented', 'off');
    for r = 1:numel(scopes)
        if isempty(get_param(scopes{r}, 'PortHandles').Outport)
            set_param(scopes{r}, 'Commented', 'on');
        end
    end
    dupGoto = [mdl '/Road Estimation Algorithm/Goto9'];
    if ~isempty(find_system(mdl, 'SearchDepth', 2, 'Name', 'Goto9'))
        if strcmp(get_param(dupGoto, 'Commented'), 'on')
            set_param(dupGoto, 'GotoTag', 'theta_img_disabled_cosim');
        end
    end

    % 3. Mount In-Memory Python Online Estimator Tap directly onto CarSim S-Function output!
    %    Extracts ONLY the 12 onboard chassis CAN channels:
    %      [21:Steer_SW, 9:AVz, 11:Ax, 12:Ay, 13..16:AVy_L1..R2, 17..20:MY_DR_L1..R2]
    load_system('simulink');
    srBlks = find_system('simulink/Signal Routing', 'SearchDepth', 1);
    selSrc = srBlks{find(contains(srBlks, 'Selector') & ~contains(srBlks, 'Bus'), 1)};
    udBlks = find_system('simulink/User-Defined Functions', 'SearchDepth', 1);
    interpSrc = udBlks{find(contains(udBlks, 'Interpreted'), 1)};

    selBlk = [mdl '/PyTap_CAN12_Selector'];
    pyBlk  = [mdl '/PyTap_Python_Estimator'];
    add_block(selSrc, selBlk, ...
        'InputPortWidth', '67', ...
        'IndexOptions', 'Index vector (dialog)', ...
        'Indices', '[21 9 11 12 13 14 15 16 17 18 19 20]', ...
        'Position', [950, 40, 1000, 90]);

    add_block(interpSrc, pyBlk, ...
        'MATLABFcn', 'py_simulink_1khz_to_100hz_step', ...
        'OutputDimensions', '10', ...
        'Output1D', 'on', ...
        'SampleTime', '0.001', ...
        'Position', [1040, 40, 1140, 90]);

    ph_sel = get_param(selBlk, 'PortHandles');
    ph_py  = get_param(pyBlk,  'PortHandles');
    add_line(mdl, pb.Outport(1), ph_sel.Inport(1), 'autorouting', 'on');
    add_line(mdl, ph_sel.Outport(1), ph_py.Inport(1), 'autorouting', 'on');

    % Log ONLY the 3 clean interfaces:
    %   (1) Rate Transition:1 (14-ch CarSim input U including road mu reference)
    %   (2) CarSim S-Function:1 (67-ch CarSim output Y)
    %   (3) PyTap_Python_Estimator:1 (10-ch live Python PyTorch estimates!)
    set_param(pa.Outport(1), 'DataLogging', 'on');
    set_param(pb.Outport(1), 'DataLogging', 'on');
    set_param(ph_py.Outport(1), 'DataLogging', 'on');

    sel = Simulink.SimulationData.ModelLoggingInfo(mdl);
    sel.LoggingMode = 'OverrideSignals';
    sel.Signals(1) = Simulink.SimulationData.SignalLoggingInfo(rt, 1);
    sel.Signals(2) = Simulink.SimulationData.SignalLoggingInfo(cs, 1);
    sel.Signals(3) = Simulink.SimulationData.SignalLoggingInfo(pyBlk, 1);
    set_param(mdl, 'DataLoggingOverride', sel);

    in = Simulink.SimulationInput(mdl);
    keys = fieldnames(params);
    for k = 1:numel(keys)
        in = in.setVariable(keys{k}, params.(keys{k}));
    end
    in = in.setModelParameter('SignalLogging', 'on', 'SignalLoggingName', 'logsout', ...
        'ReturnWorkspaceOutputs', 'on', 'SimulationMode', 'normal');

    fprintf('[CarSim 2024.1 + Simulink + Python-PyTorch] Starting LIVE co-simulation for case %s (%s) ...\n', ...
        cfg.caseID, cfg.runID);
    tStartWall = tic;
    out = sim(in);
    wallSec = toc(tStartWall);

    pyCalls = double(pyBridge.get_step_count());
    fprintf('[CoSim Finished] Wall time = %.2f s | Simulink samples = %d | Live Python 100Hz calls = %d\n', ...
        wallSec, numel(out.tout), pyCalls);

    % Verify CarSim 2024.1 LastRun_log.txt fresh completion!
    solverLog = fullfile(fileparts(cfg.work), 'LastRun_log.txt');
    logText = fileread(solverLog, 'Encoding', 'GB18030');
    assert(contains(logText, ['Run stopped at t = ' num2str(cfg.interval(2)) '. Stop time reached.']), ...
        'CarSim solver log did not report expected stop time!');

    % Unpack the 3 logged streams
    uSig = []; ySig = []; pSig = [];
    for idx = 1:out.logsout.numElements
        el = out.logsout.getElement(idx);
        bp = el.BlockPath.getBlock(1);
        if endsWith(bp, '/Rate Transition'), uSig = el;
        elseif endsWith(bp, '/CarSim S-Function'), ySig = el;
        elseif endsWith(bp, '/PyTap_Python_Estimator'), pSig = el;
        end
    end
    assert(~isempty(uSig) && ~isempty(ySig) && ~isempty(pSig), 'Missing one of the 3 logged co-sim signals.');

    [t_y, Y] = unpack_ts(ySig.Values, 67);
    [t_p, P_1khz] = unpack_ts(pSig.Values, 10);
    if isa(uSig.Values, 'timeseries')
        [t_u, U] = unpack_ts(uSig.Values, 14);
    else
        fkeys = fieldnames(uSig.Values);
        orig = regexprep(busNames(:), '[^A-Za-z0-9_]', '_');
        [~, mIdx] = ismember(orig, fkeys);
        fkeys = fkeys(mIdx);
        [t_u, ~] = unpack_ts(uSig.Values.(fkeys{1}), 1);
        U = zeros(numel(t_u), 14);
        for k = 1:14
            [~, vk] = unpack_ts(uSig.Values.(fkeys{k}), 1);
            U(:, k) = vk;
        end
    end

    % Extract exact 100 Hz ticks (1:10:end)
    idx100 = (1:10:numel(t_y))';
    t_100 = t_y(idx100);
    P_100 = P_1khz(idx100, :);
    Y_100 = Y(idx100, :);
    U_100 = U(idx100, :);

    beta_phys_deg = P_100(:, 1);
    mu_phys_4     = P_100(:, 2:5);
    beta_base_deg = P_100(:, 6);
    mu_base_4     = P_100(:, 7:10);

    beta_gt_deg = Y_100(:, 23);
    mu_gt_4     = U_100(:, channels.muXcols);
    vx_kph      = Y_100(:, 8);
    vm = (vx_kph / 3.6 >= 3.0) & ((t_100 - t_100(1)) >= 0.30);

    fprintf('=== [LIVE CarSim 2024.1 -> Simulink -> Python PyTorch Results: Case %s] ===\n', cfg.caseID);
    fprintf('  Pure Data-Driven Baseline : beta MAE = %.3f deg | 4-wheel mu MAE = %.4f\n', ...
        mean(abs(beta_base_deg(vm) - beta_gt_deg(vm))), mean(abs(mu_base_4(vm,:) - mu_gt_4(vm,:)), 'all'));
    fprintf('  Physics-Guided Proposed   : beta MAE = %.3f deg | 4-wheel mu MAE = %.4f\n', ...
        mean(abs(beta_phys_deg(vm) - beta_gt_deg(vm))), mean(abs(mu_phys_4(vm,:) - mu_gt_4(vm,:)), 'all'));

    caseIDStr = char(cfg.caseID);
    runIDStr = char(cfg.runID);
    save(outFile, 'caseIDStr', 'runIDStr', 'wallSec', 'pyCalls', ...
        't_100', 'Y_100', 'U_100', 'channels', ...
        'beta_gt_deg', 'mu_gt_4', 'beta_phys_deg', 'mu_phys_4', 'beta_base_deg', 'mu_base_4', '-v7');
    fprintf('Saved live co-simulation output to: %s\n', outFile);
end

function [t, X] = unpack_ts(ts, width)
    t = double(ts.Time(:));
    d = double(ts.Data);
    if ndims(d) == 3
        d = squeeze(d);
        if size(d, 1) == width && size(d, 2) == numel(t)
            d = d.';
        end
    end
    X = reshape(d, numel(t), width);
end

function vars = read_original_init_vars(zwrFile)
    zwrText = fileread(zwrFile);
    zwrStop = regexp(zwrText, '(?m)^[ \t]*Num_CarsimOutput\s*=\s*67\s*;', 'end', 'once');
    assert(~isempty(zwrStop), 'Initialization boundary not found in %s', zwrFile);
    zwrText = regexprep(zwrText(1:zwrStop), '(?m)^[ \t]*clear[ \t]*;', '');
    eval(zwrText);
    zwrNames = who;
    vars = struct();
    for zwrK = 1:numel(zwrNames)
        zwrKey = zwrNames{zwrK};
        if ~startsWith(zwrKey, 'zwr') && ~strcmp(zwrKey, 'ans')
            vars.(zwrKey) = eval(zwrKey);
        end
    end
end

function safe_close_unmodified(mdl)
    if bdIsLoaded(mdl)
        close_system(mdl, 0);
    end
end

function restore_env(prevDir, prevPath)
    cd(prevDir);
    path(prevPath);
end
