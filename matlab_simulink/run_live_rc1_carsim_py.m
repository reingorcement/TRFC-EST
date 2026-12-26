function outFile = run_live_rc1_carsim_py(caseID, trialRow, torqueMode, pyExePath, outFile)
% RUN_LIVE_RC1_CARSIM_PY Live CarSim 2024.1 + Simulink + Python In-the-Loop Co-Simulation for RC1!
% Supports BOTH baseline cases ("5.1.2", "5.1.4") AND batch_v1 single-road control trials (e.g. S512-03 constant 0.80)!
% Never modifies any original .slx, .par, or .sim file on disk.

    thisDir = fileparts(mfilename('fullpath'));
    repoRoot = fileparts(thisDir);
    wsRoot = fileparts(repoRoot);
    zwrDir = fullfile(wsRoot, 'ZWR_Simulink_Collect');
    pySrcDir = fullfile(repoRoot, 'src');

    if nargin < 2, trialRow = []; end
    if nargin < 3 || isempty(torqueMode), torqueMode = '1_total'; end
    if nargin < 4 || isempty(pyExePath)
        pyExePath = 'D:\Miniconda3\envs\vision_est\python.exe';
    end
    if nargin < 5 || isempty(outFile)
        resDir = fullfile(repoRoot, 'results', 'live_carsim_rc1');
        if ~isfolder(resDir), mkdir(resDir); end
        tsStr = char(datetime('now', 'Format', 'yyyyMMdd_HHmmss'));
        outFile = fullfile(resDir, sprintf('LiveRC1_%s_%s.mat', erase(char(caseID), '.'), tsStr));
    end

    pe = pyenv;
    if pe.Status == "NotLoaded"
        pe = pyenv('Version', pyExePath, 'ExecutionMode', 'OutOfProcess');
    end
    fprintf('[PythonEnv] %s (Status=%s)\n', char(pe.Executable), char(pe.Status));

    if count(py.sys.path, pySrcDir) == 0
        insert(py.sys.path, int32(0), pySrcDir);
    end
    pyBridge = py.importlib.import_module('rc1_simulink_bridge');
    msg = char(pyBridge.init_rc1_bridge(repoRoot, torqueMode));
    fprintf('[RC1Bridge] %s\n', msg);
    clear py_rc1_1khz_to_100hz_step;

    oldDir = pwd;
    oldPath = path;
    resetEnvObj = onCleanup(@()restore_env(oldDir, oldPath));

    addpath(zwrDir, thisDir, '-begin');
    if ischar(trialRow) || isstring(trialRow)
        rk = string(trialRow);
        if strlength(rk) > 0
            csvPath = fullfile(zwrDir, '批采_v1_试次矩阵.csv');
            opts = detectImportOptions(csvPath, 'Encoding', 'UTF-8', 'TextType', 'string');
            opts = setvartype(opts, {'run_key','family','config_key','mu_pattern','stage','analysis_group','status','existing_mat'}, 'string');
            T_mat = readtable(csvPath, opts);
            idx_r = find(T_mat.run_key == rk, 1);
            assert(~isempty(idx_r), 'Trial run_key not found: %s', rk);
            trialRow = table2struct(T_mat(idx_r, :));
        else
            trialRow = [];
        end
    end

    [cfg, channels] = prepare_zwr_case(char(caseID), trialRow);
    if ~isfolder(cfg.work), mkdir(cfg.work); end
    localSim = fullfile(cfg.work, 'simfile.sim');
    copyfile(cfg.simfile, localSim);
    cd(cfg.work);
    addpath(cfg.codeDir, cfg.sourceDir, cfg.solverPath, thisDir, '-begin');

    assert(isequal(fileread(localSim), fileread(cfg.simfile)) && strcmpi(which('simfile.sim'), localSim), ...
        'simfile.sim mismatch in working folder.');
    assert(strcmpi(fileparts(which('vs_sf')), cfg.solverPath), 'Wrong CarSim S-Function solver path.');

    params = read_init_vars(cfg.initPath);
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

    scopes = find_system(mdl, 'LookUnderMasks', 'all', 'FollowLinks', 'off', 'BlockType', 'Scope', 'Commented', 'off');
    for r = 1:numel(scopes)
        if isempty(get_param(scopes{r}, 'PortHandles').Outport)
            set_param(scopes{r}, 'Commented', 'on');
        end
    end
    dupGoto = [mdl '/Road Estimation Algorithm/Goto9'];
    if ~isempty(find_system(mdl, 'SearchDepth', 2, 'Name', 'Goto9'))
        if strcmp(get_param(dupGoto, 'Commented'), 'on')
            set_param(dupGoto, 'GotoTag', 'theta_img_disabled_rc1');
        end
    end

    load_system('simulink');
    srBlks = find_system('simulink/Signal Routing', 'SearchDepth', 1);
    selSrc = srBlks{find(contains(srBlks, 'Selector') & ~contains(srBlks, 'Bus'), 1)};
    udBlks = find_system('simulink/User-Defined Functions', 'SearchDepth', 1);
    interpSrc = udBlks{find(contains(udBlks, 'Interpreted'), 1)};

    selBlk = [mdl '/RC1Tap_CAN_Selector'];
    pyBlk  = [mdl '/RC1Tap_Python_Engine'];
    add_block(selSrc, selBlk, ...
        'InputPortWidth', '67', ...
        'IndexOptions', 'Index vector (dialog)', ...
        'Indices', '[21 9 11 12 13 14 15 16 17 18 19 20]', ...
        'Position', [950, 40, 1000, 90]);

    add_block(interpSrc, pyBlk, ...
        'MATLABFcn', 'py_rc1_1khz_to_100hz_step', ...
        'OutputDimensions', '16', ...
        'Output1D', 'on', ...
        'SampleTime', '0.001', ...
        'Position', [1040, 40, 1150, 90]);

    ph_sel = get_param(selBlk, 'PortHandles');
    ph_py  = get_param(pyBlk,  'PortHandles');
    add_line(mdl, pb.Outport(1), ph_sel.Inport(1), 'autorouting', 'on');
    add_line(mdl, ph_sel.Outport(1), ph_py.Inport(1), 'autorouting', 'on');

    set_param(pa.Outport(1), 'DataLogging', 'on');
    set_param(pb.Outport(1), 'DataLogging', 'on');
    set_param(ph_py.Outport(1), 'DataLogging', 'on');

    selLog = Simulink.SimulationData.ModelLoggingInfo(mdl);
    selLog.LoggingMode = 'OverrideSignals';
    selLog.Signals(1) = Simulink.SimulationData.SignalLoggingInfo(rt, 1);
    selLog.Signals(2) = Simulink.SimulationData.SignalLoggingInfo(cs, 1);
    selLog.Signals(3) = Simulink.SimulationData.SignalLoggingInfo(pyBlk, 1);
    set_param(mdl, 'DataLoggingOverride', selLog);

    in = Simulink.SimulationInput(mdl);
    if ~isempty(trialRow)
        [in, params] = apply_zwr_trial(in, params, cfg);
    end
    pKeys = fieldnames(params);
    for k = 1:numel(pKeys)
        in = in.setVariable(pKeys{k}, params.(pKeys{k}));
    end
    in = in.setModelParameter('SignalLogging', 'on', 'SignalLoggingName', 'logsout', ...
        'ReturnWorkspaceOutputs', 'on', 'SimulationMode', 'normal');

    fprintf('[LiveCarSim-RC1] Starting CarSim 2024.1 + Simulink + Python 100Hz simulation (%s, torque=%s) ...\n', char(caseID), char(torqueMode));
    tStart = tic;
    out = sim(in);
    simWall = toc(tStart);

    eU = find_log_elem(out.logsout, 'Rate Transition');
    eY = find_log_elem(out.logsout, 'CarSim S-Function');
    eP = find_log_elem(out.logsout, 'RC1Tap_Python_Engine');

    t_raw = double(eY.Values.Time(:));
    Y_raw = squeeze_2d(eY.Values.Data, numel(t_raw));
    U_raw = squeeze_2d(eU.Values.Data, numel(t_raw));
    P_raw = squeeze_2d(eP.Values.Data, numel(t_raw));

    idx100 = 1:10:numel(t_raw);
    t_100 = t_raw(idx100);
    P_100 = P_raw(idx100, :);
    U_100 = U_raw(idx100, :);
    Y_100 = zeros(numel(idx100), size(Y_raw, 2));
    Y_100(1, :) = Y_raw(1, :);
    for k = 2:numel(idx100)
        ie = idx100(k);
        Y_100(k, :) = mean(Y_raw(max(1, ie - 9):ie, :), 1);
    end

    outNames = upper(string(channels.output(:)));
    inNames  = upper(string(channels.input(:)));
    i_bt  = find(outNames == "BETA", 1);
    i_mux = [find(inNames=="IMP_MUX_L1",1), find(inNames=="IMP_MUX_R1",1), find(inNames=="IMP_MUX_L2",1), find(inNames=="IMP_MUX_R2",1)];

    beta_gt_deg = Y_100(:, i_bt);
    mu_gt_4     = U_100(:, i_mux);

    save(outFile, 'caseID', 'torqueMode', 'simWall', 't_100', 'Y_100', 'U_100', 'P_100', ...
        'beta_gt_deg', 'mu_gt_4', 'channels');
    fprintf('[LiveCarSim-RC1] Finished in %.2f s -> saved %s\n', simWall, outFile);
end

function restore_env(oldDir, oldPath)
    cd(oldDir);
    path(oldPath);
end

function safe_close_unmodified(mdl)
    if bdIsLoaded(mdl)
        close_system(mdl, 0);
    end
end

function s = read_init_vars(initPath)
    code = fileread(initPath);
    lines = splitlines(string(code));
    keep = ~contains(lines, ["clear", "clc", "close all"]);
    eval(join(lines(keep), newline));
     clear code lines keep initPath;
    vars = whos;
    s = struct();
    for i = 1:numel(vars)
        s.(vars(i).name) = eval(vars(i).name);
    end
end

function el = find_log_elem(logsout, blkSubstr)
    el = [];
    for i = 1:logsout.numElements
        cand = logsout.getElement(i);
        bp = cand.BlockPath.getBlock(1);
        if contains(bp, blkSubstr)
            el = cand;
            return;
        end
    end
    error('Missing logged signal for %s', blkSubstr);
end

function M = squeeze_2d(arr, nSteps)
    sz = size(arr);
    if numel(sz) == 2
        if sz(1) == nSteps, M = double(arr); else, M = double(arr'); end
    else
        M = reshape(double(arr), [], nSteps)';
    end
end
