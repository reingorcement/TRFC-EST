function y = py_rc1_1khz_to_100hz_step(u)
% PY_RC1_1KHZ_TO_100HZ_STEP Simulink Interpreted MATLAB Function callback for RC1 Verification!
% Receives 12 onboard chassis signals from CarSim S-Function at 1 ms (1000 Hz):
%   u(1:8)  = [Steer_SW, AVz, Ax, Ay, AVy_L1..R2]
%   u(9:12) = [MY_DR_L1..R2] (aggregated inside Python bridge to single total torque T_tot in '1_total' mode!)
% Performs strictly causal 10-ms anti-alias boxcar averaging and invokes
% `rc1_simulink_bridge.step_rc1_bridge` at 100 Hz (every 10 ms), returning 16 channels!

    persistent ring10 tick_count last_y py_mod
    if isempty(tick_count)
        ring10 = zeros(10, 12);
        tick_count = 0;
        last_y = [0, 0.7, 0, 0.7, 0, 0.7, 1.0, 1.0, 0, 0.7, 0, 0.7, 0, 0.7, 1.0, 0.0];
        py_mod = py.importlib.import_module('rc1_simulink_bridge');
    end

    u_row = reshape(double(u(1:12)), 1, 12);
    tick_count = tick_count + 1;

    if tick_count == 1
        ring10 = repmat(u_row, 10, 1);
    else
        ring10 = [ring10(2:10, :); u_row];
    end

    if mod(tick_count - 1, 10) == 0
        if tick_count == 1
            u_avg = u_row;
        else
            u_avg = mean(ring10, 1);
        end
        res_py = py_mod.step_rc1_bridge(py.list(num2cell(u_avg)));
        last_y = double(res_py);
    end

    y = reshape(last_y, 16, 1);
end
