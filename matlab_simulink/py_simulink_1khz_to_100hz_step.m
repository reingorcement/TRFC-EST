function y = py_simulink_1khz_to_100hz_step(u)
% PY_SIMULINK_1KHZ_TO_100HZ_STEP Simulink Interpreted MATLAB Function callback.
% Receives ONLY the 12 onboard chassis CAN signals from CarSim S-Function at 1 ms (1000 Hz):
%   u(1:12) = [Steer_SW, AVz, Ax, Ay, AVy_L1..R2, MY_DR_L1..R2]
% Performs strictly causal 10-ms anti-alias boxcar averaging and invokes the
% Python PyTorch estimator (`python_simulink_bridge.step_bridge`) at 100 Hz (every 10 ms)!
% Outputs 10-element vector y:
%   y(1:5)  = [beta_phys_deg, mu_phys_FL, mu_phys_FR, mu_phys_RL, mu_phys_RR]
%   y(6:10) = [beta_base_deg, mu_base_FL, mu_base_FR, mu_base_RL, mu_base_RR]

    persistent ring10 tick_count last_y py_mod
    if isempty(tick_count)
        ring10 = zeros(10, 12);
        tick_count = 0;
        last_y = [0, 0.7, 0.7, 0.7, 0.7, 0, 0.7, 0.7, 0.7, 0.7];
        py_mod = py.importlib.import_module('python_simulink_bridge');
    end

    u_row = reshape(double(u(1:12)), 1, 12);
    tick_count = tick_count + 1;

    if tick_count == 1
        ring10 = repmat(u_row, 10, 1);
    else
        ring10 = [ring10(2:10, :); u_row];
    end

    % Trigger 100 Hz Python PyTorch inference at t = 0.000, 0.010, 0.020, ... (tick 1, 11, 21, ...)
    if mod(tick_count - 1, 10) == 0
        if tick_count == 1
            u_avg = u_row;
        else
            u_avg = mean(ring10, 1);
        end
        res_py = py_mod.step_bridge(py.list(num2cell(u_avg)));
        last_y = double(res_py);
    end

    y = reshape(last_y, 10, 1);
end
