classdef JointEstimatorMATLAB < handle
    % JOINTESTIMATORMATLAB Pure-MATLAB 100 Hz Causal Online Joint Estimator
    % Bit-exact pure-MATLAB implementation of KnowledgeGuidedJointEstimator (PyTorch -> .mat weights).
    % Zero Deep Learning Toolbox or Python DLL dependency required inside MATLAB / Simulink!
    %
    % Strictly uses ONLY 12 onboard chassis CAN channels at 100 Hz (dt = 0.01 s):
    %   steer_sw_deg, avz_degps, ax_g, ay_g, avy_rpm(1x4), my_dr_nm(1x4)

    properties
        W           % Struct loaded from *_matlab.mat
        use_phys    % logical
        use_bias    % logical
        use_film    % logical
        D           % hidden dimension (64)
        win_len = 100
        initialized = false

        % Online causal filter states
        prev_delta_sw = 0
        d_delta_sw = 0
        prev_r = 0
        dr = 0
        prev_omega = zeros(1, 4)
        d_omega = zeros(1, 4)
        vx_hat = 1.0
        vy_kin = 0.0

        % 1.0 s (100-step) causal feature ring buffers
        buf_raw
        buf_pmu
        buf_pbt
        mu_hold = []
        seen_obs = false(1, 4)
    end

    methods
        function obj = JointEstimatorMATLAB(mat_weight_path)
            obj.W = load(mat_weight_path);
            obj.use_phys = logical(obj.W.use_phys_features);
            obj.use_bias = logical(obj.W.use_obs_bias);
            obj.use_film = logical(obj.W.use_film);
            obj.D = double(obj.W.d_model);
            obj.initialized = false;
        end

        function reset(obj)
            obj.initialized = false;
        end

        function out = step(obj, steer_sw_deg, avz_degps, ax_g, ay_g, avy_rpm_4, my_dr_nm_4)
            g0 = double(obj.W.veh_g);
            delta_sw = deg2rad(double(steer_sw_deg));
            r = deg2rad(double(avz_degps));
            ax = double(ax_g) * g0;
            ay = double(ay_g) * g0;
            omega = reshape(double(avy_rpm_4), 1, 4) * (pi / 30.0);
            tm = reshape(double(my_dr_nm_4), 1, 4);

            if ~obj.initialized
                obj.prev_delta_sw = delta_sw;
                obj.d_delta_sw = 0.0;
                obj.prev_r = r;
                obj.dr = 0.0;
                obj.prev_omega = omega;
                obj.d_omega = zeros(1, 4);
                y_off = [0.5 * double(obj.W.veh_tf), -0.5 * double(obj.W.veh_tf), ...
                         0.5 * double(obj.W.veh_tr), -0.5 * double(obj.W.veh_tr)];
                v_rim0 = double(obj.W.veh_re) * omega + y_off * r;
                obj.vx_hat = max(median(v_rim0), 1.0);
                obj.vy_kin = 0.0;

                [xr, xpm, xpb, s_mu] = obj.compute_frame_features(delta_sw, r, ax, ay, omega, tm, true);
                obj.buf_raw = repmat(xr, obj.win_len, 1);
                obj.buf_pmu = repmat(xpm, obj.win_len, 1);
                obj.buf_pbt = repmat(xpb, obj.win_len, 1);
                obj.mu_hold = [];
                obj.seen_obs = false(1, 4);
                obj.initialized = true;
            else
                [xr, xpm, xpb, s_mu] = obj.compute_frame_features(delta_sw, r, ax, ay, omega, tm, false);
                obj.buf_raw = [obj.buf_raw(2:end, :); xr];
                obj.buf_pmu = [obj.buf_pmu(2:end, :); xpm];
                obj.buf_pbt = [obj.buf_pbt(2:end, :); xpb];
            end

            [beta_rad, mu_4_net, attn_w] = obj.forward_window(obj.buf_raw, obj.buf_pmu, obj.buf_pbt);
            if obj.use_phys
                s_rec = max(obj.buf_pmu(86:100, 25:28), [], 1);
                if isempty(obj.mu_hold)
                    obj.mu_hold = mu_4_net;
                end
                for i = 1:4
                    if s_rec(i) >= 0.035
                        obj.seen_obs(i) = true;
                    end
                    if ~obj.seen_obs(i)
                        obj.mu_hold(i) = mu_4_net(i);
                    else
                        g_obs = min(max((s_rec(i) - 0.025) / 0.085, 0.0), 1.0);
                        if s_rec(i) >= 0.11
                            au = 0.85 * g_obs;
                        else
                            au = 0.35 * g_obs;
                        end
                        obj.mu_hold(i) = (1.0 - au) * obj.mu_hold(i) + au * mu_4_net(i);
                    end
                end
                mu_4 = obj.mu_hold;
            else
                mu_4 = mu_4_net;
            end
            out.beta_deg = rad2deg(beta_rad);
            out.mu_4wheel = mu_4;
            out.vx_hat_mps = obj.vx_hat;
            out.s_mu_4wheel = s_mu;
            out.attn_weights = attn_w;
        end

        function [xr, xpm, xpb, s_mu] = compute_frame_features(obj, delta_sw, r, ax, ay, omega, tm, first_step)
            dt = double(obj.W.veh_dt);
            m = double(obj.W.veh_mass);
            iz = double(obj.W.veh_iz);
            lf = double(obj.W.veh_lf);
            lr = double(obj.W.veh_lr);
            L = double(obj.W.veh_wheelbase);
            tf = double(obj.W.veh_tf);
            tr = double(obj.W.veh_tr);
            hg = double(obj.W.veh_hg);
            re = double(obj.W.veh_re);
            iw = double(obj.W.veh_iw);
            i_s = double(obj.W.veh_steer_ratio);
            c_rr = double(obj.W.veh_c_rr);
            g0 = double(obj.W.veh_g);

            if ~first_step
                obj.d_delta_sw = 0.65 * obj.d_delta_sw + 0.35 * ((delta_sw - obj.prev_delta_sw) / dt);
                obj.prev_delta_sw = delta_sw;
                obj.dr = 0.75 * obj.dr + 0.25 * ((r - obj.prev_r) / dt);
                obj.prev_r = r;
                obj.d_omega = 0.70 * obj.d_omega + 0.30 * ((omega - obj.prev_omega) / dt);
                obj.prev_omega = omega;
            end

            delta_f = delta_sw / i_s;
            deltas = [delta_f, delta_f, 0.0, 0.0];

            fz_fl = m*g0*(lr/(2*L)) - m*ax*(hg/(2*L)) - m*ay*(hg*lr/(L*tf));
            fz_fr = m*g0*(lr/(2*L)) - m*ax*(hg/(2*L)) + m*ay*(hg*lr/(L*tf));
            fz_rl = m*g0*(lf/(2*L)) + m*ax*(hg/(2*L)) - m*ay*(hg*lf/(L*tr));
            fz_rr = m*g0*(lf/(2*L)) + m*ax*(hg/(2*L)) + m*ay*(hg*lf/(L*tr));
            fz = min(max([fz_fl, fz_fr, fz_rl, fz_rr], 250.0), 9500.0);

            fx_hat = (tm - iw * obj.d_omega - c_rr * re * fz) / re;

            fxf_sum = fx_hat(1) + fx_hat(2);
            mz_fx = 0.5*tf*(fx_hat(2) - fx_hat(1))*cos(delta_f) + 0.5*tr*(fx_hat(4) - fx_hat(3)) + lf*fxf_sum*sin(delta_f);
            cos_df = max(cos(delta_f), 0.85);
            fy_f_inv = (lr*(m*ay - fxf_sum*sin(delta_f)) + (iz*obj.dr - mz_fx)) / (L * cos_df);
            fy_r_inv = (lf*(m*ay - fxf_sum*sin(delta_f)) - (iz*obj.dr - mz_fx)) / L;

            y_off = [0.5*tf, -0.5*tf, 0.5*tr, -0.5*tr];
            x_off = [lf, lf, -lr, -lr];

            if ~first_step
                fz_g = double(obj.W.tire_fz_grid(:)');
                ck_g = double(obj.W.tire_c_kappa_fz(:)');
                ck_t = interp1(fz_g, ck_g, min(max(fz, fz_g(1)), fz_g(end)), 'linear');
                kap_nom = min(max(fx_hat ./ max(ck_t, 2e4), -0.05), 0.05);
                v_cand = (re * omega ./ (1.0 + kap_nom)) .* cos(deltas) + y_off * r;

                util_x_t = abs(fx_hat) ./ fz;
                spin_pen = abs(re * obj.d_omega - ax) / 3.0;
                w_anc = exp(-4.5 * util_x_t - 1.8 * spin_pen);
                w_anc = w_anc / (sum(w_anc) + 1e-8);
                vx_anchor = sum(w_anc .* v_cand);

                alpha_v = 0.18 * exp(-5.0 * max(0.0, min(util_x_t) - 0.08) - 2.0 * max(0.0, min(spin_pen) - 0.25));
                alpha_v = min(max(alpha_v, 0.008), 0.18);
                vx_pred = obj.vx_hat + (ax + obj.vy_kin * r) * dt;
                obj.vx_hat = max(1.0, (1.0 - alpha_v) * vx_pred + alpha_v * vx_anchor);

                sf = exp(-((ay / 0.6)^2 + (r / 0.05)^2));
                leak = 0.12 + 2.20 * sf;
                obj.vy_kin = (1.0 - leak * dt) * obj.vy_kin + (ay - obj.vx_hat * r) * dt;
                obj.vy_kin = min(max(obj.vy_kin, -0.45 * obj.vx_hat), 0.45 * obj.vx_hat);
            end

            beta_kin = atan2(obj.vy_kin, max(obj.vx_hat, 1.5));
            vx_w = obj.vx_hat - y_off * r;
            vy_w = obj.vy_kin + x_off * r;
            v_long_w = max(vx_w .* cos(deltas) + vy_w .* sin(deltas), 1.0);
            v_lat_w = -vx_w .* sin(deltas) + vy_w .* cos(deltas);

            lam = min(max((re * omega - v_long_w) ./ v_long_w, -0.65), 0.65);
            alp0 = min(max(atan2(v_lat_w, v_long_w), -deg2rad(24.0)), deg2rad(24.0));

            % Tire table lookup at mu_ref = 1.0
            [fx_ref, dtfx] = obj.interp_tire(double(obj.W.tire_fx_table), double(obj.W.tire_dfx_dk_table), abs(lam), 0.005, 1.0, fz);
            fx_ref = tanh(lam / 1e-3) .* fx_ref;
            [fy_mag, dtfy] = obj.interp_tire(double(obj.W.tire_fy_table), double(obj.W.tire_dfy_da_table), abs(alp0), deg2rad(0.5), deg2rad(25.0), fz);
            fy_ref = -tanh(alp0 / 1e-3) .* fy_mag;

            fz_safe = max(fz, 400.0);
            sx = min(max(abs(abs(fx_ref) - abs(lam) .* dtfx) ./ fz_safe, 0.0), 1.15);
            sy = min(max(abs(fy_mag - abs(alp0) .* dtfy) ./ fz_safe, 0.0), 1.15);
            s_mu = min(max(sx + sy, 0.0), 1.20);

            dfx_norm = min(max((fx_hat - fx_ref) ./ fz, -1.5), 1.5);
            fy_f_ref = fy_ref(1) + fy_ref(2);
            fy_r_ref = fy_ref(3) + fy_ref(4);
            fz_f_sum = fz(1) + fz(2);
            fz_r_sum = fz(3) + fz(4);
            dfy_fn = min(max((fy_f_inv - fy_f_ref) / fz_f_sum, -1.5), 1.5);
            dfy_rn = min(max((fy_r_inv - fy_r_ref) / fz_r_sum, -1.5), 1.5);
            dfy_w = [dfy_fn, dfy_fn, dfy_rn, dfy_rn];

            imp_mux = min(max(abs(fx_hat) ./ (abs(fx_ref) + 80.0), 0.0), 1.35);
            imp_muy_f = min(max(abs(fy_f_inv) / (abs(fy_f_ref) + 160.0), 0.0), 1.35);
            imp_muy_r = min(max(abs(fy_r_inv) / (abs(fy_r_ref) + 160.0), 0.0), 1.35);
            imp_muy = [imp_muy_f, imp_muy_f, imp_muy_r, imp_muy_r];

            mu_ux = min(max(abs(fx_hat) ./ fz, 0.0), 1.30);
            mu_uyf = min(max(abs(fy_f_inv) / fz_f_sum, 0.0), 1.30);
            mu_uyr = min(max(abs(fy_r_inv) / fz_r_sum, 0.0), 1.30);
            mu_util = min(max(hypot(mu_ux, [mu_uyf, mu_uyf, mu_uyr, mu_uyr]), 0.0), 1.35);

            xr = [delta_sw, obj.d_delta_sw, r, ax/g0, ay/g0, omega*re/20.0, tm/200.0];
            xpm = [fz/4000.0, fx_hat/3000.0, lam*5.0, dfx_norm, dfy_w, mu_util, s_mu, imp_mux, imp_muy];
            xpb = [obj.vx_hat/25.0, delta_f*5.0, (ay - obj.vx_hat*r)/g0, beta_kin*5.0, ...
                   r - (obj.vx_hat*tan(delta_f))/L, obj.dr/5.0, fy_f_inv/6000.0, fy_r_inv/6000.0, ...
                   (fz(2)-fz(1))/4000.0, mean(sy)];
        end

        function [val, dval] = interp_tire(~, tbl, dtbl, u, u_step, u_max, fz)
            u_c = min(max(u, 0.0), u_max - 1e-6);
            fz_c = min(max(fz, 1500.0), 8500.0 - 1e-3);
            iu_f = u_c / u_step;
            ifz_f = (fz_c - 1500.0) / 1000.0;
            iu0 = min(max(floor(iu_f), 0), size(tbl, 1) - 2);
            ifz0 = min(max(floor(ifz_f), 0), size(tbl, 2) - 2);
            wu = iu_f - iu0;
            wfz = ifz_f - ifz0;
            r0 = iu0 + 1; r1 = iu0 + 2;
            c0 = ifz0 + 1; c1 = ifz0 + 2;
            val = zeros(1, 4); dval = zeros(1, 4);
            for i = 1:4
                val(i) = (1-wu(i))*((1-wfz(i))*tbl(r0(i),c0(i)) + wfz(i)*tbl(r0(i),c1(i))) + ...
                         wu(i)*((1-wfz(i))*tbl(r1(i),c0(i)) + wfz(i)*tbl(r1(i),c1(i)));
                dval(i) = (1-wu(i))*((1-wfz(i))*dtbl(r0(i),c0(i)) + wfz(i)*dtbl(r0(i),c1(i))) + ...
                          wu(i)*((1-wfz(i))*dtbl(r1(i),c0(i)) + wfz(i)*dtbl(r1(i),c1(i)));
                if fz(i) < 1500.0
                    sc = min(max(fz(i) / 1500.0, 0.05), 1.0);
                    val(i) = val(i) * sc;
                end
            end
        end

        function [beta_rad, mu_4, attn_avg] = forward_window(obj, x_raw, x_pmu, x_pbt)
            % 1. 3 parallel causal Conv1d + GRU streams over W=100
            sh_c = obj.causal_conv_block(x_raw, 'sh_conv1', 1);
            sh_c = obj.causal_conv_block(sh_c,  'sh_conv2', 2);
            sh_h = obj.run_gru(sh_c, 'sh_gru');

            if obj.use_phys
                in_mu = [x_raw(:, 6:13), x_pmu];
                in_bt = [x_raw(:, 1:5),  x_pbt];
            else
                in_mu = x_raw;
                in_bt = x_raw;
            end
            mu_c = obj.causal_conv_block(in_mu, 'mu_conv1', 1);
            mu_c = obj.causal_conv_block(mu_c,  'mu_conv2', 2);
            mu_h = obj.run_gru(mu_c, 'mu_gru');

            bt_c = obj.causal_conv_block(in_bt, 'bt_conv1', 1);
            bt_c = obj.causal_conv_block(bt_c,  'bt_conv2', 2);
            bt_h = obj.run_gru(bt_c, 'bt_gru');

            % 2. Tokens at t = end (100)
            t_mu_s = mean(mu_c(81:100, :), 1);
            t_mu_m = mean(mu_c(51:100, :), 1);
            t_mu_l = mu_h(100, :);
            t_sh_s = mean(sh_c(76:100, :), 1);
            t_sh_l = sh_h(100, :);
            t_bt_g = 0.5 * (bt_c(100, :) + bt_h(100, :));

            ext = squeeze(double(obj.W.w_extero_placeholder)); % (3, D)
            tokens = [t_mu_s; t_mu_m; t_mu_l; t_sh_s; t_sh_l; t_bt_g; ext]; % (9, D)

            q_mu = obj.linear([t_mu_l, t_sh_l], 'q_mu_proj');
            q_bt = obj.linear([t_bt_g, t_sh_l], 'q_bt_proj');
            queries = [q_mu; q_bt]; % (2, D)

            % 3. Cross-Attention with M_mask & B_phys(S_mu)
            qn = obj.layernorm(queries, 'cross_attn__norm_q');
            kn = obj.layernorm(tokens,  'cross_attn__norm_kv');
            q_all = obj.linear(qn, 'cross_attn__q_proj'); % (2, 64)
            k_all = obj.linear(kn, 'cross_attn__k_proj'); % (9, 64)
            v_all = obj.linear(kn, 'cross_attn__v_proj'); % (9, 64)

            obs_bias = zeros(4, 2, 9);
            if obj.use_phys && obj.use_bias
                s_seq = x_pmu(:, 25:28);
                u_seq = x_pmu(:, 21:24);
                df_seq = abs(x_pmu(:, 13:16)) + abs(x_pmu(:, 17:20));
                s_sh = mean(s_seq(86:100, :), 1);
                s_lg = mean(s_seq, 1);
                s_mx = max(s_seq, [], 1);
                df_jmp = mean(mean(df_seq(86:100, :), 1) - mean(df_seq(21:100, :), 1));
                obs_st = [mean(s_sh), max(s_sh), mean(abs(s_sh - s_lg)), mean(s_mx), df_jmp, max(u_seq(100, :))];

                b1 = obj.gelu(obj.linear(obs_st, 'cross_attn__bias_net__0'));
                b2 = 1.5 * tanh(obj.linear(b1, 'cross_attn__bias_net__2')); % (1, 72)
                % Reshape matching PyTorch view(1, 4, 2, 9) (row-major!)
                b_learn = permute(reshape(b2, [9, 2, 4]), [3, 2, 1]);
                prior = zeros(4, 2, 9);
                prior(:, 1, 1) = 1.5 * (obs_st(1) + 1.2 * obs_st(3) - 0.18);
                prior(:, 1, 3) = 1.2 * (0.25 - obs_st(1) - 0.8 * obs_st(3));
                prior(:, 1, 5) = 0.8 * (0.25 - obs_st(1));
                obs_bias = prior + b_learn;
            end

            H = 4; Dh = obj.D / H;
            ctx = zeros(2, obj.D);
            attn_heads = zeros(H, 2, 9);
            m_mask = [zeros(1, 6), -1e9, -1e9, -1e9];
            for h = 1:H
                cols = ((h-1)*Dh + 1):(h*Dh);
                qh = q_all(:, cols);
                kh = k_all(:, cols);
                vh = v_all(:, cols);
                lg = (qh * kh') / sqrt(Dh) + repmat(m_mask, 2, 1) + squeeze(obs_bias(h, :, :));
                lg_max = max(lg, [], 2);
                ex = exp(lg - lg_max);
                ah = ex ./ sum(ex, 2);
                attn_heads(h, :, :) = ah;
                ctx(:, cols) = ah * vh;
            end
            attn_avg = squeeze(mean(attn_heads, 1));
            h_fus = obj.layernorm(queries + obj.linear(ctx, 'cross_attn__out_proj'), 'cross_attn__norm_out');

            % 4. FiLM modulation
            if obj.use_phys && obj.use_film
                s_seq = x_pmu(:, 25:28);
                c_phys = [mean(s_seq(86:100, :), 1), max(s_seq, [], 1), x_pmu(100, 21:24), x_pmu(100, 13:16), x_pmu(100, 17:20)];
                c_in = [c_phys, zeros(1, 8)];
                f1 = obj.gelu(obj.linear(c_in, 'film__mlp__0'));
                gb = obj.linear(f1, 'film__mlp__2'); % (1, 256) -> PyTorch view(2, 2, 64)
                gb_r = permute(reshape(gb, [obj.D, 2, 2]), [3, 2, 1]); % (query 1..2, gamma/b 1..2, D)
                gam = 0.65 * tanh(squeeze(gb_r(:, 1, :)));
                bsh = squeeze(gb_r(:, 2, :));
                h_tilde = (1.0 + gam) .* h_fus + bsh;
            else
                h_tilde = h_fus;
            end

            h_mu = h_tilde(1, :);
            h_bt = h_tilde(2, :);

            % 5. Wheel-equivariant 4-wheel adhesion head (with 3-ch longitudinal axle-partner contrast)
            eye4 = eye(4);
            pIdx = [2, 1, 4, 3];
            if ~obj.use_phys
                ws = x_raw(:, 6:9);
                wsd = ws - mean(ws, 2);
                wt = x_raw(:, 10:13);
                ms_w = [mean(ws(81:100,:),1)', mean(wt(81:100,:),1)', mean(wsd(81:100,:),1)'];
                ml_w = [mean(ws,1)', mean(wt,1)', mean(wsd,1)'];
                ws_pdiff = ms_w(:, 1) - ms_w(pIdx, 1);
                w_loc = [ms_w, ml_w, ws_pdiff, eye4]; % (4, 11)
            else
                % Reshape x_pmu (100, 36) -> 9 groups of 4 wheels -> (100, 4, 9)
                pw = permute(reshape(x_pmu', [4, 9, 100]), [3, 1, 2]); % (100, 4, 9)
                ms_w = squeeze(mean(pw(81:100, :, :), 1)); % (4, 9)
                ml_w = squeeze(mean(pw, 1));               % (4, 9)
                sw = max(pw(:, :, 7), 0.0) + 1e-3;         % (100, 4)
                wn = sw ./ (sum(sw, 1) + 1e-6);
                mo_w = squeeze(sum(pw .* repmat(wn, [1, 1, 9]), 1)); % (4, 9)
                cIdx = [3, 4, 8]; % 1-based [lambda, dfx, imp_mux]
                p_con = mo_w(:, cIdx) - mo_w(pIdx, cIdx);  % (4, 3)
                w_loc = [ms_w, ml_w, mo_w, p_con, eye4];   % (4, 34)
            end
            wh_in = [repmat(h_mu, 4, 1), w_loc];
            wh1 = obj.gelu(obj.linear(wh_in, 'wheel_head__0'));
            wh2 = obj.gelu(obj.linear(wh1,   'wheel_head__2'));
            mu_lg = obj.linear(wh2, 'wheel_head__4')';
            mu_4 = 0.08 + 1.07 ./ (1.0 + exp(-mu_lg));

            % 6. Coupled CG Sideslip Head
            if obj.use_phys
                mc_in = [mu_4, x_pmu(100, 25:28)];
            else
                mc_in = mu_4;
            end
            mu_emb = obj.gelu(obj.linear(mc_in, 'mu_to_beta__0'));
            sh_inst = 0.5 * (t_sh_l + bt_c(100, :));
            bh1 = obj.gelu(obj.linear([h_bt, sh_inst, mu_emb], 'beta_head__0'));
            bh2 = obj.gelu(obj.linear(bh1, 'beta_head__2'));
            b_raw = obj.linear(bh2, 'beta_head__4');

            b_max = deg2rad(25.0);
            if obj.use_phys
                b_kin = x_pbt(100, 4) / 5.0;
                beta_rad = b_max * tanh((0.35 * b_kin + b_raw) / b_max);
            else
                beta_rad = b_max * tanh(b_raw / b_max);
            end
        end

        function y = causal_conv_block(obj, x, prefix, dilation)
            % x: (T, Cin), PyTorch conv weight: (Cout, Cin, K)
            W_c = double(obj.W.(['w_' prefix '__conv__weight']));
            b_c = double(obj.W.(['w_' prefix '__conv__bias']));
            b_c = reshape(b_c, 1, []);
            [Cout, ~, K] = size(W_c);
            pad = (K - 1) * dilation;
            xp = [zeros(pad, size(x, 2)); x];
            T = size(x, 1);
            y = repmat(b_c, T, 1);
            for k = 1:K
                Wk = squeeze(W_c(:, :, k)); % (Cout, Cin)
                idx = (1:T) + (k - 1) * dilation;
                y = y + xp(idx, :) * Wk';
            end
            y = obj.gelu(obj.layernorm(y, [prefix '__norm']));
        end

        function h_seq = run_gru(obj, x, prefix)
            W_ih = double(obj.W.(['w_' prefix '__weight_ih_l0']));
            W_hh = double(obj.W.(['w_' prefix '__weight_hh_l0']));
            b_ih = reshape(double(obj.W.(['w_' prefix '__bias_ih_l0'])), 1, []);
            b_hh = reshape(double(obj.W.(['w_' prefix '__bias_hh_l0'])), 1, []);
            T = size(x, 1);
            D_h = obj.D;
            h = zeros(1, D_h);
            h_seq = zeros(T, D_h);
            gi_all = x * W_ih' + repmat(b_ih, T, 1);
            for t = 1:T
                gi = gi_all(t, :);
                gh = h * W_hh' + b_hh;
                r_g = 1.0 ./ (1.0 + exp(-(gi(1:D_h) + gh(1:D_h))));
                z_g = 1.0 ./ (1.0 + exp(-(gi(D_h+1:2*D_h) + gh(D_h+1:2*D_h))));
                n_g = tanh(gi(2*D_h+1:3*D_h) + r_g .* gh(2*D_h+1:3*D_h));
                h = (1.0 - z_g) .* n_g + z_g .* h;
                h_seq(t, :) = h;
            end
        end

        function y = linear(obj, x, prefix)
            W_l = double(obj.W.(['w_' prefix '__weight']));
            b_l = reshape(double(obj.W.(['w_' prefix '__bias'])), 1, []);
            y = x * W_l' + repmat(b_l, size(x, 1), 1);
        end

        function y = layernorm(obj, x, prefix)
            g = reshape(double(obj.W.(['w_' prefix '__weight'])), 1, []);
            b = reshape(double(obj.W.(['w_' prefix '__bias'])), 1, []);
            mu = mean(x, 2);
            xc = x - mu;
            vr = mean(xc .^ 2, 2);
            y = (xc ./ sqrt(vr + 1e-5)) .* g + b;
        end

        function y = gelu(~, x)
            y = 0.5 * x .* (1.0 + erf(x / sqrt(2.0)));
        end
    end
end
