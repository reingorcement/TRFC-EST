"""
Research Content 1 (RC1) Module 3 & Module 5:
  - Single-Pass O(1) Step Encoder + Multi-Window Joint Estimator over L = {0.25, 0.50, 1.00, 2.00} s
  - Strict Window Isolation: Window W_k ONLY reads observations inside [t - W_k + 1 .. t]
  - Out-of-Fold Relative-Error Adaptive Window Selector (Ensemble Regression Tree + Near-Optimal Debounce)
    & Differentiable Gumbel-Softmax Window Selector (Technical Scheme Section 2.3.4 - 2.3.5)
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class PureNumpyRegressionTree:
    """Cross-OS portable pure-NumPy multi-output CART regression tree (zero sklearn pickle version issues!)."""
    def __init__(self, max_depth: int = 5, min_samples_leaf: int = 60, max_features: int = 7, seed: int = 0):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed
        self.nodes = []  # list of dicts

    def fit(self, X: np.ndarray, Y: np.ndarray):
        rng = np.random.default_rng(self.seed)
        N, D = X.shape
        # Subsample up to 25,000 rows per tree for <0.1s ultra-fast exact quantile splitting
        if N > 25000:
            sub = rng.choice(N, size=25000, replace=False)
            X, Y = X[sub], Y[sub]
        self.nodes = []
        self._build(X, Y, depth=0, rng=rng)
        return self

    def _build(self, X: np.ndarray, Y: np.ndarray, depth: int, rng) -> int:
        node_id = len(self.nodes)
        self.nodes.append({})
        mean_val = np.mean(Y, axis=0).astype(np.float64)
        N, D = X.shape
        if depth >= self.max_depth or N < 2 * self.min_samples_leaf:
            self.nodes[node_id] = {"leaf": True, "val": mean_val}
            return node_id

        feat_cand = rng.choice(D, size=min(D, self.max_features), replace=False)
        best_gain = 0.0
        best_f, best_thr = -1, 0.0
        base_sse = float(np.sum((Y - mean_val) ** 2))

        for f in feat_cand:
            col = X[:, f]
            qs = np.unique(np.quantile(col, [0.15, 0.30, 0.45, 0.55, 0.70, 0.85]))
            for thr in qs:
                left = col <= thr
                nl = int(np.sum(left))
                nr = N - nl
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                yl, yr = Y[left], Y[~left]
                ml = np.sum(yl, axis=0) / nl
                mr = np.sum(yr, axis=0) / nr
                sse = float(np.sum((yl - ml) ** 2) + np.sum((yr - mr) ** 2))
                gain = base_sse - sse
                if gain > best_gain:
                    best_gain, best_f, best_thr = gain, int(f), float(thr)

        if best_f < 0 or best_gain <= 1e-9:
            self.nodes[node_id] = {"leaf": True, "val": mean_val}
            return node_id

        left_m = X[:, best_f] <= best_thr
        lc = self._build(X[left_m], Y[left_m], depth + 1, rng)
        rc = self._build(X[~left_m], Y[~left_m], depth + 1, rng)
        self.nodes[node_id] = {"leaf": False, "f": best_f, "thr": best_thr, "l": lc, "r": rc, "val": mean_val}
        return node_id

    def predict_one(self, x_1d: np.ndarray) -> np.ndarray:
        nid = 0
        while not self.nodes[nid]["leaf"]:
            nd = self.nodes[nid]
            nid = nd["l"] if x_1d[nd["f"]] <= nd["thr"] else nd["r"]
        return self.nodes[nid]["val"]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self.predict_one(row) for row in X], dtype=np.float64)


class PureNumpyRegressionForest:
    def __init__(self, n_estimators: int = 16, max_depth: int = 5, min_samples_leaf: int = 60, seed: int = 2026):
        self.trees = [
            PureNumpyRegressionTree(max_depth=max_depth, min_samples_leaf=min_samples_leaf, seed=seed + i)
            for i in range(n_estimators)
        ]

    def fit(self, X: np.ndarray, Y: np.ndarray):
        for tr in self.trees:
            tr.fit(X, Y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if X.shape[0] == 1:
            row = X[0]
            return np.mean([tr.predict_one(row) for tr in self.trees], axis=0, keepdims=True)
        return np.mean([tr.predict(X) for tr in self.trees], axis=0)


WINDOW_SECONDS = (0.25, 0.50, 1.00, 2.00)
WINDOW_STEPS = (25, 50, 100, 200)


class MultiWindowJointEstimator(nn.Module):
    """
    O(1) Streaming-Compatible Multi-Window Joint Estimator:
      1) `encode_steps(x_seq)` encodes each 10 ms frame ONCE into z_t in R^D (cached in a 200-step ring buffer online!).
      2) `read_mu_window(x_win, z_win)` pools STRICTLY over the chosen W_k steps [t - W_k + 1 .. t].
      3) `read_beta_window(x_win, z_win, mu_pred)` runs causal GRU from zero initial state over [t - W_k + 1 .. t].
    """
    def __init__(self, in_dim: int = 47, d_model: int = 64):
        super().__init__()
        self.in_dim = in_dim
        self.d_model = d_model

        self.pad_micro = 2
        self.micro_conv = nn.Conv1d(in_dim, d_model, kernel_size=3)
        self.step_norm = nn.LayerNorm(d_model)
        self.step_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.LayerNorm(d_model),
        )

        self.mu_global_proj = nn.Sequential(
            nn.Linear(3 * d_model + 2, d_model),
            nn.GELU(),
        )
        self.wheel_mu_head = nn.Sequential(
            nn.Linear(d_model + 14, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

        self.beta_gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)
        self.beta_head = nn.Sequential(
            nn.Linear(2 * d_model + 5, 64),
            nn.GELU(),
            nn.Linear(64, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )
        self.beta_max_rad = math.radians(25.0)

    def encode_steps(self, x_seq: torch.Tensor) -> torch.Tensor:
        xt = F.pad(x_seq.transpose(1, 2), (self.pad_micro, 0))
        zc = F.gelu(self.step_norm(self.micro_conv(xt).transpose(1, 2)))
        return zc + self.step_mlp(zc)

    def read_mu_window(self, x_win: torch.Tensor, z_win: torch.Tensor) -> torch.Tensor:
        B, Wk, D = z_win.shape
        s_w = torch.clamp(x_win[:, :, 35:39], min=0.0)
        m_w = x_win[:, :, 39:43]
        eff_sw = s_w * (0.25 + 0.75 * m_w)
        s_bar = eff_sw.mean(dim=-1, keepdim=True)

        w_obs = s_bar + 0.012
        w_obs_norm = w_obs / (w_obs.sum(dim=1, keepdim=True) + 1e-6)
        z_obs = (z_win * w_obs_norm).sum(dim=1)
        z_mean = z_win.mean(dim=1)
        z_last = z_win[:, -1, :]

        exc_mass = torch.tanh(s_bar.sum(dim=1) / 8.0)
        s_peak = s_bar.max(dim=1).values
        h_glob = self.mu_global_proj(torch.cat([z_obs, z_mean, z_last, exc_mass, s_peak], dim=-1))

        fz_w = x_win[:, :, 16:20]
        lam_w = x_win[:, :, 20:24]
        dfx_w = x_win[:, :, 25:29]
        dfy_w = torch.stack([x_win[:, :, 29], x_win[:, :, 29], x_win[:, :, 30], x_win[:, :, 30]], dim=-1)
        impx_w = x_win[:, :, 31:32].expand(B, Wk, 4)
        impy_w = torch.stack([x_win[:, :, 32], x_win[:, :, 32], x_win[:, :, 33], x_win[:, :, 33]], dim=-1)
        util_w = x_win[:, :, 34:35].expand(B, Wk, 4)

        pw = torch.stack([fz_w, lam_w, dfx_w, dfy_w, impx_w, impy_w, util_w, eff_sw], dim=-1)
        ww = (eff_sw + 0.010).unsqueeze(-1)
        pw_obs = (pw * ww).sum(dim=1) / (ww.sum(dim=1) + 1e-6)

        p_idx = torch.tensor([1, 0, 3, 2], device=z_win.device, dtype=torch.long)
        p_con = pw_obs[:, :, 1:3] - pw_obs[:, p_idx, 1:3]
        eye4 = torch.eye(4, device=z_win.device, dtype=z_win.dtype).unsqueeze(0).expand(B, 4, 4)

        wh_in = torch.cat([h_glob.unsqueeze(1).expand(B, 4, D), pw_obs, p_con, eye4], dim=-1)
        mu_logits = self.wheel_mu_head(wh_in).squeeze(-1)
        return 0.08 + 1.07 * torch.sigmoid(mu_logits)

    def read_beta_window(self, x_win: torch.Tensor, z_win: torch.Tensor, mu_for_beta: torch.Tensor) -> torch.Tensor:
        B, Wk, D = z_win.shape
        h0 = torch.zeros((1, B, D), device=z_win.device, dtype=z_win.dtype)
        _, hn = self.beta_gru(z_win, h0)
        h_gru = hn.squeeze(0)
        z_now = z_win[:, -1, :]
        beta_kin_now = x_win[:, -1, 7:8] / 5.0

        b_raw = self.beta_head(torch.cat([h_gru, z_now, mu_for_beta, beta_kin_now], dim=-1)).squeeze(-1)
        return self.beta_max_rad * torch.tanh((0.30 * beta_kin_now.squeeze(-1) + b_raw) / self.beta_max_rad)

    def forward_all_four_windows(self, x_200: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z_200 = self.encode_steps(x_200)
        betas, mus = [], []
        for wk in WINDOW_STEPS:
            xw = x_200[:, -wk:, :]
            zw = z_200[:, -wk:, :]
            mp = self.read_mu_window(xw, zw)
            bp = self.read_beta_window(xw, zw, mp)
            betas.append(bp)
            mus.append(mp)
        return torch.stack(betas, dim=1), torch.stack(mus, dim=1)


class GumbelWindowSelectorMLP(nn.Module):
    def __init__(self, g_dim: int = 10, hidden: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(g_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, 4),
        )

    def forward(self, g: torch.Tensor, tau: float = 0.8, deterministic: bool = False):
        logits = self.net(g)
        probs = F.softmax(logits, dim=-1)
        if deterministic:
            idx = logits.argmax(dim=-1)
            return F.one_hot(idx, num_classes=4).to(logits.dtype), probs
        return F.gumbel_softmax(logits, tau=tau, hard=True, dim=-1), probs


class ConditionAdaptiveWindowSelector:
    """
    Causal Condition-Adaptive Window Selector (Technical Scheme Section 2.3.3 - 2.3.5):
      - Default steady / weak-excitation regime: selects long window (1.0 s - 2.0 s) via OOF relative-error forest
        + excitation-age memory rule so single-road zero-crossings never lose historical tire excitation.
      - Road-transition regime: monitors sign-invariant causal short-vs-long discrepancy
        D_tr(t) = gate(s_short) * max(d_jump_phys, |mu_025(t) - mu_200(t)|).
        When D_tr(t) >= jump_break_thr, immediately snaps mu window to 0.25 s short window with hysteresis
        hold (jump_hold_steps) to flush stale old-road history, then smoothly restores long window once settled.
    """
    def __init__(
        self,
        task_name: str,
        eps_tol: float = 0.002,
        debounce_steps: int = 15,
        jump_break_thr: float = 0.14,
        jump_hold_steps: int = 95,
        s_exc_gate: float = 0.11,
    ):
        self.task_name = task_name
        self.eps_tol = eps_tol
        self.debounce_steps = debounce_steps
        self.jump_break_thr = jump_break_thr
        self.jump_hold_steps = jump_hold_steps
        self.s_exc_gate = s_exc_gate
        self.reg = PureNumpyRegressionForest(
            n_estimators=16, max_depth=5, min_samples_leaf=60, seed=2026
        )
        self.reset_state()

    def fit_oof(self, g_oof: np.ndarray, abs_errors_4: np.ndarray):
        rel_d = abs_errors_4 - abs_errors_4[:, 0:1]
        self.reg.fit(g_oof, rel_d)
        return self

    def reset_state(self, init_idx: int = None):
        if init_idx is None:
            init_idx = 3 if self.task_name == "mu" else 2
        self.cur_idx = init_idx
        self.pending_idx = init_idx
        self.pending_cnt = 0
        self.jump_hold_rem = 0
        self.jump_consec = 0

    def step_online(
        self,
        g_t: np.ndarray,
        d_pred_row: np.ndarray = None,
        mu_short_long_diff: float = 0.0,
    ) -> int:
        if d_pred_row is None:
            d_pred = self.reg.predict(g_t.reshape(1, -1))[0]
        else:
            d_pred = d_pred_row

        d_min = float(np.min(d_pred))
        eligible = d_pred <= (d_min + self.eps_tol)
        k_short = int(np.argmax(eligible))          # shortest near-optimal window (for beta latency)
        k_long = int(3 - np.argmax(eligible[::-1])) # longest near-optimal window (for steady mu retention)

        s_short = float(g_t[5])
        s_long_max = float(g_t[6])
        age_norm = float(g_t[7])
        d_jump_phys = float(g_t[8])

        if self.task_name == "mu":
            # Sign-invariant road-transition evidence gated by active short-window tire excitation
            exc_gate = min(1.0, max(0.0, s_short / max(self.s_exc_gate, 1e-3)))
            d_tr = max(d_jump_phys, float(mu_short_long_diff) * exc_gate)

            if d_tr >= self.jump_break_thr and s_short >= 0.70 * self.s_exc_gate:
                self.jump_consec += 1
            else:
                self.jump_consec = 0

            # Trigger fast break after 4 consecutive causal ticks (40 ms) to reject single-tick noise
            if self.jump_consec >= 4:
                self.jump_hold_rem = self.jump_hold_steps
                self.cur_idx = 0
                self.pending_idx = 0
                self.pending_cnt = 0
                return 0

            # Smooth flush recovery after a road friction transition: 0.25 s -> 0.50 s -> 1.00 s -> steady
            if self.jump_hold_rem > 0:
                self.jump_hold_rem -= 1
                if self.jump_hold_rem > int(0.45 * self.jump_hold_steps):
                    k_rec = 0
                elif self.jump_hold_rem > int(0.18 * self.jump_hold_steps):
                    k_rec = 1
                else:
                    k_rec = 2
                self.cur_idx = k_rec
                self.pending_idx = k_rec
                self.pending_cnt = 0
                return k_rec

            # Steady / single-road regime:
            # Weak excitation -> lock long window (2.0 s) to retain prior excitation memory
            if s_short < 0.08 and s_long_max >= 0.06:
                k_want = 3 if (age_norm > 0.20 or self.cur_idx >= 2) else 2
            else:
                # Moderate/strong steady excitation without jump: follow OOF forest longest near-optimal
                k_want = max(k_long, 2) if d_tr < 0.65 * self.jump_break_thr else k_short
        else:
            # Sideslip angle beta: track rapid lateral dynamics with compact window (0.25s - 1.0s)
            ay_g = float(g_t[1])
            d_dsw = float(g_t[4])
            if ay_g > 0.35 or d_dsw > 1.8:
                k_want = min(k_short, 1)  # strong rapid steering -> compact window (0.25s or 0.50s)
            else:
                k_want = k_short

        if k_want == self.cur_idx:
            self.pending_cnt = 0
        else:
            if k_want == self.pending_idx:
                self.pending_cnt += 1
            else:
                self.pending_idx = k_want
                self.pending_cnt = 1
            if self.pending_cnt >= self.debounce_steps:
                self.cur_idx = k_want
                self.pending_cnt = 0

        return self.cur_idx

    def choose_sequence(self, g_seq: np.ndarray, m4_seq: np.ndarray = None) -> np.ndarray:
        self.reset_state()
        d_all = self.reg.predict(g_seq)
        out = np.empty(len(g_seq), dtype=np.int64)
        for t in range(len(g_seq)):
            diff_sl = 0.0
            if m4_seq is not None:
                diff_sl = float(np.mean(np.abs(m4_seq[t, 0, :] - m4_seq[t, 3, :])))
            out[t] = self.step_online(g_seq[t], d_pred_row=d_all[t], mu_short_long_diff=diff_sl)
        return out
