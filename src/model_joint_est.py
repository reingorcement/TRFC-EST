"""
Knowledge-Guided Multimodal Joint Estimation Network (Midterm Defense PPT Slides P13-P15)
Architecture:
  1) Three parallel causal temporal feature streams over 1.0 s (100-step @ 100 Hz) window:
       - Adhesion-specific encoder (short 0.20s / med 0.50s / long 1.00s + wheel-equivariant local bank)
       - Shared chassis dynamics encoder (short 0.25s / long 1.00s causal Conv1d + GRU)
       - Sideslip-specific planar motion encoder (instantaneous + causal Conv1d + GRU)
     + Extensible exteroceptive token slots (Camera / LiDAR / Acoustic) gated by M_mask
  2) Masked & Physics-Observability-Biased Cross-Attention:
       A = Softmax(Q K^T / sqrt(d_k) + M_mask + B_phys(S_mu))
  3) Knowledge-Conditioned FiLM Feature Modulation:
       [gamma, b] = phi_FiLM(c_phys, c_scene),   h_tilde = (1 + gamma) * h_fus + b
  4) Coupled Dual-Task Estimation Heads:
       - Wheel-equivariant 4-wheel peak adhesion head -> \hat{\mu}_{fl,fr,rl,rr} in [0.08, 1.15]
       - Coupled CG sideslip angle head (fusing \tilde{h}_beta, \tilde{h}_sh, and \hat{\mu}) -> \hat{\beta}
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1dBlock(nn.Module):
    """Strictly causal 1D convolution (left-only padding -> zero future leakage!)."""
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, dilation: int = 1):
        super().__init__()
        self.pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size, dilation=dilation)
        self.norm = nn.LayerNorm(out_ch)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C)
        xt = x.transpose(1, 2)
        if self.pad > 0:
            xt = F.pad(xt, (self.pad, 0))
        yt = self.conv(xt).transpose(1, 2)
        return self.act(self.norm(yt))


def causal_window_mean(x: torch.Tensor, indices: torch.Tensor, win_steps: int) -> torch.Tensor:
    """
    Compute causal trailing mean over `win_steps` ending at each time index in `indices`.
    x: (B, W, D), indices: 1D long tensor of positions in [win_steps-1 .. W-1] -> returns (B, K, D).
    """
    outs = []
    for idx in indices.tolist():
        s0 = max(0, idx - win_steps + 1)
        outs.append(x[:, s0:idx + 1, :].mean(dim=1))
    return torch.stack(outs, dim=1)


def causal_window_max(x: torch.Tensor, indices: torch.Tensor, win_steps: int) -> torch.Tensor:
    outs = []
    for idx in indices.tolist():
        s0 = max(0, idx - win_steps + 1)
        outs.append(x[:, s0:idx + 1, :].max(dim=1).values)
    return torch.stack(outs, dim=1)


class KnowledgeGuidedCrossAttention(nn.Module):
    """
    Slide P14: Multi-Head Cross-Attention with Availability Mask M_mask and
    Physics Observability Bias B_phys(S_mu):
        A = Softmax(Q K^T / sqrt(d_k) + M_mask + B_phys(S_mu))
    Tokens (N_tok = 9):
      0: Adhesion short-window (0.20s)
      1: Adhesion medium-window (0.50s)
      2: Adhesion long-window GRU (1.00s)
      3: Shared chassis short-window (0.25s)
      4: Shared chassis long-window GRU (1.00s)
      5: Sideslip planar dynamics GRU+inst
      6: Camera texture token (masked by M_mask in pure-dynamics CarSim mode)
      7: LiDAR reflectance token (masked by M_mask in pure-dynamics CarSim mode)
      8: Acoustic tire-road noise token (masked by M_mask in pure-dynamics CarSim mode)
    """
    def __init__(self, d_model: int = 64, n_heads: int = 4, use_obs_bias: bool = True):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.use_obs_bias = use_obs_bias

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.norm_out = nn.LayerNorm(d_model)

        if use_obs_bias:
            # Maps 6 observability summary stats -> (2 queries * n_heads * 9 tokens) additive logits bias
            self.bias_net = nn.Sequential(
                nn.Linear(6, 32),
                nn.GELU(),
                nn.Linear(32, 2 * n_heads * 9),
            )
            nn.init.zeros_(self.bias_net[-1].weight)
            nn.init.zeros_(self.bias_net[-1].bias)

    def forward(
        self,
        queries: torch.Tensor,          # (BK, 2, D)  [Query 0: mu, Query 1: beta]
        tokens: torch.Tensor,           # (BK, 9, D)
        modality_avail: torch.Tensor,   # (BK, 9) bool/float: 1.0 available, 0.0 unavailable
        obs_stats: torch.Tensor = None, # (BK, 6) observability summary stats
    ):
        BK, Nq, D = queries.shape
        Nt = tokens.shape[1]

        q = self.q_proj(self.norm_q(queries)).view(BK, Nq, self.n_heads, self.d_head).transpose(1, 2)  # (BK, H, 2, Dh)
        k = self.k_proj(self.norm_kv(tokens)).view(BK, Nt, self.n_heads, self.d_head).transpose(1, 2)  # (BK, H, 9, Dh)
        v = self.v_proj(self.norm_kv(tokens)).view(BK, Nt, self.n_heads, self.d_head).transpose(1, 2)  # (BK, H, 9, Dh)

        logits = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # (BK, H, 2, 9)

        # Availability mask M_mask: 0 for active tokens, -1e9 for missing perception modalities
        m_mask = torch.where(modality_avail > 0.5, torch.zeros_like(modality_avail), torch.full_like(modality_avail, -1e9))
        logits = logits + m_mask[:, None, None, :]

        # Physics observability bias B_phys(S_mu)
        if self.use_obs_bias and obs_stats is not None:
            b_learned = self.bias_net(obs_stats).view(BK, self.n_heads, Nq, Nt)
            # Explicit physical prior bias on short (token 0) vs long (tokens 2, 4) memory:
            # obs_stats[:, 0] = current mean S_mu, obs_stats[:, 2] = transient jump |S_short - S_long|
            s_curr = obs_stats[:, 0]
            s_jump = obs_stats[:, 2]
            prior = torch.zeros((BK, 1, Nq, Nt), device=queries.device, dtype=queries.dtype)
            # High excitation / step jump -> attend to 0.20s short-window physics token (token 0);
            # Low excitation (unobservable linear zone) -> shift weight to 1.0s long-window memory (tokens 2, 4)
            prior[:, 0, 0, 0] = 1.5 * (s_curr + 1.2 * s_jump - 0.18)
            prior[:, 0, 0, 2] = 1.2 * (0.25 - s_curr - 0.8 * s_jump)
            prior[:, 0, 0, 4] = 0.8 * (0.25 - s_curr)
            logits = logits + prior + 1.5 * torch.tanh(b_learned)

        attn = torch.softmax(logits, dim=-1)
        context = torch.matmul(attn, v).transpose(1, 2).contiguous().view(BK, Nq, D)
        out = self.norm_out(queries + self.out_proj(context))
        return out, attn


class DualKnowledgeFiLM(nn.Module):
    """
    Slide P14: Knowledge-Conditioned FiLM Modulation:
        [gamma, b] = phi_FiLM(c_phys, c_scene)
        h_tilde = (1 + gamma) * h_fus + b
    Supports both c_phys (tire force residuals, utilized adhesion, observability S_mu)
    and extensible c_scene (VLM scene semantics & confidence vector; zero in pure-dynamics mode).
    """
    def __init__(self, d_model: int = 64, d_phys: int = 20, d_scene: int = 8):
        super().__init__()
        self.d_phys = d_phys
        self.d_scene = d_scene
        self.mlp = nn.Sequential(
            nn.Linear(d_phys + d_scene, 64),
            nn.GELU(),
            nn.Linear(64, 4 * d_model),  # (gamma_mu, b_mu, gamma_beta, b_beta)
        )
        # Initialize output near zero so (1 + gamma)*h + b starts as clean identity
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, h_fus: torch.Tensor, c_phys: torch.Tensor, c_scene: torch.Tensor = None) -> torch.Tensor:
        # h_fus: (BK, 2, D)
        BK, _, D = h_fus.shape
        if c_scene is None:
            c_scene = torch.zeros((BK, self.d_scene), device=h_fus.device, dtype=h_fus.dtype)
        gb = self.mlp(torch.cat([c_phys, c_scene], dim=-1)).view(BK, 2, 2, D)
        gamma = 0.65 * torch.tanh(gb[:, :, 0, :])
        beta_shift = gb[:, :, 1, :]
        return (1.0 + gamma) * h_fus + beta_shift


class KnowledgeGuidedJointEstimator(nn.Module):
    """
    Unified Joint Estimator supporting controlled ablation modes:
      - 'pure_data_baseline': Raw 13-ch CAN inputs only, standard Cross-Attention (no S_mu bias, no FiLM, no physics prior)
      - 'ablation_phys_feat': + Mechanisms 1 & 2 (Physics frontend wheel force inversion, residuals, utilized mu, S_mu)
      - 'ablation_phys_fusion': + Mechanism 3 (Observability-biased Cross-Attention B_phys + FiLM modulation)
      - 'physics_guided_full': Full Midterm PPT scheme (Mechanisms 1 + 2 + 3 + 4 with L_kin & L_dyn during training)
    """
    def __init__(
        self,
        d_model: int = 64,
        use_phys_features: bool = True,
        use_obs_bias: bool = True,
        use_film: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.use_phys_features = use_phys_features
        self.use_obs_bias = use_obs_bias
        self.use_film = use_film

        # Stream 1: Shared Chassis Dynamics Stream (always uses the 13 raw onboard CAN channels)
        self.sh_conv1 = CausalConv1dBlock(13, d_model, kernel_size=5, dilation=1)
        self.sh_conv2 = CausalConv1dBlock(d_model, d_model, kernel_size=5, dilation=2)
        self.sh_gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)

        # Stream 2: Adhesion-Specific Stream
        # In physics mode: 8 raw wheel channels + 36 physics mechanism channels = 44
        # In baseline mode: 13 raw CAN channels (so baseline has full access to all torques/wheel speeds/IMU!)
        in_mu = (8 + 36) if use_phys_features else 13
        self.mu_conv1 = CausalConv1dBlock(in_mu, d_model, kernel_size=5, dilation=1)
        self.mu_conv2 = CausalConv1dBlock(d_model, d_model, kernel_size=5, dilation=2)
        self.mu_gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)

        # Stream 3: Sideslip-Specific Stream
        # In physics mode: 5 raw planar channels + 10 planar physics mechanism channels = 15
        # In baseline mode: 13 raw CAN channels
        in_beta = (5 + 10) if use_phys_features else 13
        self.bt_conv1 = CausalConv1dBlock(in_beta, d_model, kernel_size=5, dilation=1)
        self.bt_conv2 = CausalConv1dBlock(d_model, d_model, kernel_size=5, dilation=2)
        self.bt_gru = nn.GRU(d_model, d_model, num_layers=1, batch_first=True)

        # Extensible Exteroceptive Token Embeddings (Camera, LiDAR, Acoustic slots for multimodal interface)
        self.extero_placeholder = nn.Parameter(torch.zeros(1, 3, d_model))

        # Task Query Projections
        self.q_mu_proj = nn.Linear(2 * d_model, d_model)
        self.q_bt_proj = nn.Linear(2 * d_model, d_model)

        # Fusion: Masked & Physics-Biased Cross-Attention + Optional Dual-Knowledge FiLM
        self.cross_attn = KnowledgeGuidedCrossAttention(d_model=d_model, n_heads=4, use_obs_bias=use_obs_bias and use_phys_features)
        if use_film and use_phys_features:
            self.film = DualKnowledgeFiLM(d_model=d_model, d_phys=20, d_scene=8)
        else:
            self.film = None

        # Wheel-equivariant local feature dimension per wheel i in {FL, FR, RL, RR} + clean longitudinal axle-partner contrast:
        # Baseline: short & long of (ws, wt, ws_diff) = 6 + 1 axle-partner speed contrast + 4 one-hot = 11
        # Physics : short, long, obs-pooled of 9 wheel physics features = 27 + 3 axle-partner contrasts (lambda, dfx, imp_mux) + 4 one-hot = 34
        d_wheel_local = 34 if use_phys_features else 11
        self.wheel_head = nn.Sequential(
            nn.Linear(d_model + d_wheel_local, d_model),
            nn.GELU(),
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

        # Coupled Sideslip Branch (fuses \tilde{h}_beta, \tilde{h}_sh, instantaneous bt_conv, and predicted 4-wheel \hat{\mu})
        d_mu_coup = 8 if use_phys_features else 4  # [\hat{\mu}_{1..4}, S_{\mu,1..4}] or [\hat{\mu}_{1..4}]
        self.mu_to_beta = nn.Sequential(
            nn.Linear(d_mu_coup, 24),
            nn.GELU(),
        )
        self.beta_head = nn.Sequential(
            nn.Linear(2 * d_model + 24, d_model),
            nn.GELU(),
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

        self.beta_max_rad = math.radians(25.0)  # Bounded physical sideslip envelope [-25 deg, +25 deg]

    def _build_wheel_local_features(
        self,
        x_raw: torch.Tensor,      # (B, W, 13)
        x_phys_mu: torch.Tensor,  # (B, W, 36)
        eval_idx: torch.Tensor,   # (K,)
    ) -> torch.Tensor:
        """Build per-wheel local features (B, K, 4, D_w) for equivariant 4-wheel adhesion estimation."""
        B = x_raw.shape[0]
        K = eval_idx.shape[0]
        eye4 = torch.eye(4, device=x_raw.device, dtype=x_raw.dtype).view(1, 1, 4, 4).expand(B, K, 4, 4)

        partner_idx = torch.tensor([1, 0, 3, 2], device=x_raw.device, dtype=torch.long)

        if not self.use_phys_features:
            # Raw wheel speeds (5..8) and wheel torques (9..12)
            ws = x_raw[:, :, 5:9]
            ws_diff = ws - ws.mean(dim=-1, keepdim=True)
            wt = x_raw[:, :, 9:13]
            raw_w = torch.stack([ws, wt, ws_diff], dim=-1)  # (B, W, 4, 3)
            raw_flat = raw_w.view(B, x_raw.shape[1], 12)
            m_short = causal_window_mean(raw_flat, eval_idx, 20).view(B, K, 4, 3)
            m_long = causal_window_mean(raw_flat, eval_idx, 100).view(B, K, 4, 3)
            ws_pdiff = m_short[:, :, :, 0:1] - m_short[:, :, partner_idx, 0:1]
            return torch.cat([m_short, m_long, ws_pdiff, eye4], dim=-1)  # (B, K, 4, 11)

        # Physics per-wheel tensor: x_phys_mu has 9 groups of 4 wheels -> reshape (B, W, 9, 4) -> transpose (B, W, 4, 9)
        # Channels 0..8: [0:fz, 1:fx_hat, 2:lambda, 3:dfx, 4:dfy, 5:mu_util, 6:s_mu, 7:imp_mux, 8:imp_muy]
        W = x_phys_mu.shape[1]
        pw = x_phys_mu.view(B, W, 9, 4).permute(0, 1, 3, 2).contiguous()  # (B, W, 4, 9)
        pw_flat = pw.view(B, W, 36)
        m_short = causal_window_mean(pw_flat, eval_idx, 20).view(B, K, 4, 9)
        m_long = causal_window_mean(pw_flat, eval_idx, 100).view(B, K, 4, 9)

        # Observability-weighted causal historical pooling over the 1.0 s window!
        s_w = torch.clamp(pw[:, :, :, 6:7], min=0.0) + 1e-3  # (B, W, 4, 1)
        obs_pooled = []
        for idx in eval_idx.tolist():
            w_slice = s_w[:, :idx + 1, :, :]
            w_norm = w_slice / (w_slice.sum(dim=1, keepdim=True) + 1e-6)
            obs_pooled.append((pw[:, :idx + 1, :, :] * w_norm).sum(dim=1))
        m_obs = torch.stack(obs_pooled, dim=1)  # (B, K, 4, 9)

        # Clean 3-channel same-axle partner contrast on observability-pooled [lambda(2), dfx(3), imp_mux(7)]
        c_idx = [2, 3, 7]
        p_contrast = m_obs[:, :, :, c_idx] - m_obs[:, :, partner_idx, :][:, :, :, c_idx]  # (B, K, 4, 3)
        return torch.cat([m_short, m_long, m_obs, p_contrast, eye4], dim=-1)  # (B, K, 4, 34)

    def forward(
        self,
        x_raw: torch.Tensor,          # (B, W, 13)
        x_phys_mu: torch.Tensor,      # (B, W, 36)
        x_phys_beta: torch.Tensor,    # (B, W, 10)
        last_k: int = 1,              # Number of trailing steps in [1 .. W] to predict
        c_scene: torch.Tensor = None, # Optional (B*K, 8) VLM scene vector
        extero_tokens: torch.Tensor = None,  # Optional (B*K, 3, D) Camera/LiDAR/Acoustic tokens
        extero_mask: torch.Tensor = None,    # Optional (B*K, 3) 1=avail, 0=missing
    ):
        B, W, _ = x_raw.shape
        device = x_raw.device
        eval_idx = torch.arange(W - last_k, W, device=device, dtype=torch.long)  # (K,)
        K = last_k
        BK = B * K

        # 1. Encode 3 parallel streams causally across the full window [0 .. W-1]
        sh_c = self.sh_conv2(self.sh_conv1(x_raw))
        sh_h, _ = self.sh_gru(sh_c)

        if self.use_phys_features:
            in_mu_seq = torch.cat([x_raw[:, :, 5:13], x_phys_mu], dim=-1)   # (B, W, 44)
            in_bt_seq = torch.cat([x_raw[:, :, 0:5], x_phys_beta], dim=-1)  # (B, W, 15)
        else:
            in_mu_seq = x_raw
            in_bt_seq = x_raw

        mu_c = self.mu_conv2(self.mu_conv1(in_mu_seq))
        mu_h, _ = self.mu_gru(mu_c)

        bt_c = self.bt_conv2(self.bt_conv1(in_bt_seq))
        bt_h, _ = self.bt_gru(bt_c)

        # 2. Gather multi-horizon causal tokens at trailing positions `eval_idx` -> (B, K, D)
        t_mu_short = causal_window_mean(mu_c, eval_idx, 20)   # 0.20 s rapid response token
        t_mu_med = causal_window_mean(mu_c, eval_idx, 50)     # 0.50 s medium token
        t_mu_long = mu_h[:, eval_idx, :]                      # 1.00 s GRU memory token

        t_sh_short = causal_window_mean(sh_c, eval_idx, 25)   # 0.25 s shared token
        t_sh_long = sh_h[:, eval_idx, :]                      # 1.00 s shared GRU token
        t_bt_gru = 0.5 * (bt_c[:, eval_idx, :] + bt_h[:, eval_idx, :])

        chassis_tokens = torch.stack(
            [t_mu_short, t_mu_med, t_mu_long, t_sh_short, t_sh_long, t_bt_gru], dim=2
        ).view(BK, 6, self.d_model)

        if extero_tokens is None:
            ext_tok = self.extero_placeholder.expand(BK, 3, self.d_model)
            ext_avail = torch.zeros((BK, 3), device=device, dtype=x_raw.dtype)
        else:
            ext_tok = extero_tokens
            ext_avail = extero_mask

        all_tokens = torch.cat([chassis_tokens, ext_tok], dim=1)  # (BK, 9, D)
        avail_mask = torch.cat([torch.ones((BK, 6), device=device, dtype=x_raw.dtype), ext_avail], dim=1)

        # 3. Task Queries Q_mu, Q_beta
        q_mu = self.q_mu_proj(torch.cat([t_mu_long, t_sh_long], dim=-1)).view(BK, 1, self.d_model)
        q_bt = self.q_bt_proj(torch.cat([t_bt_gru, t_sh_long], dim=-1)).view(BK, 1, self.d_model)
        queries = torch.cat([q_mu, q_bt], dim=1)  # (BK, 2, D)

        # 4. Physics Observability Stats & FiLM Conditioning Vector c_phys
        obs_stats = None
        c_phys = None
        if self.use_phys_features:
            s_mu_seq = x_phys_mu[:, :, 24:28]      # (B, W, 4) S_{mu,i}
            util_seq = x_phys_mu[:, :, 20:24]      # (B, W, 4) mu_{util,i}
            dfx_seq = x_phys_mu[:, :, 12:16]       # (B, W, 4) dfx_norm
            dfy_seq = x_phys_mu[:, :, 16:20]       # (B, W, 4) dfy_norm

            s_short = causal_window_mean(s_mu_seq, eval_idx, 15)    # (B, K, 4)
            s_long = causal_window_mean(s_mu_seq, eval_idx, 100)    # (B, K, 4)
            s_max = causal_window_max(s_mu_seq, eval_idx, 100)      # (B, K, 4)
            df_jump = (
                causal_window_mean(torch.abs(dfx_seq) + torch.abs(dfy_seq), eval_idx, 15)
                - causal_window_mean(torch.abs(dfx_seq) + torch.abs(dfy_seq), eval_idx, 80)
            ).mean(dim=-1, keepdim=True)  # (B, K, 1)

            obs_stats = torch.cat([
                s_short.mean(dim=-1, keepdim=True),
                s_short.max(dim=-1, keepdim=True).values,
                torch.abs(s_short - s_long).mean(dim=-1, keepdim=True),
                s_max.mean(dim=-1, keepdim=True),
                df_jump,
                util_seq[:, eval_idx, :].max(dim=-1, keepdim=True).values,
            ], dim=-1).view(BK, 6)

            c_phys = torch.cat([
                s_short,                        # 4
                s_max,                          # 4
                util_seq[:, eval_idx, :],       # 4
                dfx_seq[:, eval_idx, :],        # 4
                dfy_seq[:, eval_idx, :],        # 4
            ], dim=-1).view(BK, 20)

        # 5. Cross-Attention + FiLM Modulation
        h_fus, attn_weights = self.cross_attn(queries, all_tokens, avail_mask, obs_stats=obs_stats)
        if self.film is not None and c_phys is not None:
            h_tilde = self.film(h_fus, c_phys, c_scene=c_scene)
        else:
            h_tilde = h_fus

        h_mu = h_tilde[:, 0, :].view(B, K, self.d_model)    # (B, K, D)
        h_bt = h_tilde[:, 1, :].view(B, K, self.d_model)    # (B, K, D)

        # 6. Dual-Task Heads
        # (a) Wheel-equivariant 4-wheel peak adhesion head -> [FL, FR, RL, RR]
        w_local = self._build_wheel_local_features(x_raw, x_phys_mu, eval_idx)  # (B, K, 4, Dw)
        h_mu_exp = h_mu.unsqueeze(2).expand(B, K, 4, self.d_model)
        mu_logits = self.wheel_head(torch.cat([h_mu_exp, w_local], dim=-1)).squeeze(-1)  # (B, K, 4)
        mu_pred = 0.08 + 1.07 * torch.sigmoid(mu_logits)

        # (b) Coupled CG sideslip head (fuses h_bt + shared instantaneous/GRU + predicted \hat{\mu})
        if self.use_phys_features:
            s_inst = x_phys_mu[:, eval_idx, 24:28]
            mu_coup_in = torch.cat([mu_pred, s_inst], dim=-1)
        else:
            mu_coup_in = mu_pred
        mu_emb = self.mu_to_beta(mu_coup_in)  # (B, K, 24)
        sh_inst = 0.5 * (t_sh_long + bt_c[:, eval_idx, :])
        beta_raw = self.beta_head(torch.cat([h_bt, sh_inst, mu_emb], dim=-1)).squeeze(-1)  # (B, K)

        if self.use_phys_features:
            # Bounded residual refinement around causal kinematic prior beta_kin (prevents drift & ensures physical phase!)
            beta_kin_k = x_phys_beta[:, eval_idx, 3] / 5.0  # (B, K) rad
            beta_pred = self.beta_max_rad * torch.tanh((0.35 * beta_kin_k + beta_raw) / self.beta_max_rad)
        else:
            beta_pred = self.beta_max_rad * torch.tanh(beta_raw / self.beta_max_rad)

        return {
            "beta_pred": beta_pred,         # (B, K) rad
            "mu_pred": mu_pred,             # (B, K, 4)
            "attn_weights": attn_weights,   # (B*K, H, 2, 9)
        }
