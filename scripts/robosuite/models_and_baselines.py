"""Shared neural multimodal proposer, learned WAM ensemble, 2026 external baselines
(WAV, FWM, FIDeL, PPGuide), and CoWAM paired-arm event-conditioned contract verifier
+ conservative gate.

All models are trained strictly on train seeds and calibrated strictly on val seeds.
At test time, zero simulator lookahead, zero mode IDs, and zero oracle labels are accessed.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

SEEDS = [20261201, 20261202, 20261203]
CHUNK_H = 8
N_MODES = 6  # 0=valid_A, 1=valid_B, 2=sync_lag, 3=sync_lead, 4=role_drop, 5=col_conv


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 192, depth: int = 3):
        super().__init__()
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU()])
        layers.append(nn.Linear(hidden, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MultimodalChunkProposer(nn.Module):
    """Frozen multimodal BC action-chunk policy pi_phi(s_t, z) -> a_{t:t+H}."""

    def __init__(
        self, state_dim: int, action_dim: int, horizon: int = CHUNK_H, n_modes: int = N_MODES
    ):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.horizon = horizon
        self.n_modes = n_modes
        self.mode_emb = nn.Embedding(n_modes, 16)
        self.net = MLP(state_dim + 16, horizon * action_dim, hidden=256, depth=3)

    def forward(self, s_norm: torch.Tensor, mode_idx: torch.Tensor) -> torch.Tensor:
        emb = self.mode_emb(mode_idx)
        out = torch.tanh(self.net(torch.cat([s_norm, emb], dim=-1)))
        return out.view(-1, self.horizon, self.action_dim)


def train_proposer(
    states: np.ndarray,
    modes: np.ndarray,
    chunks: np.ndarray,
    s_mean: np.ndarray,
    s_std: np.ndarray,
    action_dim: int,
    epochs: int = 130,
    batch_size: int = 256,
) -> MultimodalChunkProposer:
    torch.manual_seed(20261200)
    rng = np.random.default_rng(20261200)
    model = MultimodalChunkProposer(states.shape[1], action_dim, n_modes=N_MODES)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    s_t = torch.from_numpy(((states - s_mean) / s_std).astype(np.float32))
    m_t = torch.from_numpy(modes.astype(np.int64))
    y_t = torch.from_numpy(chunks.astype(np.float32))
    n = len(s_t)
    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for i in range(0, n, batch_size):
            ix = perm[i : i + batch_size]
            pred = model(s_t[ix], m_t[ix])
            loss = nn.functional.smooth_l1_loss(pred, y_t[ix], beta=0.05)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
    model.eval()
    return model


def sample_candidate_pool(
    proposer: MultimodalChunkProposer,
    state: np.ndarray,
    s_mean: np.ndarray,
    s_std: np.ndarray,
    rng: np.random.Generator,
    k_pool: int = 8,
    nom_fault_prob: float = 0.11,
    ep_valid_mode: int = 0,
) -> np.ndarray:
    """Draw K=8 executable action chunks from the frozen multimodal proposer.

    Selectors NEVER see latent mode IDs -- only raw action chunks [K, H, A].
    Candidate 0 is the stochastic Policy Top-1 nominal draw (consistent with the
    episode's active valid homotopy mode `ep_valid_mode` unless a coordination fault occurs).
    Candidates 1..K-1 are shuffled draws spanning BOTH valid modes + failure modes.
    """
    if rng.random() < nom_fault_prob:
        nom_mode = int(rng.integers(2, N_MODES))
    else:
        nom_mode = int(ep_valid_mode)
    # Remaining K-1 draws span BOTH valid coordinated modes (0 and 1) + 4 fault modes (shuffled!)
    alt_modes = [0, 1, int(ep_valid_mode), 2, 3, 4, 5][: k_pool - 1]
    rng.shuffle(alt_modes)
    modes = np.array([nom_mode] + alt_modes, dtype=np.int64)
    s_n = torch.from_numpy(((state - s_mean) / s_std).astype(np.float32))[None, :].expand(
        k_pool, -1
    )
    m_t = torch.from_numpy(modes)
    with torch.no_grad():
        chunks = proposer(s_n, m_t).numpy()
    noise = rng.normal(0.0, 0.025, size=chunks.shape).astype(np.float32)
    noise[0] *= 0.4
    chunks = np.clip(chunks + noise, -1.0, 1.0)
    return chunks


# ---------- Shared Learned World Action Model Ensemble ----------
def train_wam_ensemble(
    s_t: np.ndarray,
    a_chunk: np.ndarray,
    ds_mid: np.ndarray,
    ds_end: np.ndarray,
    s_mean: np.ndarray,
    s_std: np.ndarray,
    ds_mean: np.ndarray,
    ds_std: np.ndarray,
    epochs: int = 80,
    batch_size: int = 256,
) -> list[MLP]:
    """3-member neural WAM ensemble: (s_t, a_{t:t+H}) -> (ds_{t+H/2}, ds_{t+H})."""
    s_n = (s_t - s_mean) / s_std
    x_np = np.concatenate([s_n, a_chunk.reshape(len(s_t), -1)], axis=1).astype(np.float32)
    y_np = np.concatenate([ds_mid, ds_end], axis=1).astype(np.float32)
    y_n = ((y_np - ds_mean) / ds_std).astype(np.float32)
    x_t = torch.from_numpy(x_np)
    y_t = torch.from_numpy(y_n)
    models = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = MLP(x_np.shape[1], y_np.shape[1], hidden=192, depth=3)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        net.train()
        for _ in range(epochs):
            perm = rng.permutation(len(x_t))
            for i in range(0, len(x_t), batch_size):
                ix = perm[i : i + batch_size]
                pred = net(x_t[ix])
                loss = nn.functional.smooth_l1_loss(pred, y_t[ix], beta=0.1)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()
        net.eval()
        models.append(net)
    return models


def wam_predict(
    wam_models: list[MLP],
    state: np.ndarray,
    chunks: np.ndarray,
    s_mean: np.ndarray,
    s_std: np.ndarray,
    ds_mean: np.ndarray,
    ds_std: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Predict normalized future deltas (mean, std) and raw predicted mid/end states."""
    k = len(chunks)
    s_n = ((state - s_mean) / s_std).astype(np.float32)
    s_rep = np.repeat(s_n[None, :], k, axis=0)
    x = torch.from_numpy(np.concatenate([s_rep, chunks.reshape(k, -1)], axis=1).astype(np.float32))
    with torch.no_grad():
        preds = torch.stack([m(x) for m in wam_models], dim=0).numpy()  # [M, K, 2*Ds]
    fut_mean_n = preds.mean(0)
    fut_std_n = preds.std(0, ddof=1).mean(axis=-1)  # [K]
    fut_raw = fut_mean_n * ds_std[None, :] + ds_mean[None, :]
    d_s = len(state)
    pred_mid_state = state[None, :] + fut_raw[:, :d_s]
    pred_end_state = state[None, :] + fut_raw[:, d_s:]
    return (
        fut_mean_n.astype(np.float32),
        fut_std_n.astype(np.float32),
        pred_mid_state.astype(np.float32),
        pred_end_state.astype(np.float32),
    )


# ---------- External Baseline 1: WAV (NeurIPS 2026) ----------
class WAVSelector:
    """World Action Verifier: forward-inverse action reachability + state plausibility."""

    def __init__(
        self, inv_models: list[MLP], plaus_mu: np.ndarray, plaus_sd: np.ndarray, beta: float = 0.5
    ):
        self.inv_models = inv_models
        self.plaus_mu = plaus_mu
        self.plaus_sd = plaus_sd
        self.beta = beta

    def components(
        self, s_n: np.ndarray, chunks: np.ndarray, fut_mean_n: np.ndarray, fut_std_n: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        k = len(chunks)
        s_rep = np.repeat(s_n[None, :], k, axis=0)
        a_flat = chunks.reshape(k, -1).astype(np.float32)
        inp = torch.from_numpy(np.concatenate([s_rep, fut_mean_n], axis=1).astype(np.float32))
        with torch.no_grad():
            errs = [((m(inp).numpy() - a_flat) ** 2).mean(axis=-1) for m in self.inv_models]
        reach = -np.mean(errs, axis=0)
        plaus = (
            -(((fut_mean_n - self.plaus_mu[None, :]) / self.plaus_sd[None, :]) ** 2).mean(axis=-1)
            - fut_std_n
        )

        def _stdz(v: np.ndarray) -> np.ndarray:
            sd = float(v.std())
            return (v - float(v.mean())) / (sd if sd > 1e-8 else 1.0)

        return _stdz(reach), _stdz(plaus)

    def select(
        self, s_n: np.ndarray, chunks: np.ndarray, fut_mean_n: np.ndarray, fut_std_n: np.ndarray
    ) -> int:
        r, p = self.components(s_n, chunks, fut_mean_n, fut_std_n)
        return int(np.argmax(r + self.beta * p))


def train_wav(
    s_t: np.ndarray,
    a_chunk: np.ndarray,
    fut_n: np.ndarray,
    valid: np.ndarray,
    s_mean: np.ndarray,
    s_std: np.ndarray,
    epochs: int = 70,
    batch_size: int = 256,
) -> WAVSelector:
    mask = valid > 0.5
    s_n = ((s_t[mask] - s_mean) / s_std).astype(np.float32)
    f_v = fut_n[mask].astype(np.float32)
    a_v = a_chunk[mask].reshape(mask.sum(), -1).astype(np.float32)
    plaus_mu = f_v.mean(0)
    plaus_sd = np.maximum(f_v.std(0), 0.1)
    x_t = torch.from_numpy(np.concatenate([s_n, f_v], axis=1))
    y_t = torch.from_numpy(a_v)
    inv_models = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = MLP(x_t.shape[1], y_t.shape[1], hidden=160, depth=2)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
        net.train()
        for _ in range(epochs):
            perm = rng.permutation(len(x_t))
            for i in range(0, len(x_t), batch_size):
                ix = perm[i : i + batch_size]
                loss = nn.functional.mse_loss(net(x_t[ix]), y_t[ix])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
        net.eval()
        inv_models.append(net)
    return WAVSelector(inv_models, plaus_mu, plaus_sd, beta=0.5)


# ---------- External Baseline 2: FWM (NeurIPS 2026) ----------
class FWMSelector:
    """Feedback World Model: state-conditioned action-controllable latent guidance
    + online closed-loop latent state feedback observer."""

    def __init__(
        self,
        proto_net: MLP,
        weights: np.ndarray,
        ds_std: np.ndarray,
        gamma: float = 0.25,
    ):
        self.proto_net = proto_net
        self.weights = weights
        self.ds_std = ds_std
        self.gamma = gamma
        self.feedback_resid = np.zeros_like(weights)
        self.prev_pred_end: np.ndarray | None = None

    def reset_episode(self) -> None:
        self.feedback_resid = np.zeros_like(self.weights)
        self.prev_pred_end = None

    def update_observer(self, observed_state: np.ndarray) -> None:
        if self.prev_pred_end is not None:
            err = observed_state - self.prev_pred_end  # [Ds]
            err_pair = np.concatenate([0.5 * err, err]) / self.ds_std
            self.feedback_resid = np.clip(err_pair, -2.0, 2.0).astype(np.float32)

    def select(self, s_n: np.ndarray, fut_mean_n: np.ndarray, pred_end_states: np.ndarray) -> int:
        with torch.no_grad():
            proto = self.proto_net(torch.from_numpy(s_n[None, :].astype(np.float32))).numpy()[0]
        f_corr = fut_mean_n + self.gamma * self.feedback_resid[None, :]
        energy = -((self.weights[None, :] * ((f_corr - proto[None, :]) ** 2)).mean(axis=-1))
        idx = int(np.argmax(energy))
        self.prev_pred_end = pred_end_states[idx].copy()
        return idx


def train_fwm(
    s_t: np.ndarray,
    fut_n: np.ndarray,
    valid: np.ndarray,
    prog_delta: np.ndarray,
    s_mean: np.ndarray,
    s_std: np.ndarray,
    ds_std: np.ndarray,
    pool_vars: np.ndarray,
    epochs: int = 70,
    batch_size: int = 256,
) -> FWMSelector:
    w = np.mean(pool_vars, axis=0)
    w = (w / (w.mean() + 1e-8)).astype(np.float32)
    mask = (valid > 0.5) & (prog_delta >= np.percentile(prog_delta[valid > 0.5], 25))
    if mask.sum() < 20:
        mask = valid > 0.5
    x_t = torch.from_numpy(((s_t[mask] - s_mean) / s_std).astype(np.float32))
    y_t = torch.from_numpy(fut_n[mask].astype(np.float32))
    torch.manual_seed(SEEDS[0])
    rng = np.random.default_rng(SEEDS[0])
    net = MLP(x_t.shape[1], y_t.shape[1], hidden=160, depth=2)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    net.train()
    for _ in range(epochs):
        perm = rng.permutation(len(x_t))
        for i in range(0, len(x_t), batch_size):
            ix = perm[i : i + batch_size]
            loss = nn.functional.smooth_l1_loss(net(x_t[ix]), y_t[ix], beta=0.1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
    net.eval()
    return FWMSelector(net, w, ds_std, gamma=0.25)


# ---------- External Baseline 3: FIDeL (ICRA 2026) ----------
class FIDeLSelector:
    """Split-conformal k-NN statistical failure filter over (state, action, predicted future)."""

    def __init__(self, ref_bank: np.ndarray, thresh: float):
        self.ref_bank = ref_bank
        self.thresh = thresh

    def nonconformity(
        self, s_n: np.ndarray, chunks: np.ndarray, fut_mean_n: np.ndarray
    ) -> np.ndarray:
        k = len(chunks)
        s_rep = np.repeat(s_n[None, :], k, axis=0)
        emb = np.concatenate([s_rep, chunks.reshape(k, -1), fut_mean_n], axis=1).astype(np.float32)
        d2 = np.maximum(
            0.0,
            (emb**2).sum(1, keepdims=True)
            + (self.ref_bank**2).sum(1)[None, :]
            - 2.0 * (emb @ self.ref_bank.T),
        )
        dists = np.sqrt(d2)
        kn = min(5, len(self.ref_bank))
        return np.partition(dists, kn - 1, axis=1)[:, :kn].mean(axis=1)

    def select(self, s_n: np.ndarray, chunks: np.ndarray, fut_mean_n: np.ndarray) -> int:
        sc = self.nonconformity(s_n, chunks, fut_mean_n)
        if float(sc[0]) <= self.thresh:
            return 0
        return int(np.argmin(sc))


def build_fidel_bank(
    s_t: np.ndarray,
    a_chunk: np.ndarray,
    fut_n: np.ndarray,
    valid: np.ndarray,
    prog_delta: np.ndarray,
    s_mean: np.ndarray,
    s_std: np.ndarray,
    max_bank: int = 1600,
) -> np.ndarray:
    mask = (valid > 0.5) & (prog_delta >= np.median(prog_delta[valid > 0.5]) - 0.02)
    s_n = ((s_t[mask] - s_mean) / s_std).astype(np.float32)
    emb = np.concatenate([s_n, a_chunk[mask].reshape(mask.sum(), -1), fut_n[mask]], axis=1).astype(
        np.float32
    )
    if len(emb) > max_bank:
        rng = np.random.default_rng(20261205)
        emb = emb[rng.choice(len(emb), size=max_bank, replace=False)]
    return emb


# ---------- External Baseline 4: PPGuide (ICRA 2026) ----------
class PPGuideMIL(nn.Module):
    """Attention-MIL predictor over H-step state/action chunks, without a WAM future."""

    def __init__(self, state_dim: int, action_dim: int, hidden: int = 128):
        super().__init__()
        self.step_enc = nn.Sequential(
            nn.Linear(state_dim + action_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.attn_v = nn.Linear(hidden, 64)
        self.attn_u = nn.Linear(hidden, 64)
        self.attn_w = nn.Linear(64, 1)
        self.head = nn.Linear(hidden, 1)

    def forward(self, s_n: torch.Tensor, a_seq: torch.Tensor) -> torch.Tensor:
        h = a_seq.shape[1]
        s_rep = s_n[:, None, :].expand(-1, h, -1)
        z = self.step_enc(torch.cat([s_rep, a_seq], dim=-1))
        logits = self.attn_w(torch.tanh(self.attn_v(z)) * torch.sigmoid(self.attn_u(z)))
        w = torch.softmax(logits, dim=1)
        return self.head((w * z).sum(dim=1)).squeeze(-1)


class PPGuideSelector:
    def __init__(self, models: list[PPGuideMIL]):
        self.models = models

    def select(self, s_n: np.ndarray, chunks: np.ndarray) -> int:
        k = len(chunks)
        s_t = torch.from_numpy(np.repeat(s_n[None, :], k, axis=0).astype(np.float32))
        a_t = torch.from_numpy(chunks.astype(np.float32))
        with torch.no_grad():
            scores = np.mean([m(s_t, a_t).numpy() for m in self.models], axis=0)
        return int(np.argmax(scores))


def train_ppguide(
    s_t: np.ndarray,
    a_chunk: np.ndarray,
    valid: np.ndarray,
    prog_delta: np.ndarray,
    s_mean: np.ndarray,
    s_std: np.ndarray,
    epochs: int = 75,
    batch_size: int = 256,
) -> PPGuideSelector:
    s_n = torch.from_numpy(((s_t - s_mean) / s_std).astype(np.float32))
    a_t = torch.from_numpy(a_chunk.astype(np.float32))
    y_np = np.where(valid > 0.5, prog_delta + 0.15, -0.15).astype(np.float32)
    y_t = torch.from_numpy(y_np)
    models = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = PPGuideMIL(s_t.shape[1], a_chunk.shape[2], hidden=128)
        opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
        net.train()
        for _ in range(epochs):
            perm = rng.permutation(len(s_n))
            for i in range(0, len(s_n), batch_size):
                ix = perm[i : i + batch_size]
                loss = nn.functional.mse_loss(net(s_n[ix], a_t[ix]), y_t[ix])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
        net.eval()
        models.append(net)
    return PPGuideSelector(models)


# CoWAM paired-arm event-conditioned verifier and intervention gate
def extract_coord_kinematics_batch(
    task_name: str,
    states: np.ndarray,  # [N, Ds]
    chunks: np.ndarray,  # [N, H, A]
    pred_mid: np.ndarray,  # [N, Ds]
    pred_end: np.ndarray,  # [N, Ds]
) -> np.ndarray:
    """Extract compact, mode-invariant bimanual coordination kinematic features from
    (s_t, a_{t:t+H}, WAM predicted s_hat_{t+4}, s_hat_{t+8}). Zero oracle/simulator access."""

    def _one_horizon(p_st: np.ndarray) -> np.ndarray:
        if task_name in ("SyncLift", "SyncCarry"):
            e0_0, e1_0 = states[:, 0:3], states[:, 3:6]
            pe0, pe1 = p_st[:, 0:3], p_st[:, 3:6]
            de0, de1 = pe0 - e0_0, pe1 - e1_0
            v0 = np.linalg.norm(de0, axis=1)
            v1 = np.linalg.norm(de1, axis=1)
            vmax = np.maximum(v0, v1)
            vmin = np.minimum(v0, v1)
            stall_ratio = vmin / (vmax + 1e-3)
            dz_asym = np.abs(de0[:, 2] - de1[:, 2]) * 20.0
            pot_z = p_st[:, 17:20]
            cos_tilt = np.clip(pot_z[:, 2] / (np.linalg.norm(pot_z, axis=1) + 1e-8), -1.0, 1.0)
            tilt = np.degrees(np.arccos(cos_tilt)) / 15.0
            hz_diff = np.abs(p_st[:, 22] - p_st[:, 25]) * 20.0
            ha0, hb0 = states[:, 20:23], states[:, 23:26]
            pha, phb = p_st[:, 20:23], p_st[:, 23:26]
            d0_0 = np.linalg.norm(e0_0 - ha0, axis=1)
            d1_0 = np.linalg.norm(e1_0 - hb0, axis=1)
            d0_p = np.linalg.norm(pe0 - pha, axis=1)
            d1_p = np.linalg.norm(pe1 - phb, axis=1)
            d_cross = np.linalg.norm(pe0 - phb, axis=1) + np.linalg.norm(pe1 - pha, axis=1)
            cross_m = (d0_p + d1_p - d_cross) * 10.0
            retreat = np.maximum(d0_p - d0_0, d1_p - d1_0) * 20.0
            asym_app = np.abs(d0_p - d1_p) * 10.0
            sep0 = np.linalg.norm(e0_0 - e1_0, axis=1)
            sepp = np.linalg.norm(pe0 - pe1, axis=1)
            closing = (sep0 - sepp) * 15.0
            lifted = (states[:, 34] > 0.025).astype(np.float32)
            # Mode-invariant progress changes (dz and |dx| delta)
            dz_pot = (p_st[:, 34] - states[:, 34]) * 10.0
            abs_dx_chg = (np.abs(p_st[:, 32]) - np.abs(states[:, 32])) * 10.0
            return np.stack(
                [
                    v0 * 10.0,
                    v1 * 10.0,
                    (vmax - vmin) * 15.0,
                    stall_ratio,
                    dz_asym,
                    tilt,
                    hz_diff,
                    d0_p * 10.0,
                    d1_p * 10.0,
                    retreat,
                    cross_m,
                    asym_app,
                    sepp * 5.0,
                    closing,
                    lifted,
                    dz_pot,
                    abs_dx_chg,
                ],
                axis=1,
            ).astype(np.float32)
        else:
            e0_0, e1_0 = states[:, 0:3], states[:, 3:6]
            pe0, pe1 = p_st[:, 0:3], p_st[:, 3:6]
            de0, de1 = pe0 - e0_0, pe1 - e1_0
            v0 = np.linalg.norm(de0, axis=1) * 10.0
            v1 = np.linalg.norm(de1, axis=1) * 10.0
            dz0 = de0[:, 2] * 15.0
            d0, c0 = states[:, 25], states[:, 26]
            pt, pd, pc = p_st[:, 24], p_st[:, 25], p_st[:, 26]
            hc0 = states[:, 15:18]
            phc = p_st[:, 15:18]
            tgt = np.array([[0.0, 0.0, 0.90]], dtype=np.float32)
            hd0 = np.linalg.norm(hc0 - tgt, axis=1)
            hdp = np.linalg.norm(phc - tgt, axis=1)
            h_ret = (hdp - hd0) * 15.0
            sep0 = np.linalg.norm(e0_0 - e1_0, axis=1)
            sepp = np.linalg.norm(pe0 - pe1, axis=1)
            closing = (sep0 - sepp) * 15.0
            step_f = states[:, 28]
            return np.stack(
                [
                    v0,
                    v1,
                    dz0,
                    pt,
                    pd * 5.0,
                    pc,
                    (pc - c0) * 5.0,
                    (pd - d0) * 10.0,
                    hdp * 5.0,
                    h_ret,
                    sepp * 5.0,
                    closing,
                    step_f,
                ],
                axis=1,
            ).astype(np.float32)

    f_mid = _one_horizon(pred_mid)
    f_end = _one_horizon(pred_end)
    # Compact paired left-right action summary (explicit symmetry/asymmetry!)
    half = chunks.shape[2] // 2
    a_l = chunks[:, :, :half]  # [N, H, A/2]
    a_r = chunks[:, :, half:]  # [N, H, A/2]
    a_diff = np.abs(a_l[:, :, :3] - a_r[:, :, :3]).mean(axis=1)  # [N, 3]
    a_l_mag = np.linalg.norm(a_l[:, :, :3], axis=-1).mean(axis=1, keepdims=True)
    a_r_mag = np.linalg.norm(a_r[:, :, :3], axis=-1).mean(axis=1, keepdims=True)
    # Explicit inward Y convergence command (a_L_y - a_R_y) & gripper commands
    inward_cmd = (a_l[:, :, 1] - a_r[:, :, 1]).mean(axis=1, keepdims=True)
    if half >= 7:
        g_min = np.minimum(
            a_l[:, :, 6].min(axis=1, keepdims=True), a_r[:, :, 6].min(axis=1, keepdims=True)
        )
    else:
        g_min = np.zeros((len(states), 1), dtype=np.float32)
    act_feats = np.concatenate(
        [a_diff, a_l_mag, a_r_mag, np.abs(a_l_mag - a_r_mag), inward_cmd, g_min], axis=1
    ).astype(np.float32)
    return np.concatenate([f_mid, f_end, act_feats], axis=1).astype(np.float32)


def typed_contract_risk_from_wam_future(
    task_name: str,
    state: np.ndarray,
    pred_mid_states: np.ndarray,
    pred_end_states: np.ndarray,
) -> np.ndarray:
    """Evaluate CoWAM's mode-invariant typed coordination contract predicates C_e(s_t, s_hat)
    directly on the shared learned WAM's predicted mid/end kinematic states.
    Returns [K, 3] violation risk proxies in [0, 1] for (sync, role, collision)."""

    def _eval_one(p_st: np.ndarray, is_mid: bool) -> np.ndarray:
        if task_name in ("SyncLift", "SyncCarry"):
            e0_0, e1_0 = state[0:3], state[3:6]
            pe0, pe1 = p_st[:, 0:3], p_st[:, 3:6]
            pot_z_axis = p_st[:, 17:20]
            cos_tilt = np.clip(
                pot_z_axis[:, 2] / (np.linalg.norm(pot_z_axis, axis=1) + 1e-8), -1.0, 1.0
            )
            pred_tilt_deg = np.degrees(np.arccos(cos_tilt))
            pred_hz_diff = np.abs(p_st[:, 22] - p_st[:, 25])
            de0 = pe0 - e0_0
            de1 = pe1 - e1_0
            dz_asym = np.abs(de0[:, 2] - de1[:, 2])
            step_scale = 0.028 if is_mid else 0.056
            v0 = np.linalg.norm(de0, axis=1)
            v1 = np.linalg.norm(de1, axis=1)
            vmax = np.maximum(v0, v1)
            vmin = np.minimum(v0, v1)
            stall_scale = 0.026 if is_mid else 0.052
            stall_risk = ((vmax > stall_scale * 0.85).astype(np.float32)) * np.clip(
                (0.28 - vmin / (vmax + 1e-5)) / 0.18, 0.0, 1.0
            )
            r_sync = np.maximum.reduce(
                [
                    np.clip((pred_tilt_deg - 12.0) / 6.5, 0.0, 1.0),
                    np.clip((pred_hz_diff - 0.038) / 0.022, 0.0, 1.0),
                    np.clip((dz_asym - step_scale * 0.78) / (step_scale * 0.45), 0.0, 1.0),
                    stall_risk,
                ]
            ).astype(np.float32)

            pha, phb = p_st[:, 20:23], p_st[:, 23:26]
            ha0, hb0 = state[20:23], state[23:26]
            d0_0 = float(np.linalg.norm(e0_0 - ha0))
            d1_0 = float(np.linalg.norm(e1_0 - hb0))
            d0_own = np.linalg.norm(pe0 - pha, axis=1)
            d1_own = np.linalg.norm(pe1 - phb, axis=1)
            d_cross = np.linalg.norm(pe0 - phb, axis=1) + np.linalg.norm(pe1 - pha, axis=1)
            cross_viol = np.clip((d0_own + d1_own - d_cross - 0.015) / 0.07, 0.0, 1.0)
            lifted_now = float(state[34] > 0.03)
            sep_viol = lifted_now * np.clip((np.maximum(d0_own, d1_own) - 0.090) / 0.04, 0.0, 1.0)
            retreat_th = 0.022 if is_mid else 0.044
            retreat = np.maximum(d0_own - d0_0, d1_own - d1_0)
            retreat_viol = (1.0 - lifted_now) * np.clip(
                (retreat - retreat_th * 0.75) / (retreat_th * 0.5), 0.0, 1.0
            )
            r_role = np.maximum.reduce([cross_viol, sep_viol, retreat_viol]).astype(np.float32)
            asym_app = (1.0 - lifted_now) * np.clip(
                (np.abs(d0_own - d1_own) - 0.082) / 0.04, 0.0, 1.0
            )
            r_sync = np.maximum(r_sync, asym_app).astype(np.float32)

            cur_sep = float(np.linalg.norm(e0_0 - e1_0))
            pred_sep = np.linalg.norm(pe0 - pe1, axis=1)
            closing = cur_sep - pred_sep
            close_th = 0.036 if is_mid else 0.072
            r_col = np.maximum(
                np.clip((0.150 - pred_sep) / 0.035, 0.0, 1.0),
                np.clip((closing - close_th * 0.75) / (close_th * 0.45), 0.0, 1.0)
                * (pred_sep < 0.28),
            ).astype(np.float32)
        else:
            pe0, pe1 = p_st[:, 0:3], p_st[:, 3:6]
            e0_0, e1_0 = state[0:3], state[3:6]
            phole_c = p_st[:, 15:18]
            hole_c0 = state[15:18]
            pt, pd, pcos = p_st[:, 24], p_st[:, 25], p_st[:, 26]
            step_f = float(state[28])
            after_init = float(step_f >= 0.10)  # step >= 12
            close_mask = ((np.abs(pt) < 0.17) & (pd < 0.14)).astype(np.float32)
            dz0 = pe0[:, 2] - e0_0[2]
            plunge_th = -0.034 if is_mid else -0.068
            unaligned_plunge = (
                after_init
                * ((pcos < 0.92) | (pd > 0.055)).astype(np.float32)
                * np.clip((plunge_th - dz0) / 0.035, 0.0, 1.0)
            )
            r_sync = np.maximum(
                close_mask * np.clip((0.88 - pcos) / 0.12, 0.0, 1.0), unaligned_plunge
            ).astype(np.float32)

            hole_center_tgt = np.array([[0.0, 0.0, 0.90]], dtype=np.float32)
            hole_drift = np.linalg.norm(phole_c - hole_center_tgt, axis=1)
            hole_drift0 = float(np.linalg.norm(hole_c0 - hole_center_tgt[0]))
            h_retreat_th = 0.026 if is_mid else 0.052
            after_flip = float(step_f >= 0.15)  # step >= 18
            outside_band = (hole_drift > 0.085).astype(np.float32)
            r_role = np.maximum(
                np.clip((hole_drift - 0.31) / 0.08, 0.0, 1.0),
                after_flip
                * outside_band
                * np.clip(
                    ((hole_drift - hole_drift0) - h_retreat_th * 0.75) / (h_retreat_th * 0.5),
                    0.0,
                    1.0,
                ),
            ).astype(np.float32)

            cur_sep = float(np.linalg.norm(e0_0 - e1_0))
            pred_sep = np.linalg.norm(pe0 - pe1, axis=1)
            closing = cur_sep - pred_sep
            close_th = 0.046 if is_mid else 0.092
            unaligned = ((pcos < 0.92) | (pd > 0.055)).astype(np.float32)
            r_col = (
                after_init
                * unaligned
                * np.maximum(
                    np.clip((0.145 - pred_sep) / 0.035, 0.0, 1.0),
                    np.clip((closing - close_th * 0.75) / (close_th * 0.45), 0.0, 1.0)
                    * (pred_sep < 0.27),
                )
            ).astype(np.float32)
        return np.stack([r_sync, r_role, r_col], axis=1)

    return np.maximum(_eval_one(pred_mid_states, True), _eval_one(pred_end_states, False))


class PairedArmCoWAMVerifier(nn.Module):
    """CoWAM paper architecture adapted for structured MuJoCo kinematics:
    Paired left-right arm GRU ActionAdapter + Structured WAM Future & Kinematic Adapter
    + Shared Event-Conditioned Coordination Head (3 typed risk logits + utility).
    """

    def __init__(
        self, state_dim: int, action_dim: int, fut_dim: int, kin_dim: int, hidden: int = 96
    ):
        super().__init__()
        self.half_act = action_dim // 2
        # 1. Paired left-right action adapter with explicit agent identity + symmetry diff + GRU
        self.left_proj = nn.Linear(self.half_act, 32)
        self.right_proj = nn.Linear(self.half_act, 32)
        self.agent_id = nn.Parameter(torch.randn(2, 32) * 0.02)
        self.diff_proj = nn.Linear(self.half_act, 32)
        self.act_fuse = nn.Sequential(nn.Linear(96, 64), nn.LayerNorm(64), nn.SiLU())
        self.act_gru = nn.GRU(64, 64, batch_first=True)

        # 2. Encode mode-invariant coordination kinematics separately.
        self.kin_enc = nn.Sequential(
            nn.Linear(kin_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        # 3. Context branch: normalized state + WAM future delta
        self.ctx_enc = nn.Sequential(
            nn.Linear(state_dim + fut_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )
        # 4. Predict three typed contract risks and coordination-valid utility.
        self.head = nn.Sequential(
            nn.Linear(64 + 64 + 64, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 4),
        )

    def forward(
        self, s_n: torch.Tensor, a_seq: torch.Tensor, fut_n: torch.Tensor, kin: torch.Tensor
    ) -> torch.Tensor:
        a_l = a_seq[:, :, : self.half_act]
        a_r = a_seq[:, :, self.half_act :]
        hl = self.left_proj(a_l) + self.agent_id[0]
        hr = self.right_proj(a_r) + self.agent_id[1]
        hd = self.diff_proj(a_l - a_r)
        a_tok = self.act_fuse(torch.cat([hl, hr, hd], dim=-1))
        _, h_last = self.act_gru(a_tok)
        h_act = h_last.squeeze(0)
        h_kin = self.kin_enc(kin)
        h_ctx = self.ctx_enc(torch.cat([s_n, fut_n], dim=-1))
        return self.head(torch.cat([h_act, h_kin, h_ctx], dim=-1))


class CoWAMSelector:
    """CoWAM: Paired-arm event-conditioned verifier ensemble + typed WAM kinematic contracts
    + calibrated conservative nominal-preservation gate."""

    def __init__(
        self,
        task_name: str,
        verifiers: list[PairedArmCoWAMVerifier],
        kin_mean: np.ndarray,
        kin_std: np.ndarray,
        tau_risk: float = 0.22,
        tau_unc: float = 0.50,
        margin: float = 0.06,
        z_ucb: float = 0.75,
    ):
        self.task_name = task_name
        self.verifiers = verifiers
        self.kin_mean = kin_mean
        self.kin_std = kin_std
        self.tau_risk = tau_risk
        self.tau_unc = tau_unc
        self.margin = margin
        self.z_ucb = z_ucb

    def score_pool(
        self,
        state: np.ndarray,
        s_n: np.ndarray,
        chunks: np.ndarray,
        fut_mean_n: np.ndarray,
        fut_std_n: np.ndarray,
        pred_mid_states: np.ndarray,
        pred_end_states: np.ndarray,
    ) -> dict:
        k = len(chunks)
        states_rep = np.repeat(state[None, :], k, axis=0)
        s_rep = np.repeat(s_n[None, :], k, axis=0)
        kin_raw = extract_coord_kinematics_batch(
            self.task_name, states_rep, chunks, pred_mid_states, pred_end_states
        )
        kin_n = ((kin_raw - self.kin_mean) / self.kin_std).astype(np.float32)

        t_s = torch.from_numpy(s_rep.astype(np.float32))
        t_a = torch.from_numpy(chunks.astype(np.float32))
        t_f = torch.from_numpy(fut_mean_n.astype(np.float32))
        t_k = torch.from_numpy(kin_n)
        with torch.no_grad():
            outs = torch.stack(
                [m(t_s, t_a, t_f, t_k) for m in self.verifiers], dim=0
            ).numpy()  # [M, K, 4]
        probs = 1.0 / (1.0 + np.exp(-np.clip(outs[:, :, :3], -20, 20)))  # [M, K, 3]
        utils = outs[:, :, 3]  # [M, K]
        p_mean = probs.mean(0)
        p_std = probs.std(0, ddof=1)
        p_ucb = p_mean + self.z_ucb * p_std
        c_risk = typed_contract_risk_from_wam_future(
            self.task_name, state, pred_mid_states, pred_end_states
        )
        max_risk_ucb = np.maximum(p_ucb.max(axis=-1), c_risk.max(axis=-1))
        u_mean = utils.mean(0)
        unc = p_std.max(axis=-1) + 0.15 * fut_std_n
        return {
            "max_risk_ucb": max_risk_ucb,
            "u_mean": u_mean,
            "unc": unc,
        }

    def select(
        self,
        state: np.ndarray,
        s_n: np.ndarray,
        chunks: np.ndarray,
        fut_mean_n: np.ndarray,
        fut_std_n: np.ndarray,
        pred_mid_states: np.ndarray,
        pred_end_states: np.ndarray,
    ) -> int:
        sc = self.score_pool(
            state, s_n, chunks, fut_mean_n, fut_std_n, pred_mid_states, pred_end_states
        )
        risk = sc["max_risk_ucb"]
        unc = sc["unc"]
        u = sc["u_mean"]
        admissible = (risk <= self.tau_risk) & (unc <= self.tau_unc)
        # 1. Keep an admissible nominal unless the alternative clears the margin.
        # Both trajectories may represent valid execution modes.
        if admissible[0]:
            elig = np.where(
                admissible & (u >= u[0] + self.margin) & (risk <= float(risk[0]) + 0.005)
            )[0]
            if len(elig) == 0:
                return 0
            best = elig[int(np.argmax(u[elig] - 2.5 * risk[elig]))]
            return int(best)
        # 2. If nominal fails, prioritize low-risk, high-progress admissible candidates.
        elig = np.where(admissible)[0]
        if len(elig) > 0:
            best = elig[int(np.argmax(u[elig] - 3.0 * risk[elig]))]
            return int(best)
        # 3. Abstention / lowest-risk fallback
        return int(np.argmin(risk + 0.25 * unc - 0.30 * u))


def train_cowam_verifier(
    task_name: str,
    s_t: np.ndarray,
    a_chunk: np.ndarray,
    fut_n: np.ndarray,
    pred_mid: np.ndarray,
    pred_end: np.ndarray,
    viol_labels: np.ndarray,
    prog_delta: np.ndarray,
    s_mean: np.ndarray,
    s_std: np.ndarray,
    epochs: int = 85,
    batch_size: int = 256,
) -> tuple[list[PairedArmCoWAMVerifier], np.ndarray, np.ndarray]:
    s_n = ((s_t - s_mean) / s_std).astype(np.float32)
    kin_raw = extract_coord_kinematics_batch(task_name, s_t, a_chunk, pred_mid, pred_end)
    kin_mean = kin_raw.mean(0).astype(np.float32)
    kin_std = np.maximum(kin_raw.std(0), 1e-3).astype(np.float32)
    kin_n = ((kin_raw - kin_mean) / kin_std).astype(np.float32)

    t_s = torch.from_numpy(s_n)
    t_a = torch.from_numpy(a_chunk.astype(np.float32))
    t_f = torch.from_numpy(fut_n.astype(np.float32))
    t_k = torch.from_numpy(kin_n)
    y_v = torch.from_numpy(viol_labels.astype(np.float32))
    any_v = viol_labels.max(axis=1) > 0.5
    y_u = torch.from_numpy(np.where(any_v, prog_delta - 0.12, prog_delta).astype(np.float32))

    verifiers: list[PairedArmCoWAMVerifier] = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = PairedArmCoWAMVerifier(
            state_dim=s_t.shape[1],
            action_dim=a_chunk.shape[2],
            fut_dim=fut_n.shape[1],
            kin_dim=kin_n.shape[1],
            hidden=96,
        )
        opt = torch.optim.AdamW(net.parameters(), lr=1.8e-3, weight_decay=2e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        net.train()
        for _ in range(epochs):
            perm = rng.permutation(len(t_s))
            for i in range(0, len(t_s), batch_size):
                ix = perm[i : i + batch_size]
                out = net(t_s[ix], t_a[ix], t_f[ix], t_k[ix])
                loss_v = nn.functional.binary_cross_entropy_with_logits(out[:, :3], y_v[ix])
                loss_u = nn.functional.smooth_l1_loss(out[:, 3], y_u[ix], beta=0.05)
                loss = loss_v + 2.5 * loss_u
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            sched.step()
        net.eval()
        verifiers.append(net)
    return verifiers, kin_mean, kin_std
