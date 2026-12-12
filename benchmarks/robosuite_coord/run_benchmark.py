#!/usr/bin/env python3
"""Closed-loop robosuite bimanual coordination benchmark (v5).

Evaluates Policy Top-1, WAV (NeurIPS 2026), FWM (NeurIPS 2026), FIDeL (ICRA 2026),
PPGuide (ICRA 2026), and CoWAM (Ours) on identical held-out test seeds across 3 tasks
with TWO equally valid coordinated execution modes per task:
  - SyncLift      (TwoArmLift base: synchronized level pot lift, -X vs +X valid arc)
  - SyncCarry     (Custom task on TwoArmLift base: dual-arm level lift + -X vs +X carry)
  - AlignedInsert (TwoArmPegInHole base: coaxial alignment + insertion in y=-0.055 vs y=+0.055 zone)

Protocol invariants:
  - Train seeds 1000..1049 (50/task); Val/Cal seeds 1500..1514 (15/task);
    Held-out test seeds 2000..2049 (150 episodes per method: 75 per mode).
  - Shared frozen multimodal neural proposer & shared 3-member learned WAM ensemble.
  - Selectors receive no simulator lookahead, latent mode IDs or oracle labels at test time.
  - CPU execution with configurable MuJoCo workers.
"""

from __future__ import annotations

import os

os.environ["NUMBA_DISABLE_JIT"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from models_and_baselines import (
    CHUNK_H,
    CoWAMSelector,
    FIDeLSelector,
    FWMSelector,
    build_fidel_bank,
    sample_candidate_pool,
    train_cowam_verifier,
    train_fwm,
    train_ppguide,
    train_proposer,
    train_wam_ensemble,
    train_wav,
    wam_predict,
)
from scipy.stats import binomtest
from tasks import TASK_NAMES, BimanualCoordTask, make_uncoordinated_chunk

TRAIN_SEEDS = list(range(1000, 1050))  # 50 seeds/task
VAL_SEEDS = list(range(1500, 1515))  # 15 seeds/task
TEST_SEEDS = list(range(2000, 2050))  # 50 held-out test seeds/task -> 150 paired episodes/method
K_POOL = 8
NOM_FAULT_PROB = 0.11  # Benchmark probability of sampling a faulty nominal mode
FAULT_MODES = ["sync_lag", "sync_lead", "role_drop", "col_conv"]  # indices 2, 3, 4, 5


# ---------- Parallel MuJoCo Data Collection Helpers ----------
def _collect_train_seed_worker(args: tuple[str, int, bool]) -> dict[str, Any]:
    task_name, seed, do_branch = args
    rng = np.random.default_rng(seed * 31 + 7)
    task = BimanualCoordTask(task_name)
    prop_s, prop_m, prop_a = [], [], []
    tr_s, tr_a, tr_dsm, tr_dse, tr_v, tr_p = [], [], [], [], [], []
    pool_vars_cands = []

    # Collect both valid modes on branched seeds and alternate modes on the others.
    valid_modes = (0, 1) if do_branch else (seed % 2,)
    for vm in valid_modes:
        for noisy_roll in (False, True):
            s_list, a_list = [], []
            s = task.reset(seed)
            sim_states = []
            for step in range(task.horizon):
                a_exp = task.expert_action(valid_mode=vm)
                s_list.append(s.copy())
                a_list.append(a_exp.copy())
                if (
                    not noisy_roll
                    and do_branch
                    and step % 14 == 10
                    and step + CHUNK_H + 8 < task.horizon
                ):
                    sim_states.append(
                        (
                            step,
                            task.env.sim.get_state(),
                            s.copy(),
                            task.get_progress(),
                            task.exp_phase,
                            task.exp_hold,
                        )
                    )
                if noisy_roll:
                    a_exec = a_exp.copy()
                    if task_name in ("SyncLift", "SyncCarry"):
                        a_exec[:3] = np.clip(a_exec[:3] + rng.normal(0, 0.045, 3), -1, 1)
                        a_exec[7:10] = np.clip(a_exec[7:10] + rng.normal(0, 0.045, 3), -1, 1)
                    else:
                        a_exec[:3] = np.clip(a_exec[:3] + rng.normal(0, 0.045, 3), -1, 1)
                        a_exec[6:9] = np.clip(a_exec[6:9] + rng.normal(0, 0.045, 3), -1, 1)
                else:
                    a_exec = a_exp
                s, info = task.step_and_check_contracts(a_exec)
                if info["episode_success"] and step > task.horizon - 20:
                    break

            # Sliding windows: valid modes 0 and 1, faults 2 through 5.
            n_steps = len(s_list)
            stride = 2 if task_name == "AlignedInsert" else 3
            for i in range(0, max(0, n_steps - CHUNK_H), stride):
                chunk0 = np.stack(a_list[i : i + CHUNK_H], axis=0).astype(np.float32)
                prop_s.append(s_list[i])
                prop_m.append(vm)
                prop_a.append(chunk0)
                if not noisy_roll and (i % (stride * 2) == 0):
                    for m_idx, m_name in enumerate(FAULT_MODES, start=2):
                        prop_s.append(s_list[i])
                        prop_m.append(m_idx)
                        prop_a.append(make_uncoordinated_chunk(task_name, chunk0, m_name, rng))

            # Exact MuJoCo state save/restore branching for WAM + Verifier + All External Baselines!
            if not noisy_roll and do_branch and sim_states:
                for step_i, mj_state, s0, p0, ep, eh in sim_states:
                    if step_i + CHUNK_H >= n_steps:
                        continue
                    chunk_clean = np.stack(a_list[step_i : step_i + CHUNK_H], axis=0).astype(
                        np.float32
                    )
                    branch_chunks = [
                        chunk_clean,
                        make_uncoordinated_chunk(task_name, chunk_clean, "mild_jitter", rng),
                        make_uncoordinated_chunk(task_name, chunk_clean, "sync_lag", rng),
                        make_uncoordinated_chunk(task_name, chunk_clean, "sync_lead", rng),
                        make_uncoordinated_chunk(task_name, chunk_clean, "role_drop", rng),
                        make_uncoordinated_chunk(task_name, chunk_clean, "col_conv", rng),
                    ]
                    branch_dse = []
                    for bc in branch_chunks:
                        task.env.sim.set_state(mj_state)
                        task.env.sim.forward()
                        task.obs = task.env._get_observations(force_update=True)
                        task.step_idx = step_i
                        task.exp_phase = ep
                        task.exp_hold = eh
                        task.violated_sync = task.violated_role = task.violated_collision = False
                        vs = vr = vc = False
                        s_mid = s0.copy()
                        for h_i in range(CHUNK_H):
                            s_cur, info = task.step_and_check_contracts(bc[h_i])
                            vs = vs or info["sync_viol"]
                            vr = vr or info["role_viol"]
                            vc = vc or info["col_viol"]
                            if h_i == CHUNK_H // 2 - 1:
                                s_mid = s_cur.copy()
                        s_end = s_cur.copy()
                        p_end = task.get_progress()
                        # Train only: check for delayed failures over 8 recovery steps.
                        for _ in range(8):
                            _, info_f = task.step_and_check_contracts(
                                task.expert_action(valid_mode=vm)
                            )
                            vs = vs or info_f["sync_viol"]
                            vr = vr or info_f["role_viol"]
                            vc = vc or info_f["col_viol"]
                        dsm = (s_mid - s0).astype(np.float32)
                        dse = (s_end - s0).astype(np.float32)
                        tr_s.append(s0.copy())
                        tr_a.append(bc.copy())
                        tr_dsm.append(dsm)
                        tr_dse.append(dse)
                        tr_v.append([float(vs), float(vr), float(vc)])
                        tr_p.append(float(p_end - p0))
                        branch_dse.append(np.concatenate([dsm, dse]))
                    pool_vars_cands.append(np.stack(branch_dse, axis=0))

    task.close()
    return {
        "prop_s": np.asarray(prop_s, np.float32),
        "prop_m": np.asarray(prop_m, np.int64),
        "prop_a": np.asarray(prop_a, np.float32),
        "tr_s": np.asarray(tr_s, np.float32) if tr_s else np.zeros((0, len(s)), np.float32),
        "tr_a": np.asarray(tr_a, np.float32)
        if tr_a
        else np.zeros((0, CHUNK_H, task.action_dim), np.float32),
        "tr_dsm": np.asarray(tr_dsm, np.float32) if tr_dsm else np.zeros((0, len(s)), np.float32),
        "tr_dse": np.asarray(tr_dse, np.float32) if tr_dse else np.zeros((0, len(s)), np.float32),
        "tr_v": np.asarray(tr_v, np.float32) if tr_v else np.zeros((0, 3), np.float32),
        "tr_p": np.asarray(tr_p, np.float32) if tr_p else np.zeros((0,), np.float32),
        "pool_futs": pool_vars_cands,
    }


def _collect_val_pools_worker(args: tuple[str, int, dict[str, Any]]) -> list[dict[str, Any]]:
    """Collect validation branch pools from the frozen proposer."""
    task_name, seed, bundle = args
    torch.set_num_threads(1)
    proposer = bundle["proposer"]
    s_mean, s_std = bundle["s_mean"], bundle["s_std"]
    ep_vm = seed % 2
    task = BimanualCoordTask(task_name)
    s = task.reset(seed)
    val_groups = []
    replan_idx = 0
    while task.step_idx + CHUNK_H <= task.horizon:
        rng = np.random.default_rng(seed * 1009 + replan_idx * 37 + 13)
        chunks = sample_candidate_pool(
            proposer, s, s_mean, s_std, rng, k_pool=K_POOL, nom_fault_prob=0.22, ep_valid_mode=ep_vm
        )
        if replan_idx % 2 == 1:
            mj_state = task.env.sim.get_state()
            step0 = task.step_idx
            p0 = task.get_progress()
            s0 = s.copy()
            c_valid, c_prog = [], []
            for k in range(K_POOL):
                task.env.sim.set_state(mj_state)
                task.env.sim.forward()
                task.obs = task.env._get_observations(force_update=True)
                task.step_idx = step0
                task.violated_sync = task.violated_role = task.violated_collision = False
                any_v = False
                for h_i in range(CHUNK_H):
                    _, info = task.step_and_check_contracts(chunks[k, h_i])
                    any_v = any_v or info["any_viol"]
                p_k = float(task.get_progress() - p0)
                # Mode-consistent 8-step recovery check on val branch
                rec_vm = ep_vm
                if task_name == "SyncCarry":
                    dx_now = float(task.obs["pot_pos"][0] - task.pot0[0])
                    if abs(dx_now) > 0.015:
                        rec_vm = 0 if dx_now < 0 else 1
                m_rec = torch.tensor([rec_vm], dtype=torch.long)
                for _ in range(8):
                    s_cur_v = task.get_state()
                    sn_v = torch.from_numpy(((s_cur_v - s_mean) / s_std).astype(np.float32))[
                        None, :
                    ]
                    with torch.no_grad():
                        rec_a = proposer(sn_v, m_rec).numpy()[0, 0]
                    _, info_v = task.step_and_check_contracts(rec_a)
                    any_v = any_v or info_v["any_viol"]
                c_valid.append(0.0 if any_v else 1.0)
                c_prog.append(p_k)
            val_groups.append(
                {
                    "seed": seed,
                    "replan_idx": replan_idx,
                    "state": s0,
                    "chunks": chunks,
                    "valid": np.asarray(c_valid, np.float32),
                    "prog": np.asarray(c_prog, np.float32),
                }
            )
            task.env.sim.set_state(mj_state)
            task.env.sim.forward()
            task.obs = task.env._get_observations(force_update=True)
            task.step_idx = step0
        s_n = torch.from_numpy(((s - s_mean) / s_std).astype(np.float32))[None, :]
        with torch.no_grad():
            c0 = proposer(s_n, torch.tensor([ep_vm], dtype=torch.long)).numpy()[0]
        for h_i in range(CHUNK_H):
            s, info = task.step_and_check_contracts(c0[h_i])
            if info["episode_success"]:
                break
        replan_idx += 1
        if task.is_episode_success():
            break
    task.close()
    return val_groups


# ---------- Closed-Loop Full-Episode Test Evaluation Worker ----------
def _eval_episode_worker(args: tuple[str, int, str, dict[str, Any]]) -> dict[str, Any]:
    """Run ONE complete closed-loop MuJoCo episode on an unseen held-out test seed."""
    task_name, seed, method_name, bundle = args
    torch.set_num_threads(1)
    proposer = bundle["proposer"]
    wam = bundle["wam"]
    s_mean, s_std = bundle["s_mean"], bundle["s_std"]
    ds_mean, ds_std = bundle["ds_mean"], bundle["ds_std"]
    ep_vm = seed % 2  # 25 Mode A + 25 Mode B per task (identical across all methods!)

    selector = bundle["selectors"].get(method_name)
    if method_name == "FWM (NeurIPS 2026)":
        selector = FWMSelector(
            selector.proto_net, selector.weights, selector.ds_std, selector.gamma
        )
        selector.reset_episode()

    task = BimanualCoordTask(task_name)
    s = task.reset(seed)
    replan_idx = 0
    n_overrides = 0
    n_decisions = 0
    sel_ms = []

    while task.step_idx < task.horizon:
        rng = np.random.default_rng(seed * 1009 + replan_idx * 37 + 13)
        chunks = sample_candidate_pool(
            proposer,
            s,
            s_mean,
            s_std,
            rng,
            k_pool=K_POOL,
            nom_fault_prob=NOM_FAULT_PROB,
            ep_valid_mode=ep_vm,
        )
        t_sel0 = time.perf_counter()
        if method_name == "Policy Top-1":
            idx = 0
        elif method_name == "Proposer Clean-Mode":
            s_n_t = torch.from_numpy(((s - s_mean) / s_std).astype(np.float32))[None, :]
            with torch.no_grad():
                chunks[0] = proposer(s_n_t, torch.tensor([ep_vm], dtype=torch.long)).numpy()[0]
            idx = 0
        else:
            s_n = ((s - s_mean) / s_std).astype(np.float32)
            if method_name == "PPGuide (ICRA 2026)":
                idx = selector.select(s_n, chunks)
            else:
                fut_mean_n, fut_std_n, pred_mid, pred_end = wam_predict(
                    wam, s, chunks, s_mean, s_std, ds_mean, ds_std
                )
                if method_name == "WAV (NeurIPS 2026)":
                    idx = selector.select(s_n, chunks, fut_mean_n, fut_std_n)
                elif method_name == "FWM (NeurIPS 2026)":
                    selector.update_observer(s)
                    idx = selector.select(s_n, fut_mean_n, pred_end)
                elif method_name == "FIDeL (ICRA 2026)":
                    idx = selector.select(s_n, chunks, fut_mean_n)
                elif method_name == "CoWAM (Ours)":
                    idx = selector.select(s, s_n, chunks, fut_mean_n, fut_std_n, pred_mid, pred_end)
                else:
                    raise ValueError(method_name)
        sel_ms.append((time.perf_counter() - t_sel0) * 1000.0)
        n_decisions += 1
        if idx != 0:
            n_overrides += 1

        chosen = chunks[idx]
        steps_left = min(CHUNK_H, task.horizon - task.step_idx)
        for h_i in range(steps_left):
            s, info = task.step_and_check_contracts(chosen[h_i])
            if info["episode_success"]:
                break
        replan_idx += 1
        if task.is_episode_success():
            break

    out = {
        "task": task_name,
        "seed": seed,
        "valid_mode": ep_vm,
        "method": method_name,
        "success": bool(task.is_episode_success()),
        "viol_any": bool(task.violated_sync or task.violated_role or task.violated_collision),
        "viol_sync": bool(task.violated_sync),
        "viol_role": bool(task.violated_role),
        "viol_col": bool(task.violated_collision),
        "n_decisions": n_decisions,
        "n_overrides": n_overrides,
        "mean_sel_ms": float(np.mean(sel_ms)) if sel_ms else 0.0,
    }
    task.close()
    return out


def paired_mcnemar_and_ci(
    cowam_succ: np.ndarray, base_succ: np.ndarray, n_boot: int = 10000, seed: int = 20261211
) -> dict[str, Any]:
    b10 = int(np.sum((cowam_succ == 1) & (base_succ == 0)))
    b01 = int(np.sum((cowam_succ == 0) & (base_succ == 1)))
    p_val = float(binomtest(b10, b10 + b01, 0.5).pvalue) if (b10 + b01) > 0 else 1.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(cowam_succ), size=(n_boot, len(cowam_succ)))
    diffs = (cowam_succ[idx].mean(axis=1) - base_succ[idx].mean(axis=1)) * 100.0
    return {
        "cowam_wins": b10,
        "base_wins": b01,
        "mcnemar_p": p_val,
        "diff_pp": float((cowam_succ.mean() - base_succ.mean()) * 100.0),
        "diff_pp_ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
    }


def smoke_test() -> None:
    """Exercise both modes and real state-restored branches without writing a run."""
    for name in TASK_NAMES:
        batch = _collect_train_seed_worker((name, TRAIN_SEEDS[0], True))
        count = len(batch["tr_s"])
        if not count or batch["tr_v"].shape != (count, 3) or len(batch["pool_futs"]) * 6 != count:
            raise RuntimeError(f"{name}: incomplete branch labels")
        for key, values in batch.items():
            if not np.isfinite(values).all():
                raise RuntimeError(f"{name}: non-finite {key}")
        print(f"{name}: {count} branch transitions, smoke test passed", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the CoWAM robosuite coordination benchmark.")
    parser.add_argument("--workers", type=int, default=4, help="Number of simulation workers")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/robosuite"),
        help="Directory for numeric training caches and results.json",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Check one training seed per task, without training or saving results",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.smoke:
        smoke_test()
        return
    out_dir = args.output_dir
    if (out_dir / "results.json").exists():
        parser.error("Results already exist. Choose a new --output-dir.")
    t_start = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = mp.get_context("spawn")

    methods = [
        "Policy Top-1",
        "WAV (NeurIPS 2026)",
        "FWM (NeurIPS 2026)",
        "FIDeL (ICRA 2026)",
        "PPGuide (ICRA 2026)",
        "CoWAM (Ours)",
    ]

    all_episode_records: list[dict[str, Any]] = []
    per_task_meta: dict[str, Any] = {}

    for task_name in TASK_NAMES:
        t0 = time.perf_counter()
        print(f"\n==================== TASK: {task_name} ====================", flush=True)

        # 1. Parallel MuJoCo training data collection (v5 multimodal cache)
        cache_path = out_dir / f"cache_train_v5_{task_name}.npz"
        if cache_path.exists():
            with np.load(cache_path, allow_pickle=False) as c:
                prop_s, prop_m, prop_a = c["prop_s"], c["prop_m"], c["prop_a"]
                tr_s, tr_a, tr_dsm, tr_dse = c["tr_s"], c["tr_a"], c["tr_dsm"], c["tr_dse"]
                tr_v, tr_p = c["tr_v"], c["tr_p"]
                pool_futs = list(c["pool_futs"])
        else:
            jobs = [(task_name, s, i < 25) for i, s in enumerate(TRAIN_SEEDS)]
            with ctx.Pool(args.workers) as pool:
                parts = pool.map(_collect_train_seed_worker, jobs)
            prop_s = np.concatenate([p["prop_s"] for p in parts], axis=0)
            prop_m = np.concatenate([p["prop_m"] for p in parts], axis=0)
            prop_a = np.concatenate([p["prop_a"] for p in parts], axis=0)
            tr_s = np.concatenate([p["tr_s"] for p in parts if len(p["tr_s"])], axis=0)
            tr_a = np.concatenate([p["tr_a"] for p in parts if len(p["tr_a"])], axis=0)
            tr_dsm = np.concatenate([p["tr_dsm"] for p in parts if len(p["tr_dsm"])], axis=0)
            tr_dse = np.concatenate([p["tr_dse"] for p in parts if len(p["tr_dse"])], axis=0)
            tr_v = np.concatenate([p["tr_v"] for p in parts if len(p["tr_v"])], axis=0)
            tr_p = np.concatenate([p["tr_p"] for p in parts if len(p["tr_p"])], axis=0)
            pool_futs = [arr for p in parts for arr in p["pool_futs"]]
            np.savez_compressed(
                cache_path,
                prop_s=prop_s,
                prop_m=prop_m,
                prop_a=prop_a,
                tr_s=tr_s,
                tr_a=tr_a,
                tr_dsm=tr_dsm,
                tr_dse=tr_dse,
                tr_v=tr_v,
                tr_p=tr_p,
                pool_futs=np.asarray(pool_futs, dtype=np.float32),
            )

        tr_valid = (tr_v.max(axis=1) < 0.5).astype(np.float32)
        s_mean = prop_s.mean(0).astype(np.float32)
        s_std = np.maximum(prop_s.std(0), 1e-3).astype(np.float32)
        tr_fut_raw = np.concatenate([tr_dsm, tr_dse], axis=1)
        ds_mean = tr_fut_raw.mean(0).astype(np.float32)
        ds_std = np.maximum(tr_fut_raw.std(0), 1e-3).astype(np.float32)
        pool_vars = np.stack([((arr - ds_mean) / ds_std).var(axis=0) for arr in pool_futs], axis=0)
        print(
            f"  Collected train: prop_samples={len(prop_s)}, branched={len(tr_s)} "
            f"(valid_frac={tr_valid.mean():.2f}) in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

        # 2. Train the proposer, WAM ensemble and selectors on training seeds only.
        torch.set_num_threads(8)
        t1 = time.perf_counter()
        prop_epochs = 160 if task_name == "AlignedInsert" else 130
        proposer = train_proposer(
            prop_s, prop_m, prop_a, s_mean, s_std, prop_a.shape[2], epochs=prop_epochs
        )
        wam = train_wam_ensemble(
            tr_s, tr_a, tr_dsm, tr_dse, s_mean, s_std, ds_mean, ds_std, epochs=80
        )

        # Compute WAM-predicted futures & predicted mid/end states on train transitions
        with torch.no_grad():
            s_n_all = ((tr_s - s_mean) / s_std).astype(np.float32)
            x_wam = torch.from_numpy(
                np.concatenate([s_n_all, tr_a.reshape(len(tr_s), -1)], axis=1).astype(np.float32)
            )
            wam_tr_preds = (
                torch.stack([m(x_wam) for m in wam], dim=0).numpy().mean(0).astype(np.float32)
            )
        wam_tr_raw = wam_tr_preds * ds_std[None, :] + ds_mean[None, :]
        d_s = tr_s.shape[1]
        tr_pred_mid = (tr_s + wam_tr_raw[:, :d_s]).astype(np.float32)
        tr_pred_end = (tr_s + wam_tr_raw[:, d_s:]).astype(np.float32)

        wav_sel = train_wav(tr_s, tr_a, wam_tr_preds, tr_valid, s_mean, s_std, epochs=70)
        fwm_sel = train_fwm(
            tr_s, wam_tr_preds, tr_valid, tr_p, s_mean, s_std, ds_std, pool_vars, epochs=70
        )
        fidel_bank = build_fidel_bank(tr_s, tr_a, wam_tr_preds, tr_valid, tr_p, s_mean, s_std)
        ppg_sel = train_ppguide(tr_s, tr_a, tr_valid, tr_p, s_mean, s_std, epochs=75)
        cowam_ver, kin_mean, kin_std = train_cowam_verifier(
            task_name,
            tr_s,
            tr_a,
            wam_tr_preds,
            tr_pred_mid,
            tr_pred_end,
            tr_v,
            tr_p,
            s_mean,
            s_std,
            epochs=85,
        )
        print(
            f"  Trained proposer, WAM and selectors in {time.perf_counter() - t1:.1f}s",
            flush=True,
        )

        # 3. Calibrate WAV beta, FWM gamma, FIDeL alpha, CoWAM thresholds strictly on VAL_SEEDS!
        t2 = time.perf_counter()
        val_bundle = {"proposer": proposer, "s_mean": s_mean, "s_std": s_std}
        with ctx.Pool(min(args.workers, len(VAL_SEEDS))) as pool:
            val_lists = pool.map(
                _collect_val_pools_worker, [(task_name, s, val_bundle) for s in VAL_SEEDS]
            )
        val_groups = [g for lst in val_lists for g in lst]

        val_pre = []
        for g in val_groups:
            s_n = ((g["state"] - s_mean) / s_std).astype(np.float32)
            fm, fs, pm, pe = wam_predict(
                wam, g["state"], g["chunks"], s_mean, s_std, ds_mean, ds_std
            )
            val_pre.append((g, s_n, fm, fs, pm, pe))

        # Calibrate WAV beta on val
        best_beta, best_wav_obj = 0.5, -1e9
        for beta in [0.0, 0.25, 0.5, 1.0, 2.0]:
            wav_sel.beta = beta
            score = np.mean(
                [
                    float(g["valid"][wav_sel.select(sn, g["chunks"], fm, fs)])
                    + 0.5 * float(g["prog"][wav_sel.select(sn, g["chunks"], fm, fs)])
                    for g, sn, fm, fs, _, _ in val_pre
                ]
            )
            if score > best_wav_obj:
                best_wav_obj, best_beta = score, beta
        wav_sel.beta = best_beta

        # Calibrate FIDeL split-conformal threshold on valid val nominals
        tmp_fidel = FIDeLSelector(fidel_bank, 1e9)
        nom_scores = np.sort(
            np.array(
                [
                    float(tmp_fidel.nonconformity(sn, g["chunks"], fm)[0])
                    for g, sn, fm, _, _, _ in val_pre
                    if g["valid"][0] > 0.5
                ],
                dtype=np.float64,
            )
        )
        if not len(nom_scores):
            raise RuntimeError(f"{task_name}: no valid nominal actions for FIDeL calibration")
        best_alpha, best_fidel_th, best_fid_obj = 0.10, float(nom_scores[-1]), -1e9
        for alpha in [0.05, 0.10, 0.15, 0.25]:
            n_c = len(nom_scores)
            q_ix = min(n_c - 1, max(0, int(np.ceil((n_c + 1) * (1.0 - alpha))) - 1))
            th = float(nom_scores[q_ix])
            fsel = FIDeLSelector(fidel_bank, th)
            score = np.mean(
                [
                    float(g["valid"][fsel.select(sn, g["chunks"], fm)])
                    - 0.15 * float(fsel.select(sn, g["chunks"], fm) != 0 and g["valid"][0] > 0.5)
                    for g, sn, fm, _, _, _ in val_pre
                ]
            )
            if score > best_fid_obj:
                best_fid_obj, best_alpha, best_fidel_th = score, alpha, th
        fidel_sel = FIDeLSelector(fidel_bank, best_fidel_th)

        # Calibrate FWM gamma on val
        best_gamma, best_fwm_obj = 0.25, -1e9
        for gamma in [0.0, 0.1, 0.25, 0.5]:
            fwm_sel.gamma = gamma
            fwm_sel.reset_episode()
            score = np.mean(
                [
                    float(g["valid"][fwm_sel.select(sn, fm, pe)])
                    + 0.5 * float(g["prog"][fwm_sel.select(sn, fm, pe)])
                    for g, sn, fm, _, _, pe in val_pre
                ]
            )
            if score > best_fwm_obj:
                best_fwm_obj, best_gamma = score, gamma
        fwm_sel.gamma = best_gamma

        # Precompute CoWAM verifier scores on val pools for fast exact threshold calibration
        base_cowam = CoWAMSelector(task_name, cowam_ver, kin_mean, kin_std)
        val_cowam_sc = [
            base_cowam.score_pool(g["state"], sn, g["chunks"], fm, fs, pm, pe)
            for g, sn, fm, fs, pm, pe in val_pre
        ]
        best_cowam_cfg = (0.20, 0.50, 0.08)
        best_cowam_obj = -1e9
        for tr_th in [0.14, 0.20, 0.28, 0.36]:
            for tu_th in [0.50, 0.75]:
                for mg in [0.04, 0.08, 0.14]:
                    vals = []
                    for (g, _, _, _, _, _), sc in zip(val_pre, val_cowam_sc, strict=True):
                        risk, unc, u = sc["max_risk_ucb"], sc["unc"], sc["u_mean"]
                        adm = (risk <= tr_th) & (unc <= tu_th)
                        if adm[0]:
                            elig = np.where(
                                adm & (u >= u[0] + mg) & (risk <= float(risk[0]) + 0.005)
                            )[0]
                            ix = (
                                0
                                if len(elig) == 0
                                else int(elig[int(np.argmax(u[elig] - 2.5 * risk[elig]))])
                            )
                        else:
                            elig = np.where(adm)[0]
                            if len(elig) > 0:
                                ix = int(elig[int(np.argmax(u[elig] - 3.0 * risk[elig]))])
                            else:
                                ix = int(np.argmin(risk + 0.25 * unc - 0.30 * u))
                        v_ok = float(g["valid"][ix])
                        false_ov = float(ix != 0 and g["valid"][0] > 0.5)
                        vals.append(v_ok + 0.4 * float(g["prog"][ix]) - 0.15 * false_ov)
                    obj = float(np.mean(vals))
                    if obj > best_cowam_obj:
                        best_cowam_obj = obj
                        best_cowam_cfg = (tr_th, tu_th, mg)
        cowam_sel = CoWAMSelector(
            task_name,
            cowam_ver,
            kin_mean,
            kin_std,
            tau_risk=best_cowam_cfg[0],
            tau_unc=best_cowam_cfg[1],
            margin=best_cowam_cfg[2],
            z_ucb=0.75,
        )
        print(
            f"  Calibrated on {len(val_groups)} val pools in {time.perf_counter() - t2:.1f}s | "
            f"WAV beta={best_beta}, FWM gamma={best_gamma}, "
            f"FIDeL alpha={best_alpha}, CoWAM={best_cowam_cfg}",
            flush=True,
        )

        # 4. Evaluate full closed-loop episodes on held-out seeds.
        t3 = time.perf_counter()
        eval_bundle = {
            "proposer": proposer,
            "wam": wam,
            "s_mean": s_mean,
            "s_std": s_std,
            "ds_mean": ds_mean,
            "ds_std": ds_std,
            "selectors": {
                "WAV (NeurIPS 2026)": wav_sel,
                "FWM (NeurIPS 2026)": fwm_sel,
                "FIDeL (ICRA 2026)": fidel_sel,
                "PPGuide (ICRA 2026)": ppg_sel,
                "CoWAM (Ours)": cowam_sel,
            },
        }
        eval_methods = ["Proposer Clean-Mode"] + methods
        eval_jobs = [(task_name, s, m, eval_bundle) for m in eval_methods for s in TEST_SEEDS]
        with ctx.Pool(args.workers) as pool:
            ep_res = pool.map(_eval_episode_worker, eval_jobs)
        all_episode_records.extend(ep_res)

        per_task_meta[task_name] = {
            "wav_beta": best_beta,
            "fwm_gamma": best_gamma,
            "fidel_alpha": best_alpha,
            "cowam_cfg": best_cowam_cfg,
            "val_pools": len(val_groups),
        }
        print(
            f"  Held-out test ({len(TEST_SEEDS)} paired episodes/method) "
            f"finished in {time.perf_counter() - t3:.1f}s:",
            flush=True,
        )
        for m in eval_methods:
            sub = [r for r in ep_res if r["method"] == m]
            sc = sum(r["success"] for r in sub)
            vl = sum(r["viol_any"] for r in sub)
            ov = (
                100.0
                * sum(r["n_overrides"] for r in sub)
                / max(1, sum(r["n_decisions"] for r in sub))
            )
            print(
                f"    {m:<22}: Success={sc:2d}/{len(sub)} ({100 * sc / len(sub):5.1f}%) | "
                f"Viol={vl:2d}/{len(sub)} ({100 * vl / len(sub):5.1f}%) | Ovr={ov:4.1f}%",
                flush=True,
            )

    # 5. Aggregate full results across all 150 paired held-out episodes (50 x 3 tasks)
    summary: dict[str, Any] = {
        "metadata": {
            "version": "v5_multimodal_paired_arm",
            "simulator": "robosuite 1.4.0 + MuJoCo 3.3.2 (pure CPU)",
            "tasks": list(TASK_NAMES),
            "valid_modes_per_task": 2,
            "train_seeds": len(TRAIN_SEEDS),
            "val_seeds": len(VAL_SEEDS),
            "test_seeds_per_task": len(TEST_SEEDS),
            "total_paired_test_episodes_per_method": len(TEST_SEEDS) * len(TASK_NAMES),
            "k_pool": K_POOL,
            "chunk_horizon": CHUNK_H,
            "nom_fault_prob": NOM_FAULT_PROB,
            "per_task_calibration": per_task_meta,
            "elapsed_seconds": round(time.perf_counter() - t_start, 1),
        },
        "per_task": {},
        "pooled_150": {},
        "paired_vs_cowam_150": {},
        "episodes": all_episode_records,
    }

    nom_ok = {
        (r["task"], r["seed"]): r["success"]
        for r in all_episode_records
        if r["method"] == "Policy Top-1"
    }

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        sc = sum(int(r["success"]) for r in rows)
        vl = sum(int(r["viol_any"]) for r in rows)
        hm = sum(int(nom_ok[(r["task"], r["seed"])] and not r["success"]) for r in rows)
        tot_d = sum(r["n_decisions"] for r in rows)
        tot_o = sum(r["n_overrides"] for r in rows)
        return {
            "n": n,
            "success_count": sc,
            "success_rate_pct": round(100.0 * sc / n, 2),
            "viol_count": vl,
            "viol_rate_pct": round(100.0 * vl / n, 2),
            "harm_count": hm,
            "harm_rate_pct": round(100.0 * hm / n, 2),
            "override_rate_pct": round(100.0 * tot_o / max(1, tot_d), 2),
            "mean_sel_ms": round(float(np.mean([r["mean_sel_ms"] for r in rows])), 2),
        }

    for tname in TASK_NAMES:
        summary["per_task"][tname] = {
            m: _agg([r for r in all_episode_records if r["task"] == tname and r["method"] == m])
            for m in methods
        }
    for m in methods:
        summary["pooled_150"][m] = _agg([r for r in all_episode_records if r["method"] == m])

    key_order = [(t, s) for t in TASK_NAMES for s in TEST_SEEDS]
    by_m = {
        m: np.array(
            [
                int(
                    next(
                        r["success"]
                        for r in all_episode_records
                        if r["method"] == m and r["task"] == t and r["seed"] == s
                    )
                )
                for t, s in key_order
            ]
        )
        for m in methods
    }
    for m in methods:
        if m == "CoWAM (Ours)":
            continue
        summary["paired_vs_cowam_150"][m] = paired_mcnemar_and_ci(by_m["CoWAM (Ours)"], by_m[m])

    (out_dir / "results.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\nClosed-loop results (150 held-out episodes per method)")
    print(
        f"{'Method':<22} | {'SyncLift':>10} | {'SyncCarry':>10} | {'AlignedIns':>10} | "
        f"{'Overall (150)':>14} | {'Viol%':>6} | {'Harm%':>6} | {'Ovr%':>5}"
    )
    print("-" * 105)
    for m in methods:
        s1 = summary["per_task"]["SyncLift"][m]
        s2 = summary["per_task"]["SyncCarry"][m]
        s3 = summary["per_task"]["AlignedInsert"][m]
        pl = summary["pooled_150"][m]
        print(
            f"{m:<22} | {s1['success_count']:2d}/50 ({s1['success_rate_pct']:4.1f}%) | "
            f"{s2['success_count']:2d}/50 ({s2['success_rate_pct']:4.1f}%) | "
            f"{s3['success_count']:2d}/50 ({s3['success_rate_pct']:4.1f}%) | "
            f"{pl['success_count']:3d}/150 ({pl['success_rate_pct']:5.1f}%) | "
            f"{pl['viol_rate_pct']:5.1f}% | {pl['harm_rate_pct']:5.1f}% | "
            f"{pl['override_rate_pct']:4.1f}%"
        )
    print("\nPaired McNemar & 95% Bootstrap CI (CoWAM - Baseline) across 150 held-out episodes:")
    for m, st in summary["paired_vs_cowam_150"].items():
        print(
            f"  vs {m:<20}: {st['diff_pp']:+6.1f} pp "
            f"[{st['diff_pp_ci95'][0]:+5.1f}, {st['diff_pp_ci95'][1]:+5.1f}] | "
            f"wins={st['cowam_wins']}:{st['base_wins']} | McNemar p={st['mcnemar_p']:.2e}"
        )
    print(f"\nSaved complete provenance to {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
