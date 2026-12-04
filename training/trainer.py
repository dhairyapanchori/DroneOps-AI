"""DroneOps AI Trainer — Simplified Shared-Policy Goal-Conditioned SAC."""

import copy
import csv
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from env.swarm_env import SwarmEnv
from metrics.logger import Metrics
from ml.marl.actor import SACActorNet
from ml.marl.critic import SACCriticNet
from ml.representation.fusion_encoder import FusionEncoder
from utils.checkpoints import (
    DEFAULT_CHECKPOINT_DIR,
    load_training_state,
    save_checkpoints,
    save_training_state,
)
from utils.config import (
    ACTION_DIM,
    BATCH,
    BUFFER_SIZE,
    EVAL_EVERY,
    FUSION_ACTOR_INPUT_DIM,
    FUSION_DIM,
    FUSION_MODEL_ARCH,
    GAMMA,
    LR_ACTOR,
    LR_ALPHA,
    LR_CRITIC,
    MAX_EPISODES,
    MODEL_ARCH,
    NUM_DRONES,
    REWARD_SCALE,
    SAVE_EVERY,
    STATE_DIM,
    SUPPORTED_MODEL_ARCHS,
    TARGET_ENTROPY,
    TAU,
    VAL_SEEDS,
    WARMUP_STEPS,
)
from utils.replay_buffer import ReplayBuffer

UPDATE_EVERY     = 4
UPDATES_PER_STEP = 2


class Trainer:
    """Trains one shared MLP SAC Actor and Twin Critics across 6 drones."""

    def __init__(
        self,
        seed: int | None = None,
        max_episodes: int | None = None,
        checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR,
        model_arch: str = MODEL_ARCH,
    ):
        if model_arch not in SUPPORTED_MODEL_ARCHS:
            raise ValueError(
                f"Unsupported model_arch '{model_arch}'. Expected one of {SUPPORTED_MODEL_ARCHS}."
            )
        self.model_arch = model_arch
        self.seed = seed
        self.max_episodes = max_episodes if max_episodes is not None else MAX_EPISODES
        self.checkpoint_dir = checkpoint_dir
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.env = SwarmEnv(seed=seed)
        self.planner = self.env.planner

        if self.model_arch == FUSION_MODEL_ARCH:
            self.encoder = FusionEncoder()
            self.encoder_target = copy.deepcopy(self.encoder)
            for p in self.encoder_target.parameters():
                p.requires_grad = False
            self.actor = SACActorNet(FUSION_ACTOR_INPUT_DIM, ACTION_DIM)
            self.critic = SACCriticNet(FUSION_DIM, ACTION_DIM)
        else:
            self.encoder = None
            self.encoder_target = None
            self.actor = SACActorNet(STATE_DIM, ACTION_DIM)
            self.critic = SACCriticNet(STATE_DIM, ACTION_DIM)

        self.critic_target = copy.deepcopy(self.critic)
        for p in self.critic_target.parameters():
            p.requires_grad = False

        self.log_alpha = torch.tensor(np.log(0.2), requires_grad=True)
        self.alpha_min = 0.05
        self.target_entropy = torch.tensor(TARGET_ENTROPY)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=LR_ACTOR)
        critic_params = list(self.critic.parameters())
        if self.encoder is not None:
            critic_params.extend(self.encoder.parameters())
        self.critic_opt = torch.optim.Adam(critic_params, lr=LR_CRITIC)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=LR_ALPHA)

        self.buf = ReplayBuffer(BUFFER_SIZE)
        self.metrics = Metrics()
        self.start_ep = 0
        self.total_steps = 0
        self.best_ep_reward = -float("inf")
        self.best_val_score = (-1.0, -1.0, -float("inf"), -float("inf"), -1.0)
        self.best_snapshot = None
        self.training_records = []

        self.current_ep = 0
        self.is_training = False
        self.log_events = []
        self.last_c_loss = 0.0
        self.last_a_loss = 0.0
        self.last_alpha = 0.2
        self.last_alpha_loss = 0.0

    @property
    def alpha(self):
        return self.log_alpha.exp().clamp(min=self.alpha_min)

    def _soft_update(self, online, target):
        for po, pt in zip(online.parameters(), target.parameters()):
            pt.data.copy_(TAU * po.data + (1.0 - TAU) * pt.data)

    def _encode_obs(self, obs_np):
        """Convert (6, 20) observation array into Actor input features."""
        s_t = torch.as_tensor(obs_np, dtype=torch.float32)
        if self.encoder is None:
            return s_t
        alive_mask = s_t[:, 5] > 0.5
        return self.encoder(s_t, alive_mask)

    def _update(self):
        """One SAC gradient step: critic -> actor -> temperature -> target sync."""
        if len(self.buf) < WARMUP_STEPS:
            return None, None, None, None

        if self.encoder is not None:
            return self._update_fusion()

        s, a, r, ns, d = self.buf.sample(BATCH)

        with torch.no_grad():
            next_a, next_logp = self.actor.sample(ns)
            q1_next, q2_next = self.critic_target(ns, next_a)
            q_next = torch.min(q1_next, q2_next) - self.alpha.detach() * next_logp
            q_target = r + GAMMA * (1.0 - d) * q_next

        q1_pred, q2_pred = self.critic(s, a)
        c_loss = F.mse_loss(q1_pred, q_target) + F.mse_loss(q2_pred, q_target)

        self.critic_opt.zero_grad()
        c_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_opt.step()

        a_new, logp_new = self.actor.sample(s)
        q1_new = self.critic.q1_only(s, a_new)
        a_loss = (self.alpha.detach() * logp_new - q1_new).mean()

        self.actor_opt.zero_grad()
        a_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_opt.step()

        with torch.no_grad():
            _, logp_new2 = self.actor.sample(s)
        alpha_loss = (-self.log_alpha * (logp_new2 + self.target_entropy)).mean()

        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        self._soft_update(self.critic, self.critic_target)

        return c_loss.item() / 2, a_loss.item(), self.alpha.item(), alpha_loss.item()

    def _update_fusion(self):
        """One Fusion-SAC step: Critic trains online encoder; Actor receives detached features."""
        s, a, r, ns, d = self.buf.sample_swarm(BATCH)
        s_mask = s[..., 5] > 0.5
        ns_mask = ns[..., 5] > 0.5

        with torch.no_grad():
            ns_fused = self.encoder_target(ns, ns_mask).reshape(-1, FUSION_DIM)
            next_a, next_logp = self.actor.sample(ns_fused)
            q1_next, q2_next = self.critic_target(ns_fused, next_a)
            q_next = torch.min(q1_next, q2_next) - self.alpha.detach() * next_logp
            r_flat = r.reshape(-1, 1)
            d_flat = d.reshape(-1, 1)
            q_target = r_flat + GAMMA * (1.0 - d_flat) * q_next

        s_fused = self.encoder(s, s_mask).reshape(-1, FUSION_DIM)
        a_flat = a.reshape(-1, ACTION_DIM)
        q1_pred, q2_pred = self.critic(s_fused, a_flat)
        c_loss = F.mse_loss(q1_pred, q_target) + F.mse_loss(q2_pred, q_target)

        self.critic_opt.zero_grad()
        c_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.critic.parameters()) + list(self.encoder.parameters()), 1.0
        )
        self.critic_opt.step()

        # Detach fused features so the Actor update never mutates encoder weights,
        # and freeze Critic params so Critic grads are not accumulated during Actor backward.
        s_fused_det = s_fused.detach()
        for p in self.critic.parameters():
            p.requires_grad_(False)
        try:
            a_new, logp_new = self.actor.sample(s_fused_det)
            q1_new = self.critic.q1_only(s_fused_det, a_new)
            a_loss = (self.alpha.detach() * logp_new - q1_new).mean()

            self.actor_opt.zero_grad()
            a_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_opt.step()
        finally:
            for p in self.critic.parameters():
                p.requires_grad_(True)

        with torch.no_grad():
            _, logp_new2 = self.actor.sample(s_fused_det)
        alpha_loss = (-self.log_alpha * (logp_new2 + self.target_entropy)).mean()

        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        self._soft_update(self.critic, self.critic_target)
        self._soft_update(self.encoder, self.encoder_target)

        return c_loss.item() / 2, a_loss.item(), self.alpha.item(), alpha_loss.item()

    def _validate(self):
        """Evaluate current Actor deterministically on fixed VAL_SEEDS (Phase 3)."""
        actor_was_training = self.actor.training
        enc_was_training = self.encoder.training if self.encoder is not None else False
        self.actor.eval()
        if self.encoder is not None:
            self.encoder.eval()

        val_env = SwarmEnv()
        val_env.curriculum_ep = 225
        succs, covs, cols, rews, engs = [], [], [], [], []
        try:
            for seed in VAL_SEEDS:
                s = val_env.reset(seed=seed)
                ep_r = 0.0
                done = False
                while not done:
                    with torch.no_grad():
                        feat = self._encode_obs(s)
                        a = self.actor.deterministic(feat).numpy()
                    s, r, done = val_env.step(a)
                    ep_r += float(r.mean())
                m = val_env.episode_metrics()
                succs.append(1.0 if m["mission_success"] else 0.0)
                covs.append(m["unique_target_coverage"])
                cols.append(float(m["total_collisions"]))
                rews.append(ep_r)
                engs.append(m["mean_energy"])
        finally:
            self.actor.train(actor_was_training)
            if self.encoder is not None:
                self.encoder.train(enc_was_training)

        score = (
            float(np.mean(succs)),
            float(np.mean(covs)),
            -float(np.mean(cols)),
            float(np.mean(rews)),
            float(np.mean(engs)),
        )
        return score, {
            "val_success": score[0],
            "val_coverage": score[1],
            "val_collisions": -score[2],
            "val_reward": score[3],
            "val_energy": score[4],
        }

    def _capture_snapshot(self):
        snap = {
            "actor": copy.deepcopy(self.actor.state_dict()),
            "critic": copy.deepcopy(self.critic.state_dict()),
        }
        if self.encoder is not None:
            snap["encoder"] = copy.deepcopy(self.encoder.state_dict())
        return snap

    def _restore_snapshot(self, snap):
        self.actor.load_state_dict(snap["actor"])
        self.critic.load_state_dict(snap["critic"])
        if self.encoder is not None and "encoder" in snap:
            self.encoder.load_state_dict(snap["encoder"])

    def save_latest(self, next_ep: int):
        """Save full resumable training state into `<checkpoint_dir>/latest/`."""
        latest_dir = os.path.join(self.checkpoint_dir, "latest")
        state = {
            "model_arch": self.model_arch,
            "next_ep": next_ep,
            "total_steps": self.total_steps,
            "best_ep_reward": self.best_ep_reward,
            "best_val_score": self.best_val_score,
            "best_snapshot": self.best_snapshot,
            "training_records": self.training_records,
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "encoder": self.encoder.state_dict() if self.encoder is not None else None,
            "encoder_target": self.encoder_target.state_dict() if self.encoder_target is not None else None,
            "log_alpha": self.log_alpha.detach().clone(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "alpha_opt": self.alpha_opt.state_dict(),
            "metrics": copy.deepcopy(self.metrics),
            "rng_python": random.getstate(),
            "rng_numpy": np.random.get_state(),
            "rng_torch": torch.get_rng_state(),
            "rng_env": self.env.rng.bit_generator.state,
        }
        save_training_state(
            latest_dir,
            state=state,
            replay_buffer_items=list(self.buf.buf),
            training_seed=self.seed,
            training_episodes=self.max_episodes,
            model_arch=self.model_arch,
        )
        return latest_dir

    def resume_from(self, latest_dir: str):
        """Restore full training state and replay buffer from `latest_dir`."""
        state, buf_items, _ = load_training_state(
            latest_dir, expected_model_arch=self.model_arch
        )
        self.start_ep = int(state["next_ep"])
        self.current_ep = self.start_ep
        self.total_steps = int(state["total_steps"])
        self.best_ep_reward = float(state["best_ep_reward"])
        self.best_val_score = tuple(state["best_val_score"])
        self.best_snapshot = state["best_snapshot"]
        self.training_records = list(state.get("training_records", []))

        self.actor.load_state_dict(state["actor"])
        self.critic.load_state_dict(state["critic"])
        self.critic_target.load_state_dict(state["critic_target"])
        if self.encoder is not None:
            self.encoder.load_state_dict(state["encoder"])
            self.encoder_target.load_state_dict(state["encoder_target"])

        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"])
        self.actor_opt.load_state_dict(state["actor_opt"])
        self.critic_opt.load_state_dict(state["critic_opt"])
        self.alpha_opt.load_state_dict(state["alpha_opt"])
        self.metrics = state["metrics"]

        self.buf.buf.clear()
        self.buf.buf.extend(buf_items)

        random.setstate(state["rng_python"])
        np.random.set_state(state["rng_numpy"])
        torch.set_rng_state(state["rng_torch"])
        self.env.rng.bit_generator.state = state["rng_env"]
        return self.start_ep

    def _save_training_artifacts(self):
        """Persist per-episode training CSV and learning curve plots."""
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        if not self.training_records:
            return
        csv_path = os.path.join(self.checkpoint_dir, "training_log.csv")
        fieldnames = list(self.training_records[0].keys())
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.training_records)

        eps = [r["episode"] for r in self.training_records]
        rews = [r["reward"] for r in self.training_records]
        covs = [r["unique_target_coverage"] * 100.0 for r in self.training_records]
        cols = [r["total_collisions"] for r in self.training_records]

        fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.8), dpi=120)
        axes[0].plot(eps, rews, color="#3b82f6", lw=1.2)
        axes[0].set_title("Episode Reward")
        axes[0].set_xlabel("Episode")
        axes[0].grid(alpha=0.3)

        axes[1].plot(eps, covs, color="#10b981", lw=1.2)
        axes[1].set_title("Target Coverage (%)")
        axes[1].set_xlabel("Episode")
        axes[1].grid(alpha=0.3)

        axes[2].plot(eps, cols, color="#ef4444", lw=1.2)
        axes[2].set_title("Total Collisions")
        axes[2].set_xlabel("Episode")
        axes[2].grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(os.path.join(self.checkpoint_dir, "training_curves.png"))
        plt.close(fig)

    def train(self):
        """Full training run: curriculum episodes -> SAC updates -> validation -> save."""
        self.is_training = True

        for ep in tqdm(range(self.start_ep, self.max_episodes)):
            self.current_ep = ep + 1
            self.env.curriculum_ep = ep
            s = self.env.reset()
            ep_r = 0.0
            done = False

            while not done:
                with torch.no_grad():
                    if self.total_steps < WARMUP_STEPS:
                        a = np.random.uniform(-1, 1, (NUM_DRONES, ACTION_DIM)).astype(np.float32)
                    else:
                        feat = self._encode_obs(s)
                        a = self.actor.sample(feat)[0].numpy()

                ns, r, done = self.env.step(a)
                term_arr = self.env.terminated.astype(np.float32)
                self.buf.add(s, a, r / REWARD_SCALE, ns, term_arr)
                self.total_steps += 1

                if self.total_steps % UPDATE_EVERY == 0:
                    for _ in range(UPDATES_PER_STEP):
                        c, al, alpha, al_loss = self._update()
                        if c is not None:
                            self.last_c_loss = c
                            self.last_a_loss = al
                            self.last_alpha = alpha
                            self.last_alpha_loss = al_loss

                s = ns
                ep_r += float(r.mean())

            if ep_r > self.best_ep_reward:
                self.best_ep_reward = ep_r

            ep_stats = self.env.episode_metrics()
            n_failed = ep_stats["drones_failed"]
            n_targets_hit = len(self.env.targets_reached)
            coordination = ep_stats["coordination"]
            phase = self.env._curriculum_phase()
            mission = self.planner.mission_summary()
            rem_energy = ep_stats["mean_energy"]

            self.training_records.append({
                "episode": ep + 1,
                "curriculum_phase": phase,
                "episode_length": self.env.t,
                "reward": round(ep_r, 4),
                "mission_success": int(ep_stats["mission_success"]),
                "unique_target_coverage": round(ep_stats["unique_target_coverage"], 4),
                "targets_completed": len(self.env.global_targets_reached),
                "obstacle_collisions": ep_stats["obstacle_collisions"],
                "drone_collisions": ep_stats["drone_collisions"],
                "total_collisions": ep_stats["total_collisions"],
                "energy_consumed": round(1.0 - rem_energy, 4),
                "remaining_energy": round(rem_energy, 4),
                "drones_failed": n_failed,
                "actor_loss": round(float(self.last_a_loss), 6),
                "critic_loss": round(float(self.last_c_loss), 6),
                "alpha": round(float(self.last_alpha), 6),
            })

            self.metrics.log(
                reward=ep_r, targets_hit=n_targets_hit,
                drones_failed=n_failed, coordination=coordination,
                a_loss=self.last_a_loss if self.last_c_loss else None,
                c_loss=self.last_c_loss if self.last_c_loss else None,
                mission_phase=mission["final_phase"],
                duplicate_visits=ep_stats["duplicate_visits"],
                obstacle_encounters=ep_stats["near_obstacle_steps"],
                mean_energy=rem_energy,
                mission_success=ep_stats["mission_success"],
            )

            log_str = (
                f"Episode {ep+1} | Reward {ep_r:+.1f} | Mission {mission['final_phase']} | "
                f"Targets {n_targets_hit} | Failures {n_failed} | Coord {coordination:.2f} | "
            )
            if self.last_c_loss:
                log_str += f"Critic: {self.last_c_loss:.4f} | Actor: {self.last_a_loss:.3f} | Alpha: {self.last_alpha:.3f}"
            else:
                log_str += "Warmup"
            self.log_events.append(log_str)
            if len(self.log_events) > 100:
                self.log_events.pop(0)
            print(log_str)

            if (ep + 1) % EVAL_EVERY == 0 or (ep + 1) == self.max_episodes:
                val_score, val_info = self._validate()
                if val_score > self.best_val_score or self.best_snapshot is None:
                    self.best_val_score = val_score
                    self.best_snapshot = self._capture_snapshot()
                    save_checkpoints(
                        self.checkpoint_dir,
                        self.actor, self.critic,
                        training_seed=self.seed,
                        training_episodes=ep + 1,
                        encoder=self.encoder,
                        model_arch=self.model_arch,
                    )
                    print(
                        f"  [Validation] New best snapshot at ep {ep+1}: "
                        f"succ={val_info['val_success']*100:.0f}% cov={val_info['val_coverage']*100:.0f}% "
                        f"col={val_info['val_collisions']:.1f} rew={val_info['val_reward']:.1f}"
                    )

            if (ep + 1) % SAVE_EVERY == 0 or (ep + 1) == self.max_episodes:
                self.save_latest(next_ep=ep + 1)

        print("\n=== Training Complete ===")
        if self.best_snapshot is not None:
            self._restore_snapshot(self.best_snapshot)
            print(f"Restored consistent best snapshot (val_success={self.best_val_score[0]*100:.0f}%)")
        print(self.metrics.summary())

        ckpt_dir = save_checkpoints(
            self.checkpoint_dir,
            self.actor, self.critic,
            training_seed=self.seed,
            training_episodes=self.max_episodes,
            encoder=self.encoder,
            model_arch=self.model_arch,
        )
        self._save_training_artifacts()
        print(f"Saved best checkpoints + metadata to '{ckpt_dir}/'")
        self.log_events.append(f"Checkpoints Saved ({ckpt_dir}/)")
        self.is_training = False
