"""
DroneOps AI Trainer — SAC Edition
─────────────────────────────────────────
Algorithm: Soft Actor-Critic (SAC)
  - Entropy-regularised objective keeps policy from collapsing
  - Twin critics prevent Q overestimation
  - Automatic temperature tuning (alpha) — no manual noise schedule
  - No Ornstein-Uhlenbeck noise needed — stochastic actor handles exploration

Architecture — who learns and who doesn't
  All six drones share ONE actor and ONE critic (parameter sharing).
  A hierarchical MissionPlanner sits above the control stack: each step it
  reads swarm telemetry, tracks mission phase (SEARCH/RESCUE/RETURN) and
  objective status, and issues advisory per-drone directives — the plug-in
  point for future Dynamic Task Allocation. It is deterministic and does
  not feed the policy, so training trajectories are unaffected.
  Observations pass through a fusion pipeline:

      state (N,16) → MetaAdapter (FiLM) → GNN ┐
                                   └→ Transformer ┴→ concat (N,144)

  The three representation networks are FROZEN at initialisation and act as
  fixed random feature encoders. Rationale: they are shared between actor and
  critic, and letting both optimise them couples the two losses and causes
  circular instability — fixed weights give the critic stationary targets.
  Only the actor head, critic heads, and temperature alpha receive gradients.

Three complementary selection pressures act on the actor:
  1. SAC gradient steps (every UPDATE_EVERY env steps) — the main learner.
  2. Best-actor snapshot: if an episode scores below 70% of the best seen,
     the best weights are restored with small noise — a cheap collapse guard.
  3. EvolutionEngine: every EVOLVE_EVERY episodes a (1+λ) ES mutates the
     actor and keeps the champion — escapes local optima gradients can't.

Curriculum:
  Phase 0 (ep   0–74):  No obstacles, close targets, no failures
  Phase 1 (ep  75–149): 2 obstacles, rare failures
  Phase 2 (ep 150–224): 4 obstacles, 3 targets, occasional failures
  Phase 3 (ep 225–499): Full difficulty
"""

import copy
import csv
import os
import random
import torch
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from env.swarm_env import SwarmEnv
from ml.marl.actor  import SACActorNet
from ml.marl.critic import SACCriticNet
from ml.gnn.swarm_gnn import SwarmGNN
from ml.transformer.mission_transformer import MissionTransformer
from ml.meta.meta_adapter import MetaAdapter
from ml.evolution.evolution_engine import EvolutionEngine
from ml.planner.mission_planner import MissionPlanner
from utils.replay_buffer import ReplayBuffer
from utils.checkpoints import (
    DEFAULT_CHECKPOINT_DIR,
    load_training_state,
    save_checkpoints,
    save_training_state,
)
from utils.config import *
from metrics.logger import Metrics

UPDATE_EVERY     = 4   # update every 4 env steps — critic stabilises between updates
UPDATES_PER_STEP = 2   # gradient steps per update round


class Trainer:

    def __init__(
        self,
        seed: int | None = None,
        max_episodes: int | None = None,
        checkpoint_dir: str = DEFAULT_CHECKPOINT_DIR,
        use_representation: bool = True,
    ):
        self.seed = seed
        self.max_episodes = max_episodes if max_episodes is not None else MAX_EPISODES
        self.checkpoint_dir = checkpoint_dir
        self.use_representation = use_representation
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)

        self.env = SwarmEnv(seed=seed)

        # Single source of truth: MissionPlanner owned by SwarmEnv
        self.planner = self.env.planner

        in_dim = FUSED_DIM if use_representation else STATE_DIM
        self._in_dim = in_dim

        # Actor — stochastic Gaussian policy
        self.actor  = SACActorNet(in_dim, ACTION_DIM)

        # Twin critics
        self.critic        = SACCriticNet(in_dim, ACTION_DIM)
        self.critic_target = copy.deepcopy(self.critic)
        for p in self.critic_target.parameters():
            p.requires_grad = False

        if use_representation:
            self.gnn   = SwarmGNN(STATE_DIM)
            self.trans = MissionTransformer(STATE_DIM)
            self.meta  = MetaAdapter(STATE_DIM)

            self.gnn_target   = copy.deepcopy(self.gnn)
            self.trans_target = copy.deepcopy(self.trans)
            self.meta_target  = copy.deepcopy(self.meta)
            for net in [self.gnn_target, self.trans_target, self.meta_target]:
                for p in net.parameters():
                    p.requires_grad = False
            self._rep_params = (
                list(self.meta.parameters())
                + list(self.gnn.parameters())
                + list(self.trans.parameters())
            )
        else:
            self.gnn = self.trans = self.meta = None
            self.gnn_target = self.trans_target = self.meta_target = None
            self._rep_params = []

        # Temperature (alpha) — learnable, starts at 0.2, minimum 0.05
        self.log_alpha     = torch.tensor(np.log(0.2), requires_grad=True)
        self.alpha_min     = 0.05
        self.target_entropy = torch.tensor(TARGET_ENTROPY)

        # Optimisers — critic co-trains the representation encoders; actor uses detached features
        self.actor_opt  = torch.optim.Adam(self.actor.parameters(), lr=LR_ACTOR)
        self.critic_opt = torch.optim.Adam(
            list(self.critic.parameters()) + self._rep_params, lr=LR_CRITIC
        )
        self.alpha_opt  = torch.optim.Adam([self.log_alpha], lr=LR_ALPHA)

        self.evo            = EvolutionEngine(self.actor, pop_size=EVOLVE_POP, sigma=EVOLVE_SIGMA)
        self.buf            = ReplayBuffer(BUFFER_SIZE)
        self.metrics        = Metrics()
        self.start_ep       = 0
        self.total_steps    = 0
        self.best_ep_reward = -float('inf')
        self.best_val_score = (-1.0, -1.0, -float('inf'), -float('inf'), -1.0)
        self.best_snapshot  = None
        self.training_records = []

        # Expose state for dashboard
        self.current_ep = 0
        self.is_training = False
        self.log_events = []
        self.last_c_loss = 0.0
        self.last_a_loss = 0.0
        self.last_alpha = 0.2
        self.last_alpha_loss = 0.0

    @property
    def alpha(self):
        # Clamp so alpha never drops below alpha_min
        return self.log_alpha.exp().clamp(min=self.alpha_min)

    # ── Fusion pipeline ───────────────────────────────────────────────

    def _fuse(self, s_t, meta_net, gnn_net, trans_net, mask=None):
        """Build the fused per-drone embedding: [adapted | gnn | transformer],
        or pass raw states directly when `use_representation=False` (ablation).
        """
        if not self.use_representation:
            return s_t
        if mask is None:
            mask = s_t[..., 5] > 0.5
        adapted = meta_net(s_t, mask=mask)
        gnn_ctx = gnn_net(adapted, mask=mask)
        mission = trans_net(adapted, mask=mask)
        return torch.cat([adapted, gnn_ctx, mission], dim=-1)

    def _soft_update(self, online, target):
        """Polyak-average online parameters into the target network (rate TAU)."""
        if online is None or target is None:
            return
        for po, pt in zip(online.parameters(), target.parameters()):
            pt.data.copy_(TAU * po.data + (1.0 - TAU) * pt.data)

    # ── SAC update ────────────────────────────────────────────────────

    def _update(self):
        """One SAC gradient step: critic → actor → temperature → target sync.

        Returns (critic_loss, actor_loss, alpha, alpha_loss) or (None, None, None, None)
        while the replay buffer is still warming up.
        """
        if len(self.buf) < WARMUP_STEPS:
            return None, None, None, None

        s, a, r, ns, d = self.buf.sample(BATCH)
        B, N = BATCH, NUM_DRONES

        # Un-flatten to (B, N, ·) so the fusion nets can pool across the
        # swarm dimension, then re-flatten: each drone becomes an
        # independent SAC sample that shares its swarm's context.
        s_r  = s.view(B, N, STATE_DIM)
        ns_r = ns.view(B, N, STATE_DIM)

        fused_s  = self._fuse(s_r,  self.meta,        self.gnn,        self.trans
                               ).view(B * N, self._in_dim)
        fused_ns = self._fuse(ns_r, self.meta_target, self.gnn_target, self.trans_target
                               ).view(B * N, self._in_dim)

        # ── Critic update ─────────────────────────────────────────────
        # Soft Bellman target: r + γ(1-d)·[min(Q1',Q2') - α·logπ(a'|s')]
        # min over twin critics counters overestimation bias; the -α·logπ
        # term folds the entropy objective into the value estimate.
        with torch.no_grad():
            next_a, next_logp = self.actor.sample(fused_ns)
            q1_next, q2_next  = self.critic_target(fused_ns, next_a)
            q_next     = torch.min(q1_next, q2_next) - self.alpha.detach() * next_logp
            q_target   = r + GAMMA * (1.0 - d) * q_next

        q1_pred, q2_pred = self.critic(fused_s, a)
        c_loss = F.mse_loss(q1_pred, q_target) + F.mse_loss(q2_pred, q_target)

        self.critic_opt.zero_grad()
        c_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            list(self.critic.parameters()) + self._rep_params, 1.0
        )
        self.critic_opt.step()

        # ── Actor update (uses detached representation features) ────────
        fused_s_det = fused_s.detach()
        a_new, logp_new = self.actor.sample(fused_s_det)
        q1_new = self.critic.q1_only(fused_s_det, a_new)

        # SAC actor loss: minimise (alpha * log_pi - Q)
        # This has a natural fixed point — no unbounded drift
        a_loss = (self.alpha.detach() * logp_new - q1_new).mean()

        self.actor_opt.zero_grad()
        a_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_opt.step()

        # ── Temperature (alpha) update ────────────────────────────────
        # Automatically adjust entropy: if policy is too deterministic,
        # raise alpha to encourage exploration; if too random, lower it.
        with torch.no_grad():
            _, logp_new2 = self.actor.sample(fused_s_det)
        alpha_loss = (-self.log_alpha * (logp_new2 + self.target_entropy)).mean()

        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()

        # Soft-update critic and target representation encoders
        self._soft_update(self.critic, self.critic_target)
        self._soft_update(self.meta,   self.meta_target)
        self._soft_update(self.gnn,    self.gnn_target)
        self._soft_update(self.trans,  self.trans_target)

        return c_loss.item() / 2, a_loss.item(), self.alpha.item(), alpha_loss.item()

    # ── Evolution & validation rollouts ───────────────────────────────

    def _fitness(self, actor):
        """Evaluate `actor` deterministically on fixed EVO_SEEDS at current curriculum."""
        eval_env = SwarmEnv()
        eval_env.curriculum_ep = self.env.curriculum_ep
        total_r = 0.0
        for seed in EVO_SEEDS:
            s    = eval_env.reset(seed=seed)
            ep_r = 0.0
            done = False
            while not done:
                with torch.no_grad():
                    fused = self._fuse(torch.FloatTensor(s),
                                       self.meta, self.gnn, self.trans)
                    a = actor.deterministic(fused).numpy()
                s, r, done = eval_env.step(a)
                ep_r += float(r.mean())
            total_r += ep_r
        return total_r / len(EVO_SEEDS)

    def _validate(self):
        """Evaluate current policy deterministically on fixed VAL_SEEDS (Phase 3).

        Returns (selection_tuple, summary_dict) where `selection_tuple`
        prioritizes mission success, unique target coverage, fewer collisions,
        reward, and remaining energy.
        """
        val_env = SwarmEnv()
        val_env.curriculum_ep = 225
        succs, covs, cols, rews, engs = [], [], [], [], []
        for seed in VAL_SEEDS:
            s = val_env.reset(seed=seed)
            ep_r = 0.0
            done = False
            while not done:
                with torch.no_grad():
                    fused = self._fuse(torch.FloatTensor(s),
                                       self.meta, self.gnn, self.trans)
                    a = self.actor.deterministic(fused).numpy()
                s, r, done = val_env.step(a)
                ep_r += float(r.mean())
            m = val_env.episode_metrics()
            succs.append(1.0 if m["mission_success"] else 0.0)
            covs.append(m["unique_target_coverage"])
            cols.append(float(m["total_collisions"]))
            rews.append(ep_r)
            engs.append(m["mean_energy"])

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
        """Capture one consistent snapshot of Actor + Critic + representation encoders."""
        return {
            "actor": copy.deepcopy(self.actor.state_dict()),
            "critic": copy.deepcopy(self.critic.state_dict()),
            "meta": copy.deepcopy(self.meta.state_dict()) if self.meta is not None else None,
            "gnn": copy.deepcopy(self.gnn.state_dict()) if self.gnn is not None else None,
            "trans": copy.deepcopy(self.trans.state_dict()) if self.trans is not None else None,
        }

    def _restore_snapshot(self, snap):
        """Restore a consistent snapshot across Actor, Critic, and encoders."""
        self.actor.load_state_dict(snap["actor"])
        self.critic.load_state_dict(snap["critic"])
        if self.meta is not None and snap["meta"] is not None:
            self.meta.load_state_dict(snap["meta"])
        if self.gnn is not None and snap["gnn"] is not None:
            self.gnn.load_state_dict(snap["gnn"])
        if self.trans is not None and snap["trans"] is not None:
            self.trans.load_state_dict(snap["trans"])

    def save_latest(self, next_ep: int):
        """Save full resumable training state into `<checkpoint_dir>/latest/`."""
        latest_dir = os.path.join(self.checkpoint_dir, "latest")
        state = {
            "next_ep": next_ep,
            "total_steps": self.total_steps,
            "best_ep_reward": self.best_ep_reward,
            "best_val_score": self.best_val_score,
            "best_snapshot": self.best_snapshot,
            "training_records": self.training_records,
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "meta": self.meta.state_dict() if self.meta is not None else None,
            "meta_target": self.meta_target.state_dict() if self.meta_target is not None else None,
            "gnn": self.gnn.state_dict() if self.gnn is not None else None,
            "gnn_target": self.gnn_target.state_dict() if self.gnn_target is not None else None,
            "trans": self.trans.state_dict() if self.trans is not None else None,
            "trans_target": self.trans_target.state_dict() if self.trans_target is not None else None,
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
            use_representation=self.use_representation,
        )
        return latest_dir

    def resume_from(self, latest_dir: str):
        """Restore full training state and replay buffer from `latest_dir`."""
        state, buf_items, _ = load_training_state(latest_dir)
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
        if self.use_representation:
            self.meta.load_state_dict(state["meta"])
            self.meta_target.load_state_dict(state["meta_target"])
            self.gnn.load_state_dict(state["gnn"])
            self.gnn_target.load_state_dict(state["gnn_target"])
            self.trans.load_state_dict(state["trans"])
            self.trans_target.load_state_dict(state["trans_target"])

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

    # ── Main training loop ────────────────────────────────────────────

    def train(self):
        """Full training run: curriculum episodes → SAC updates → evolution → save."""
        self.is_training = True

        for ep in tqdm(range(self.start_ep, self.max_episodes)):
            self.current_ep = ep + 1
            # Tell environment which episode we're on (for curriculum)
            self.env.curriculum_ep = ep
            s    = self.env.reset()
            ep_r = 0.0
            done = False

            while not done:
                s_t = torch.FloatTensor(s)
                with torch.no_grad():
                    fused = self._fuse(s_t, self.meta, self.gnn, self.trans)
                    # During warmup use random actions; then sample from policy
                    if self.total_steps < WARMUP_STEPS:
                        a = np.random.uniform(-1, 1, (NUM_DRONES, ACTION_DIM)).astype(np.float32)
                    else:
                        a = self.actor.sample(fused)[0].numpy()

                ns, r, done = self.env.step(a)
                # Use per-drone genuine termination (dead drones), NOT time-limit truncation
                term_arr    = self.env.terminated.astype(np.float32)
                self.buf.add(s, a, r / REWARD_SCALE, ns, term_arr)  # scale rewards
                self.total_steps += 1

                if self.total_steps % UPDATE_EVERY == 0:
                    for _ in range(UPDATES_PER_STEP):
                        c, al, alpha, al_loss = self._update()
                        if c is not None:
                            self.last_c_loss  = c
                            self.last_a_loss  = al
                            self.last_alpha   = alpha
                            self.last_alpha_loss = al_loss

                s     = ns
                ep_r += float(r.mean())

            if ep_r > self.best_ep_reward:
                self.best_ep_reward = ep_r

            ep_stats        = self.env.episode_metrics()
            n_failed        = ep_stats["drones_failed"]
            n_targets_hit   = len(self.env.targets_reached)
            coordination    = ep_stats["coordination"]
            phase           = self.env._curriculum_phase()
            mission         = self.planner.mission_summary()

            self.training_records.append({
                "episode": ep + 1,
                "curriculum_phase": phase,
                "reward": round(ep_r, 4),
                "mission_success": int(ep_stats["mission_success"]),
                "unique_target_coverage": round(ep_stats["unique_target_coverage"], 4),
                "targets_completed": len(self.env.global_targets_reached),
                "obstacle_collisions": ep_stats["obstacle_collisions"],
                "drone_collisions": ep_stats["drone_collisions"],
                "total_collisions": ep_stats["total_collisions"],
                "remaining_energy": round(ep_stats["mean_energy"], 4),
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
                mean_energy=ep_stats["mean_energy"],
                mission_success=ep_stats["mission_success"],
            )

            log_str = (f"Episode {ep+1} | Reward {ep_r:+.1f} | Mission {mission['final_phase']} | "
                       f"Targets {n_targets_hit} | Failures {n_failed} | "
                       f"Coord {coordination:.2f} | ")
            if self.last_c_loss:
                log_str += f"Critic: {self.last_c_loss:.4f} | Actor: {self.last_a_loss:.3f} | Alpha: {self.last_alpha:.3f}"
            else:
                log_str += "Warmup"
            self.log_events.append(log_str)
            if len(self.log_events) > 100:
                self.log_events.pop(0)
            print(log_str)

            if (ep + 1) % EVOLVE_EVERY == 0:
                print(f"\n  [Evolution] Running {EVOLVE_POP} mutants on EVO_SEEDS...")
                best_actor, best_score, improved = self.evo.evolve(self._fitness)
                if improved:
                    print(f"  [Evolution] Improved to {best_score:.2f}")
                else:
                    print(f"  [Evolution] No improvement (best mutant: {best_score:.2f})")
                self.metrics.log_evolution(best_score)

            if (ep + 1) % EVAL_EVERY == 0 or (ep + 1) == self.max_episodes:
                val_score, val_info = self._validate()
                if val_score > self.best_val_score or self.best_snapshot is None:
                    self.best_val_score = val_score
                    self.best_snapshot = self._capture_snapshot()
                    save_checkpoints(
                        self.checkpoint_dir,
                        self.actor, self.critic, self.gnn, self.trans, self.meta,
                        training_seed=self.seed,
                        training_episodes=ep + 1,
                        use_representation=self.use_representation,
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
            self.actor, self.critic, self.gnn, self.trans, self.meta,
            training_seed=self.seed,
            training_episodes=self.max_episodes,
            use_representation=self.use_representation,
        )
        self._save_training_artifacts()
        print(f"Saved consistent best checkpoints + metadata to '{ckpt_dir}/'")
        self.log_events.append(f"Checkpoints Saved ({ckpt_dir}/)")
        self.is_training = False