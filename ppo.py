# ppo_discrete.py
# Minimal-yet-solid PPO (clipped) for discrete-action Gym/Gymnasium envs.
# Usage:
#   pip install "gymnasium[classic-control]" torch numpy
#   python ppo_discrete.py --env CartPole-v1 --total-steps 200_000

import argparse, math, os, random, time
from dataclasses import dataclass
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Gym / Gymnasium compatibility ---------------------------------------------
try:
    import gymnasium as gym
except Exception:
    import gym

# -------------------------- Utils & Buffer ----------------------------------

def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

@dataclass
class Trajectory:
    obs: np.ndarray
    acts: np.ndarray
    logps: np.ndarray
    rews: np.ndarray
    dones: np.ndarray
    vals: np.ndarray

class RolloutBuffer:
    def __init__(self, obs_shape, size, device):
        self.device = device
        self.ptr = 0
        self.size = size
        self.obs = np.zeros((size, *obs_shape), dtype=np.float32)
        self.acts = np.zeros((size,), dtype=np.int64)
        self.logps = np.zeros((size,), dtype=np.float32)
        self.rews = np.zeros((size,), dtype=np.float32)
        self.dones = np.zeros((size,), dtype=np.float32)
        self.vals = np.zeros((size,), dtype=np.float32)

    def add(self, obs, act, logp, rew, done, val):
        self.obs[self.ptr] = obs
        self.acts[self.ptr] = act
        self.logps[self.ptr] = logp
        self.rews[self.ptr] = rew
        self.dones[self.ptr] = done
        self.vals[self.ptr] = val
        self.ptr += 1

    def compute_gae(self, last_val, gamma, lam):
        adv = np.zeros_like(self.rews)
        gae = 0.0
        for t in reversed(range(self.size)):
            nonterminal = 1.0 - self.dones[t]
            next_val = last_val if t == self.size - 1 else self.vals[t + 1]
            delta = self.rews[t] + gamma * next_val * nonterminal - self.vals[t]
            gae = delta + gamma * lam * nonterminal * gae
            adv[t] = gae
        ret = adv + self.vals
        # Normalize advantages:
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        # Convert to tensors:
        return (
            torch.tensor(self.obs, dtype=torch.float32, device=self.device),
            torch.tensor(self.acts, dtype=torch.long, device=self.device),
            torch.tensor(self.logps, dtype=torch.float32, device=self.device),
            torch.tensor(adv, dtype=torch.float32, device=self.device),
            torch.tensor(ret, dtype=torch.float32, device=self.device),
        )

# ----------------------------- Model ----------------------------------------

class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
        )
        self.pi = nn.Linear(hidden, n_actions)
        self.v  = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.net(x)
        logits = self.pi(h)
        value = self.v(h).squeeze(-1)
        return logits, value

    def act(self, obs: torch.Tensor):
        logits, value = self.forward(obs)
        dist = torch.distributions.Categorical(logits=logits)
        action = dist.sample()
        logp = dist.log_prob(action)
        return action, logp, value

    def evaluate_actions(self, obs, actions):
        logits, values = self.forward(obs)
        dist = torch.distributions.Categorical(logits=logits)
        logp = dist.log_prob(actions)
        entropy = dist.entropy().mean()
        return logp, entropy, values

# ----------------------------- PPO Trainer ----------------------------------

class PPO:
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        lr=3e-4,
        clip=0.2,
        epochs=10,
        minibatch_size=64,
        vf_coef=0.5,
        ent_coef=0.01,
        max_grad_norm=0.5,
        device="cpu",
    ):
        self.device = device
        self.ac = ActorCritic(obs_dim, n_actions).to(device)
        self.opt = optim.Adam(self.ac.parameters(), lr=lr, eps=1e-5)
        self.clip = clip
        self.epochs = epochs
        self.mb = minibatch_size
        self.vf_coef = vf_coef
        self.ent_coef = ent_coef
        self.max_grad_norm = max_grad_norm

    @torch.no_grad()
    def select_action(self, obs_np):
        obs_t = torch.tensor(obs_np, dtype=torch.float32, device=self.device).unsqueeze(0)
        a, logp, v = self.ac.act(obs_t)
        return int(a.item()), float(logp.item()), float(v.item())

    def update(self, obs, acts, old_logps, adv, ret):
        n = obs.size(0)
        idx = np.arange(n)
        pi_losses = []; v_losses = []; entropies = []; clip_fracs = []
        for _ in range(self.epochs):
            np.random.shuffle(idx)
            for start in range(0, n, self.mb):
                mb_idx = torch.tensor(idx[start:start+self.mb], device=self.device)
                mb_obs, mb_acts = obs[mb_idx], acts[mb_idx]
                mb_old_logps, mb_adv, mb_ret = old_logps[mb_idx], adv[mb_idx], ret[mb_idx]

                logp, entropy, values = self.ac.evaluate_actions(mb_obs, mb_acts)
                ratio = (logp - mb_old_logps).exp()

                # Policy loss (clipped surrogate)
                unclipped = ratio * mb_adv
                clipped = torch.clamp(ratio, 1.0 - self.clip, 1.0 + self.clip) * mb_adv
                pi_loss = -torch.min(unclipped, clipped).mean()
                clip_fracs.append((ratio.gt(1.0 + self.clip) | ratio.lt(1.0 - self.clip)).float().mean().item())

                # Value loss (with optional clipping)
                with torch.no_grad():
                    v_clipped = values + (values - mb_ret).clamp(-self.clip, self.clip)
                v_loss_unclipped = (values - mb_ret).pow(2)
                v_loss_clipped = (v_clipped - mb_ret).pow(2)
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                loss = pi_loss + self.vf_coef * v_loss - self.ent_coef * entropy

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.ac.parameters(), self.max_grad_norm)
                self.opt.step()

                pi_losses.append(pi_loss.item()); v_losses.append(v_loss.item()); entropies.append(entropy.item())

        stats = {
            "policy_loss": float(np.mean(pi_losses)),
            "value_loss": float(np.mean(v_losses)),
            "entropy": float(np.mean(entropies)),
            "clip_frac": float(np.mean(clip_fracs)),
        }
        return stats

# ----------------------------- Training Loop --------------------------------

def make_env(env_id, seed):
    env = gym.make(env_id, render_mode="human")
    try:
        env.reset(seed=seed)
    except TypeError:
        env.seed(seed)
    return env

def train(args):
    set_seed(args.seed)
    device = torch.device("cuda") # if torch.cuda.is_available() and not args.cpu else "cpu"
    env = make_env(args.env, args.seed)
    assert isinstance(env.action_space, gym.spaces.Discrete), "This script supports discrete action spaces."
    obs_shape = env.observation_space.shape
    obs_dim = int(np.prod(obs_shape))
    n_actions = env.action_space.n

    agent = PPO(
        obs_dim=obs_dim,
        n_actions=n_actions,
        lr=args.lr,
        clip=args.clip,
        epochs=args.update_epochs,
        minibatch_size=args.minibatch,
        vf_coef=args.vf_coef,
        ent_coef=args.ent_coef,
        max_grad_norm=args.max_grad_norm,
        device=str(device),
    )

    # Storage per rollout
    buffer = RolloutBuffer(obs_shape, args.rollout_steps, device)
    global_step = 0
    ep_returns = []
    obs, _ = env.reset()
    ep_ret = 0.0
    ep_len = 0

    while global_step < args.total_steps:
        buffer.ptr = 0
        # Collect a rollout
        for _ in range(args.rollout_steps):
            action, logp, val = agent.select_action(obs)
            next_obs, rew, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            buffer.add(obs, action, logp, rew, float(done), val)

            ep_ret += rew; ep_len += 1
            obs = next_obs
            global_step += 1

            if done:
                ep_returns.append(ep_ret)
                obs, _ = env.reset()
                ep_ret = 0.0; ep_len = 0

            if global_step >= args.total_steps:
                break

        # Bootstrap value from last obs
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32, device=agent.device).unsqueeze(0)
            _, last_val = agent.ac(obs_t)
            last_val = float(last_val.item())

        obs_t, acts_t, logps_t, adv_t, ret_t = buffer.compute_gae(
            last_val=last_val, gamma=args.gamma, lam=args.gae_lambda
        )

        stats = agent.update(obs_t, acts_t, logps_t, adv_t, ret_t)

        if len(ep_returns) > 0 and (global_step // args.rollout_steps) % args.log_every == 0:
            print(
                f"step={global_step:7d} | "
                f"ep_return_mean={np.mean(ep_returns[-10:]):7.2f} | "
                f"pi_loss={stats['policy_loss']:.3f} | "
                f"v_loss={stats['value_loss']:.3f} | "
                f"entropy={stats['entropy']:.3f} | "
                f"clip_frac={stats['clip_frac']:.2f}"
            )

    env.close()
    print("Training finished.")
    if len(ep_returns):
        print(f"Final 10-episode mean return: {np.mean(ep_returns[-10:]):.2f}")

# ----------------------------- CLI ------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="PPO (discrete) with Gym/Gymnasium")
    p.add_argument("--env", type=str, default="LunarLander-v2")
    p.add_argument("--seed", type=int, default=1)
    # p.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA is available")
    p.add_argument("--total-steps", type=int, default=200_000)
    p.add_argument("--rollout-steps", type=int, default=2048, help="Steps per PPO rollout (T)")
    p.add_argument("--update-epochs", type=int, default=10, help="Gradient epochs per update")
    p.add_argument("--minibatch", type=int, default=64, help="Mini-batch size")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=0.5)
    p.add_argument("--log-every", type=int, default=1, help="Log every N PPO updates")
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    train(args)
