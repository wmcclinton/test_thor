#!/usr/bin/env python3
"""
Optimized PPO for HumanoidStandup with:
- SubprocVecEnv for TRUE multiprocessing (uses all CPU cores)
- Pinned memory for fast CPU→GPU transfers
- Async CUDA streams for overlapped data transfer
- Large batches for GPU efficiency
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Normal
import numpy as np
import gymnasium as gym
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
import time
import os
from collections import deque
from dataclasses import dataclass
import multiprocessing as mp

# Use all available CPU cores
mp.set_start_method('forkserver', force=True)


@dataclass
class Config:
    num_envs: int = 128
    hidden_dim: int = 1024  # Reduced from 2048 to prevent overfitting
    num_layers: int = 3  # Reduced from 4
    n_steps: int = 512
    batch_size: int = 32768  # Reduced for more gradient updates
    n_epochs: int = 10
    lr: float = 3e-4
    lr_decay: bool = True  # Enable learning rate annealing
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_epsilon: float = 0.2
    vf_clip_epsilon: float = 0.2  # Value function clipping
    entropy_coef: float = 0.005  # Fixed: was 0.0, need exploration!
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.03  # Early stopping on KL divergence
    total_timesteps: int = 50_000_000
    normalize_obs: bool = True
    normalize_rewards: bool = True
    save_freq: int = 100_000  # Save checkpoint every N steps
    save_dir: str = "checkpoints"


class RunningMeanStd:
    """Running mean and std for normalization."""
    
    def __init__(self, shape=(), epsilon=1e-8):
        self.mean = np.zeros(shape, dtype=np.float64)
        self.var = np.ones(shape, dtype=np.float64)
        self.count = epsilon
    
    def update(self, x):
        batch_mean = np.mean(x, axis=0)
        batch_var = np.var(x, axis=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)
    
    def _update_from_moments(self, batch_mean, batch_var, batch_count):
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + np.square(delta) * self.count * batch_count / tot_count
        new_var = m2 / tot_count
        
        self.mean = new_mean
        self.var = new_var
        self.count = tot_count
    
    def normalize(self, x):
        return (x - self.mean) / np.sqrt(self.var + 1e-8)


class ActorCritic(nn.Module):
    """Large Actor-Critic network."""
    
    def __init__(self, obs_dim, action_dim, hidden_dim=2048, num_layers=4):
        super().__init__()
        
        # Separate actor and critic networks (more GPU compute)
        actor_layers = []
        in_dim = obs_dim
        for _ in range(num_layers):
            actor_layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ELU(),
            ])
            in_dim = hidden_dim
        actor_layers.append(nn.Linear(hidden_dim, action_dim))
        self.actor_mean = nn.Sequential(*actor_layers)
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))
        
        critic_layers = []
        in_dim = obs_dim
        for _ in range(num_layers):
            critic_layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ELU(),
            ])
            in_dim = hidden_dim
        critic_layers.append(nn.Linear(hidden_dim, 1))
        self.critic = nn.Sequential(*critic_layers)
        
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.orthogonal_(module.weight, gain=np.sqrt(2))
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    
    def get_action_and_value(self, obs, action=None, deterministic=False):
        action_mean = self.actor_mean(obs)
        value = self.critic(obs).squeeze(-1)
        
        if deterministic:
            return action_mean, None, None, value
        
        action_std = torch.exp(self.actor_log_std.clamp(-5, 2))
        dist = Normal(action_mean, action_std)
        
        if action is None:
            action = dist.sample()
        
        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        
        return action, log_prob, entropy, value
    
    def get_value(self, obs):
        return self.critic(obs).squeeze(-1)


class PinnedBuffer:
    """
    Rollout buffer using pinned memory for fast async GPU transfers.
    """
    
    def __init__(self, n_steps, n_envs, obs_dim, action_dim, device):
        self.n_steps = n_steps
        self.n_envs = n_envs
        self.device = device
        self.ptr = 0
        
        # Allocate pinned memory (page-locked) for fast transfers
        self.obs_np = np.zeros((n_steps, n_envs, obs_dim), dtype=np.float32)
        self.actions_np = np.zeros((n_steps, n_envs, action_dim), dtype=np.float32)
        self.rewards_np = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.dones_np = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.log_probs_np = np.zeros((n_steps, n_envs), dtype=np.float32)
        self.values_np = np.zeros((n_steps, n_envs), dtype=np.float32)
        
        # Pre-allocate GPU tensors
        self.obs = torch.zeros((n_steps, n_envs, obs_dim), device=device, pin_memory=False)
        self.actions = torch.zeros((n_steps, n_envs, action_dim), device=device)
        self.rewards = torch.zeros((n_steps, n_envs), device=device)
        self.dones = torch.zeros((n_steps, n_envs), device=device)
        self.log_probs = torch.zeros((n_steps, n_envs), device=device)
        self.values = torch.zeros((n_steps, n_envs), device=device)
        self.advantages = torch.zeros((n_steps, n_envs), device=device)
        self.returns = torch.zeros((n_steps, n_envs), device=device)
        
        # Pinned tensors for async transfer
        self.obs_pinned = torch.zeros((n_steps, n_envs, obs_dim), pin_memory=True)
        self.actions_pinned = torch.zeros((n_steps, n_envs, action_dim), pin_memory=True)
        self.rewards_pinned = torch.zeros((n_steps, n_envs), pin_memory=True)
        self.dones_pinned = torch.zeros((n_steps, n_envs), pin_memory=True)
        self.log_probs_pinned = torch.zeros((n_steps, n_envs), pin_memory=True)
        self.values_pinned = torch.zeros((n_steps, n_envs), pin_memory=True)
        
        # CUDA stream for async transfers
        self.transfer_stream = torch.cuda.Stream()
    
    def add(self, obs, actions, rewards, dones, log_probs, values):
        """Add a step to the buffer (CPU side)."""
        self.obs_np[self.ptr] = obs
        self.actions_np[self.ptr] = actions
        self.rewards_np[self.ptr] = rewards
        self.dones_np[self.ptr] = dones
        self.log_probs_np[self.ptr] = log_probs
        self.values_np[self.ptr] = values
        self.ptr += 1
    
    def transfer_to_gpu(self):
        """Async transfer entire buffer to GPU."""
        # Copy to pinned memory
        np.copyto(self.obs_pinned.numpy(), self.obs_np)
        np.copyto(self.actions_pinned.numpy(), self.actions_np)
        np.copyto(self.rewards_pinned.numpy(), self.rewards_np)
        np.copyto(self.dones_pinned.numpy(), self.dones_np)
        np.copyto(self.log_probs_pinned.numpy(), self.log_probs_np)
        np.copyto(self.values_pinned.numpy(), self.values_np)
        
        # Async transfer to GPU
        with torch.cuda.stream(self.transfer_stream):
            self.obs.copy_(self.obs_pinned, non_blocking=True)
            self.actions.copy_(self.actions_pinned, non_blocking=True)
            self.rewards.copy_(self.rewards_pinned, non_blocking=True)
            self.dones.copy_(self.dones_pinned, non_blocking=True)
            self.log_probs.copy_(self.log_probs_pinned, non_blocking=True)
            self.values.copy_(self.values_pinned, non_blocking=True)
        
        # Sync before using
        self.transfer_stream.synchronize()
    
    def compute_gae(self, last_values, gamma=0.99, gae_lambda=0.95):
        """Compute GAE on GPU."""
        last_gae = torch.zeros(self.n_envs, device=self.device)
        
        for t in reversed(range(self.n_steps)):
            if t == self.n_steps - 1:
                next_values = last_values
            else:
                next_values = self.values[t + 1]
            
            next_non_terminal = 1.0 - self.dones[t]
            delta = self.rewards[t] + gamma * next_values * next_non_terminal - self.values[t]
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            self.advantages[t] = last_gae
        
        self.returns = self.advantages + self.values
    
    def get_batches(self, batch_size):
        """Yield minibatches for training."""
        buffer_size = self.n_steps * self.n_envs
        indices = torch.randperm(buffer_size, device=self.device)
        
        obs_flat = self.obs.reshape(-1, self.obs.shape[-1])
        actions_flat = self.actions.reshape(-1, self.actions.shape[-1])
        log_probs_flat = self.log_probs.reshape(-1)
        advantages_flat = self.advantages.reshape(-1)
        returns_flat = self.returns.reshape(-1)
        values_flat = self.values.reshape(-1)  # Old values for clipping
        
        # Normalize advantages
        advantages_flat = (advantages_flat - advantages_flat.mean()) / (advantages_flat.std() + 1e-8)
        
        for start in range(0, buffer_size, batch_size):
            end = min(start + batch_size, buffer_size)
            mb_idx = indices[start:end]
            
            yield (
                obs_flat[mb_idx],
                actions_flat[mb_idx],
                log_probs_flat[mb_idx],
                advantages_flat[mb_idx],
                returns_flat[mb_idx],
                values_flat[mb_idx],  # Include old values
            )
    
    def reset(self):
        self.ptr = 0


def make_env(rank):
    """Create environment function."""
    def _init():
        env = gym.make("HumanoidStandup-v5")
        env.reset(seed=rank)
        return env
    return _init


def train(config: Config = None):
    """Main training loop with async transfers."""
    
    if config is None:
        config = Config()
    
    print("=" * 70)
    print("Optimized PPO with Pinned Memory + Async Transfers")
    print("=" * 70)
    
    # Create save directory
    os.makedirs(config.save_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision('high')
    
    print(f"Environments: {config.num_envs}")
    print(f"Steps per update: {config.n_steps * config.num_envs:,}")
    print(f"Batch size: {config.batch_size:,}")
    print(f"Network: {config.num_layers} layers x {config.hidden_dim} hidden")
    print(f"CPU cores available: {mp.cpu_count()}")
    print("=" * 70)
    
    # Create SubprocVecEnv for TRUE multiprocessing (separate processes, no GIL)
    print(f"Creating {config.num_envs} environments across {config.num_envs} processes...")
    env = SubprocVecEnv([make_env(i) for i in range(config.num_envs)], start_method='forkserver')
    
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    action_low = env.action_space.low
    action_high = env.action_space.high
    
    print(f"Obs dim: {obs_dim}, Action dim: {action_dim}")
    
    # Normalizers
    obs_rms = RunningMeanStd(shape=(obs_dim,)) if config.normalize_obs else None
    ret_rms = RunningMeanStd(shape=()) if config.normalize_rewards else None
    returns = np.zeros(config.num_envs)
    
    # Create policy
    policy = ActorCritic(obs_dim, action_dim, config.hidden_dim, config.num_layers).to(device)
    
    # Compile for speed
    policy = torch.compile(policy, mode="reduce-overhead")
    
    num_params = sum(p.numel() for p in policy.parameters())
    print(f"Network parameters: {num_params:,}")
    print(f"Estimated model size: {num_params * 4 / 1e9:.2f} GB")
    
    optimizer = optim.AdamW(policy.parameters(), lr=config.lr, eps=1e-5, fused=True)
    
    # Learning rate scheduler for annealing
    if config.lr_decay:
        num_updates = config.total_timesteps // (config.n_steps * config.num_envs)
        lr_scheduler = optim.lr_scheduler.LinearLR(
            optimizer, 
            start_factor=1.0, 
            end_factor=0.1, 
            total_iters=num_updates
        )
    else:
        lr_scheduler = None
    
    # Use AMP for mixed precision
    scaler = torch.amp.GradScaler('cuda')
    
    # Create pinned buffer
    buffer = PinnedBuffer(config.n_steps, config.num_envs, obs_dim, action_dim, device)
    
    # Pre-allocate tensors for inference
    obs_tensor = torch.zeros((config.num_envs, obs_dim), device=device)
    obs_pinned = torch.zeros((config.num_envs, obs_dim), pin_memory=True)
    
    print("=" * 70)
    print("Starting training...")
    print("=" * 70)
    
    # Training loop
    obs = env.reset()  # SB3 SubprocVecEnv returns only obs
    total_steps = 0
    best_reward = float("-inf")
    start_time = time.time()
    episode_rewards = deque(maxlen=100)
    episode_lengths = deque(maxlen=100)
    current_ep_rewards = np.zeros(config.num_envs)
    current_ep_lengths = np.zeros(config.num_envs)
    last_save_step = 0  # Track last checkpoint
    
    while total_steps < config.total_timesteps:
        buffer.reset()
        iter_start = time.time()
        
        # Collect rollouts
        for step in range(config.n_steps):
            # Normalize observations
            if obs_rms is not None:
                obs_rms.update(obs)
                obs_normalized = obs_rms.normalize(obs).astype(np.float32)
            else:
                obs_normalized = obs.astype(np.float32)
            
            # Async transfer obs to GPU
            np.copyto(obs_pinned.numpy(), obs_normalized)
            obs_tensor.copy_(obs_pinned, non_blocking=True)
            torch.cuda.current_stream().synchronize()
            
            # Get actions
            with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
                actions, log_probs, _, values = policy.get_action_and_value(obs_tensor)
            
            actions_np = actions.float().cpu().numpy()
            log_probs_np = log_probs.float().cpu().numpy()
            values_np = values.float().cpu().numpy()
            
            # Clip actions
            actions_clipped = np.clip(actions_np, action_low, action_high)
            
            # Step environments (SB3 returns obs, rewards, dones, infos)
            next_obs, rewards, dones, infos = env.step(actions_clipped)
            dones = dones.astype(np.float32)
            
            # Track episode stats
            current_ep_rewards += rewards
            current_ep_lengths += 1
            
            for i, done in enumerate(dones):
                if done:
                    episode_rewards.append(current_ep_rewards[i])
                    episode_lengths.append(current_ep_lengths[i])
                    current_ep_rewards[i] = 0
                    current_ep_lengths[i] = 0
            
            # Normalize rewards
            if ret_rms is not None:
                returns = returns * config.gamma * (1 - dones) + rewards
                ret_rms.update(returns)
                rewards_normalized = rewards / np.sqrt(ret_rms.var + 1e-8)
                rewards_normalized = np.clip(rewards_normalized, -10, 10)
            else:
                rewards_normalized = rewards
            
            # Store in buffer
            buffer.add(obs_normalized, actions_np, rewards_normalized, dones, log_probs_np, values_np)
            obs = next_obs
        
        # Transfer buffer to GPU (async)
        buffer.transfer_to_gpu()
        
        # Compute last values for GAE
        if obs_rms is not None:
            obs_normalized = obs_rms.normalize(obs).astype(np.float32)
        else:
            obs_normalized = obs.astype(np.float32)
        
        np.copyto(obs_pinned.numpy(), obs_normalized)
        obs_tensor.copy_(obs_pinned, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        
        with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
            last_values = policy.get_value(obs_tensor).float()
        
        buffer.compute_gae(last_values, config.gamma, config.gae_lambda)
        
        # PPO update
        total_policy_loss = 0
        total_value_loss = 0
        total_entropy = 0
        total_kl = 0
        total_clip_frac = 0
        num_updates = 0
        early_stop = False
        epochs_completed = 0
        
        for epoch in range(config.n_epochs):
            if early_stop:
                break
            epochs_completed = epoch + 1
            for batch_data in buffer.get_batches(config.batch_size):
                obs_b, actions_b, old_log_probs_b, advantages_b, returns_b, old_values_b = batch_data
                
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    _, new_log_probs, entropy, new_values = policy.get_action_and_value(
                        obs_b, action=actions_b
                    )
                    
                    # Policy loss with clipping
                    log_ratio = new_log_probs - old_log_probs_b
                    ratio = torch.exp(log_ratio)
                    
                    # Approximate KL divergence for early stopping
                    with torch.no_grad():
                        approx_kl = ((ratio - 1) - log_ratio).mean().item()
                        # Clip fraction: how often the ratio is clipped
                        clip_frac = ((ratio - 1.0).abs() > config.clip_epsilon).float().mean().item()
                    
                    surr1 = ratio * advantages_b
                    surr2 = torch.clamp(ratio, 1 - config.clip_epsilon, 1 + config.clip_epsilon) * advantages_b
                    policy_loss = -torch.min(surr1, surr2).mean()
                    
                    # Value loss with clipping (prevents large value updates)
                    values_clipped = old_values_b + torch.clamp(
                        new_values - old_values_b,
                        -config.vf_clip_epsilon,
                        config.vf_clip_epsilon
                    )
                    value_loss_unclipped = (new_values - returns_b) ** 2
                    value_loss_clipped = (values_clipped - returns_b) ** 2
                    value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped).mean()
                    
                    # Entropy bonus (encourages exploration)
                    entropy_loss = -entropy.mean()
                    
                    # Total loss
                    loss = policy_loss + config.value_coef * value_loss + config.entropy_coef * entropy_loss
                
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(policy.parameters(), config.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                
                total_policy_loss += policy_loss.item()
                total_value_loss += value_loss.item()
                total_entropy += entropy.mean().item()
                total_kl += approx_kl
                total_clip_frac += clip_frac
                num_updates += 1
                
                # Early stopping based on KL divergence
                if config.target_kl is not None and approx_kl > 1.5 * config.target_kl:
                    early_stop = True
                    break
        
        # Step learning rate scheduler
        if lr_scheduler is not None:
            lr_scheduler.step()
        
        total_steps += config.n_steps * config.num_envs
        iter_time = time.time() - iter_start
        sps = config.n_steps * config.num_envs / iter_time
        
        # Logging
        if len(episode_rewards) > 0:
            mean_reward = np.mean(episode_rewards)
            mean_length = np.mean(episode_lengths)
            
            if mean_reward > best_reward:
                best_reward = mean_reward
                torch.save({
                    'policy': policy.state_dict(),
                    'obs_rms': obs_rms.__dict__ if obs_rms else None,
                    'ret_rms': ret_rms.__dict__ if ret_rms else None,
                    'config': config.__dict__,
                }, os.path.join(config.save_dir, "humanoid_best.pt"))
            
            # Periodic checkpoint saving
            if total_steps - last_save_step >= config.save_freq:
                checkpoint_path = os.path.join(config.save_dir, f"humanoid_{total_steps}_steps.pt")
                torch.save({
                    'policy': policy.state_dict(),
                    'obs_rms': obs_rms.__dict__ if obs_rms else None,
                    'ret_rms': ret_rms.__dict__ if ret_rms else None,
                    'config': config.__dict__,
                    'total_steps': total_steps,
                    'best_reward': best_reward,
                }, checkpoint_path)
                last_save_step = total_steps
                print(f"  -> Saved checkpoint: {checkpoint_path}")
            
            progress = total_steps / config.total_timesteps * 100
            elapsed = time.time() - start_time
            
            # GPU memory
            if torch.cuda.is_available():
                gpu_mem = torch.cuda.memory_allocated() / 1e9
                gpu_mem_total = torch.cuda.get_device_properties(0).total_memory / 1e9
            else:
                gpu_mem = 0
                gpu_mem_total = 0
            
            # Compute averages
            avg_kl = total_kl / max(num_updates, 1)
            avg_entropy = total_entropy / max(num_updates, 1)
            avg_policy_loss = total_policy_loss / max(num_updates, 1)
            avg_value_loss = total_value_loss / max(num_updates, 1)
            avg_clip_frac = total_clip_frac / max(num_updates, 1)
            current_lr = optimizer.param_groups[0]['lr']
            
            # Explained variance: how well value function predicts returns
            # 1.0 = perfect, 0.0 = no better than mean, <0 = worse than mean
            returns_flat = buffer.returns.reshape(-1).cpu().numpy()
            values_flat = buffer.values.reshape(-1).cpu().numpy()
            var_returns = np.var(returns_flat)
            explained_var = 1 - np.var(returns_flat - values_flat) / (var_returns + 1e-8) if var_returns > 0 else 0
            
            # Get current action std
            with torch.no_grad():
                action_std = torch.exp(policy._orig_mod.actor_log_std if hasattr(policy, '_orig_mod') else policy.actor_log_std).mean().item()
            
            # Two-line logging for readability
            print(
                f"[{progress:5.1f}%] Steps: {total_steps:10,} | "
                f"SPS: {sps:6,.0f} | "
                f"Reward: {mean_reward:8.0f} (Best: {best_reward:8.0f}) | "
                f"EpLen: {mean_length:5.0f}"
            )
            print(
                f"         π_loss: {avg_policy_loss:7.4f} | "
                f"v_loss: {avg_value_loss:7.4f} | "
                f"KL: {avg_kl:.4f} | "
                f"Clip: {avg_clip_frac:.2%} | "
                f"Ent: {avg_entropy:5.2f} | "
                f"Std: {action_std:.3f} | "
                f"ExpVar: {explained_var:.2f} | "
                f"Epochs: {epochs_completed}/{config.n_epochs} | "
                f"LR: {current_lr:.1e}"
            )
    
    # Save final model
    torch.save({
        'policy': policy.state_dict(),
        'obs_rms': obs_rms.__dict__ if obs_rms else None,
        'ret_rms': ret_rms.__dict__ if ret_rms else None,
        'config': config.__dict__,
        'total_steps': total_steps,
        'best_reward': best_reward,
    }, os.path.join(config.save_dir, "humanoid_final.pt"))
    
    env.close()
    
    total_time = time.time() - start_time
    print("=" * 70)
    print(f"Training completed in {total_time / 60:.1f} minutes")
    print(f"Average SPS: {total_steps / total_time:,.0f}")
    print(f"Best reward: {best_reward:.0f}")
    print("=" * 70)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--envs", type=int, default=128, help="Number of environments")
    parser.add_argument("--hidden", type=int, default=1024, help="Hidden dimension")
    parser.add_argument("--layers", type=int, default=3, help="Number of layers")
    parser.add_argument("--steps", type=int, default=512, help="Steps per update")
    parser.add_argument("--batch", type=int, default=32768, help="Batch size")
    parser.add_argument("--timesteps", type=int, default=50_000_000, help="Total timesteps")
    parser.add_argument("--save-freq", type=int, default=100_000, help="Save checkpoint every N steps")
    parser.add_argument("--save-dir", type=str, default="checkpoints", help="Directory for checkpoints")
    
    args = parser.parse_args()
    
    config = Config(
        num_envs=args.envs,
        hidden_dim=args.hidden,
        num_layers=args.layers,
        n_steps=args.steps,
        batch_size=args.batch,
        total_timesteps=args.timesteps,
        save_freq=args.save_freq,
        save_dir=args.save_dir,
    )
    
    train(config)
