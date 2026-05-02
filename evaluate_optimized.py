#!/usr/bin/env python3
"""
Evaluate optimized PPO models and save videos.
Loads checkpoints from train_optimized.py
"""

import os
# Use EGL for headless rendering
os.environ["MUJOCO_GL"] = "egl"

import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from pathlib import Path
import argparse
import glob


class ActorCritic(nn.Module):
    """Actor-Critic network matching train_optimized.py architecture."""
    
    def __init__(self, obs_dim, action_dim, hidden_dim=2048, num_layers=4):
        super().__init__()
        
        # Separate actor and critic networks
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
    
    def get_action(self, obs, deterministic=False):
        action_mean = self.actor_mean(obs)
        if deterministic:
            return action_mean
        action_std = torch.exp(self.actor_log_std.clamp(-5, 2))
        return Normal(action_mean, action_std).sample()


class RunningMeanStd:
    """Running mean and std for normalization."""
    
    def __init__(self, mean=None, var=None, count=1e-8):
        self.mean = mean if mean is not None else np.zeros(())
        self.var = var if var is not None else np.ones(())
        self.count = count
    
    def normalize(self, x):
        return (x - self.mean) / np.sqrt(self.var + 1e-8)


def find_latest_checkpoint(checkpoint_dir="checkpoints"):
    """Find the latest checkpoint."""
    checkpoints = glob.glob(os.path.join(checkpoint_dir, "humanoid_*_steps.pt"))
    
    if not checkpoints:
        # Check for best or final
        for name in ["humanoid_best.pt", "humanoid_final.pt"]:
            path = os.path.join(checkpoint_dir, name)
            if os.path.exists(path):
                return path
        return None
    
    # Sort by step number
    def get_steps(path):
        try:
            return int(Path(path).stem.split("_")[1])
        except:
            return 0
    
    checkpoints.sort(key=get_steps, reverse=True)
    return checkpoints[0]


def detect_architecture(checkpoint):
    """Detect model architecture from checkpoint."""
    config = checkpoint.get('config', {})
    hidden_dim = config.get('hidden_dim', 2048)
    num_layers = config.get('num_layers', 4)
    return hidden_dim, num_layers


def evaluate(model_path: str, n_episodes: int = 5, render: bool = False, record: bool = True):
    """Evaluate model with optional rendering and video recording."""
    
    print("=" * 70)
    print("Optimized PPO - Model Evaluation")
    print("=" * 70)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Model: {model_path}")
    
    # Load checkpoint
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    
    # Detect architecture
    hidden_dim, num_layers = detect_architecture(checkpoint)
    print(f"Architecture: {num_layers} layers x {hidden_dim} hidden")
    
    # Load normalization stats
    obs_rms_dict = checkpoint.get('obs_rms')
    if obs_rms_dict:
        obs_rms = RunningMeanStd(
            mean=obs_rms_dict.get('mean'),
            var=obs_rms_dict.get('var'),
            count=obs_rms_dict.get('count', 1e-8)
        )
        print("Loaded observation normalization stats")
    else:
        obs_rms = None
        print("Warning: No observation normalization stats found!")
    
    # Get checkpoint info
    total_steps = checkpoint.get('total_steps', 'unknown')
    best_reward = checkpoint.get('best_reward', 'unknown')
    print(f"Checkpoint steps: {total_steps}")
    print(f"Best training reward: {best_reward}")
    
    # Create environment
    render_mode = "human" if render else "rgb_array"
    env = gym.make("HumanoidStandup-v5", render_mode=render_mode)
    
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    # Wrap for video recording
    if record and not render:
        video_dir = Path("videos")
        video_dir.mkdir(exist_ok=True)
        model_name = Path(model_path).stem
        
        env = RecordVideo(
            env,
            video_folder=str(video_dir),
            name_prefix=f"optimized_{model_name}",
            episode_trigger=lambda ep: True
        )
    
    # Create policy
    policy = ActorCritic(obs_dim, action_dim, hidden_dim, num_layers).to(device)
    
    # Load weights (handle torch.compile prefix)
    state_dict = checkpoint['policy']
    state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    policy.load_state_dict(state_dict)
    policy.eval()
    
    print(f"Network parameters: {sum(p.numel() for p in policy.parameters()):,}")
    print("=" * 70)
    print(f"Running {n_episodes} episodes...")
    print("-" * 70)
    
    episode_rewards = []
    episode_lengths = []
    
    for ep in range(n_episodes):
        obs, _ = env.reset()
        done = False
        total_reward = 0
        steps = 0
        
        while not done:
            # Normalize observation
            if obs_rms:
                obs_normalized = obs_rms.normalize(obs).astype(np.float32)
            else:
                obs_normalized = obs.astype(np.float32)
            
            obs_tensor = torch.tensor(obs_normalized, dtype=torch.float32, device=device)
            
            with torch.no_grad():
                action = policy.get_action(obs_tensor, deterministic=True)
            
            action_np = action.cpu().numpy()
            action_np = np.clip(action_np, env.action_space.low, env.action_space.high)
            
            obs, reward, terminated, truncated, _ = env.step(action_np)
            total_reward += reward
            steps += 1
            done = terminated or truncated
        
        episode_rewards.append(total_reward)
        episode_lengths.append(steps)
        print(f"Episode {ep + 1}: Reward = {total_reward:,.0f}, Steps = {steps}")
    
    env.close()
    
    print("-" * 70)
    print(f"Mean reward: {np.mean(episode_rewards):,.0f} +/- {np.std(episode_rewards):,.0f}")
    print(f"Mean length: {np.mean(episode_lengths):.0f} steps")
    
    if record and not render:
        print(f"\nVideos saved to: videos/")
        for vf in sorted(Path("videos").glob(f"optimized_{Path(model_path).stem}*.mp4")):
            print(f"  - {vf.name}")
    
    print("=" * 70)
    
    return episode_rewards


def list_checkpoints(checkpoint_dir="checkpoints"):
    """List all available checkpoints."""
    print("=" * 70)
    print("Available Checkpoints")
    print("=" * 70)
    
    checkpoints = glob.glob(os.path.join(checkpoint_dir, "*.pt"))
    if not checkpoints:
        print(f"No checkpoints found in {checkpoint_dir}/")
        return
    
    checkpoints.sort()
    for cp in checkpoints:
        size_mb = os.path.getsize(cp) / 1e6
        
        # Try to get step info
        try:
            ckpt = torch.load(cp, map_location='cpu', weights_only=False)
            steps = ckpt.get('total_steps', 'N/A')
            reward = ckpt.get('best_reward', 'N/A')
            if isinstance(reward, float):
                reward = f"{reward:.0f}"
            print(f"  {Path(cp).name} ({size_mb:.1f} MB) - Steps: {steps}, Best: {reward}")
        except:
            print(f"  {Path(cp).name} ({size_mb:.1f} MB)")
    
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate optimized HumanoidStandup models")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to model checkpoint (default: latest)")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                        help="Directory containing checkpoints")
    parser.add_argument("--episodes", type=int, default=5,
                        help="Number of episodes to run")
    parser.add_argument("--render", action="store_true",
                        help="Render to screen (no video recording)")
    parser.add_argument("--no-record", action="store_true",
                        help="Disable video recording")
    parser.add_argument("--list", action="store_true",
                        help="List available checkpoints")
    
    args = parser.parse_args()
    
    if args.list:
        list_checkpoints(args.checkpoint_dir)
    else:
        # Find model
        if args.model is None:
            model_path = find_latest_checkpoint(args.checkpoint_dir)
            if model_path is None:
                print(f"No checkpoints found in {args.checkpoint_dir}/")
                print("Train a model first with train_optimized.py")
                exit(1)
        else:
            model_path = args.model
        
        evaluate(
            model_path,
            n_episodes=args.episodes,
            render=args.render,
            record=not args.no_record and not args.render,
        )
