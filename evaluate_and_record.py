#!/usr/bin/env python3
"""
Evaluate trained models and save videos.
Auto-detects model architecture from checkpoint.
"""

import os
# Use EGL for headless rendering (must be set before importing mujoco)
os.environ["MUJOCO_GL"] = "egl"

import torch
import torch.nn as nn
from torch.distributions import Normal
import numpy as np
import gymnasium as gym
from gymnasium.wrappers import RecordVideo
from pathlib import Path
import argparse


class ActorCriticOriginal(nn.Module):
    """Original architecture (ReLU, no LayerNorm)."""
    
    def __init__(self, obs_dim, action_dim, hidden_dim=256):
        super().__init__()
        
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        
        self.actor_mean = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))
        
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
    
    def get_action(self, obs, deterministic=False):
        features = self.shared(obs)
        action_mean = self.actor_mean(features)
        if deterministic:
            return action_mean
        action_std = torch.exp(self.actor_log_std)
        return Normal(action_mean, action_std).sample()


class ActorCriticFast(nn.Module):
    """Fast architecture (SiLU, LayerNorm) - dynamic number of layers."""
    
    def __init__(self, obs_dim, action_dim, hidden_dim=512, num_layers=3):
        super().__init__()
        
        # Build dynamic shared backbone
        layers = []
        in_dim = obs_dim
        for _ in range(num_layers):
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            ])
            in_dim = hidden_dim
        self.shared = nn.Sequential(*layers)
        
        self.actor_mean = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, action_dim),
        )
        self.actor_log_std = nn.Parameter(torch.zeros(action_dim))
        
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
    
    def get_action(self, obs, deterministic=False):
        features = self.shared(obs)
        action_mean = self.actor_mean(features)
        if deterministic:
            return action_mean
        action_std = torch.exp(self.actor_log_std.clamp(-5, 2))
        return Normal(action_mean, action_std).sample()


def detect_architecture(state_dict):
    """Auto-detect model architecture from checkpoint keys."""
    # Check for LayerNorm (indicates Fast architecture)
    has_layernorm = any("shared.1.weight" in k for k in state_dict.keys())
    
    # Get hidden dim from first layer
    first_layer_key = "shared.0.weight"
    if first_layer_key in state_dict:
        hidden_dim = state_dict[first_layer_key].shape[0]
    else:
        hidden_dim = 256
    
    # Count number of layers by looking at shared.X.weight keys
    # Fast arch: each layer has 3 components (Linear, LayerNorm, SiLU)
    # Look for shared.N.weight where N % 3 == 0
    num_layers = 0
    if has_layernorm:
        for key in state_dict.keys():
            if key.startswith("shared.") and key.endswith(".weight"):
                try:
                    idx = int(key.split(".")[1])
                    if idx % 3 == 0:  # Linear layers at 0, 3, 6, 9, ...
                        num_layers += 1
                except ValueError:
                    pass
    else:
        # Original arch: Linear, ReLU, Linear, ReLU (2 linears)
        num_layers = 2
    
    if has_layernorm:
        return "fast", hidden_dim, num_layers
    else:
        return "original", hidden_dim, num_layers


def evaluate_and_record(model_path: str, n_episodes: int = 3):
    """Evaluate model and save video."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Loading model: {model_path}")
    
    # Load state dict and detect architecture
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    state_dict = {k.replace("_orig_mod.", ""): v for k, v in state_dict.items()}
    
    arch_type, hidden_dim, num_layers = detect_architecture(state_dict)
    print(f"Detected architecture: {arch_type}, hidden_dim={hidden_dim}, num_layers={num_layers}")
    
    # Create video directory
    video_dir = Path("videos")
    video_dir.mkdir(exist_ok=True)
    
    # Create env with video recording
    env = gym.make("HumanoidStandup-v5", render_mode="rgb_array")
    
    model_name = Path(model_path).stem
    env = RecordVideo(
        env,
        video_folder=str(video_dir),
        name_prefix=model_name,
        episode_trigger=lambda ep: True
    )
    
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    
    # Create correct policy architecture
    if arch_type == "fast":
        policy = ActorCriticFast(obs_dim, action_dim, hidden_dim, num_layers).to(device)
    else:
        policy = ActorCriticOriginal(obs_dim, action_dim, hidden_dim).to(device)
    
    policy.load_state_dict(state_dict)
    policy.eval()
    
    print(f"\nRunning {n_episodes} episodes...")
    print("-" * 50)
    
    episode_rewards = []
    
    for ep in range(n_episodes):
        obs, _ = env.reset()
        total_reward = 0
        steps = 0
        done = False
        
        while not done:
            obs_tensor = torch.tensor(obs, dtype=torch.float32, device=device)
            with torch.no_grad():
                action = policy.get_action(obs_tensor, deterministic=True)
            
            action_np = action.cpu().numpy()
            action_np = np.clip(action_np, env.action_space.low, env.action_space.high)
            
            obs, reward, terminated, truncated, _ = env.step(action_np)
            total_reward += reward
            steps += 1
            done = terminated or truncated
        
        episode_rewards.append(total_reward)
        print(f"Episode {ep + 1}: Reward = {total_reward:,.0f}, Steps = {steps}")
    
    env.close()
    
    print("-" * 50)
    print(f"Mean reward: {np.mean(episode_rewards):,.0f} +/- {np.std(episode_rewards):,.0f}")
    
    # List saved videos
    print(f"\nVideos saved to: {video_dir}/")
    for vf in sorted(video_dir.glob(f"{model_name}*.mp4")):
        print(f"  - {vf.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate HumanoidStandup models and record videos")
    parser.add_argument("--model", type=str, default="humanoid_standup_best.pt",
                        help="Path to model checkpoint")
    parser.add_argument("--episodes", type=int, default=3,
                        help="Number of episodes to record")
    
    args = parser.parse_args()
    evaluate_and_record(args.model, args.episodes)
