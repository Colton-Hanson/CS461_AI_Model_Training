"""
Modified DQN Training for Lunar Lander
CS461 Final Project - Part 2

Implements sensor and reward modifications as required experiments:
1. Sensor Modification: Add noise to observations
2. Reward Shaping: Add penalties/bonuses for specific behaviors
"""

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import json
import os
from gymnasium import Wrapper

from dqn_agent import DQNAgent


class NoisySensorWrapper(Wrapper):
    """
    Wrapper that adds Gaussian noise to observations (sensor modification).

    This creates partial observability and tests agent robustness.
    """

    def __init__(self, env, noise_std=0.1):
        """
        Initialize noisy sensor wrapper.

        Args:
            env: Base environment
            noise_std: Standard deviation of Gaussian noise
        """
        super().__init__(env)
        self.noise_std = noise_std

    def reset(self, **kwargs):
        """Reset with noisy observation."""
        obs, info = self.env.reset(**kwargs)
        noisy_obs = self._add_noise(obs)
        return noisy_obs, info

    def step(self, action):
        """Step with noisy observation."""
        obs, reward, terminated, truncated, info = self.env.step(action)
        noisy_obs = self._add_noise(obs)
        return noisy_obs, reward, terminated, truncated, info

    def _add_noise(self, obs):
        """Add Gaussian noise to observation."""
        noise = np.random.normal(0, self.noise_std, size=obs.shape)
        noisy_obs = obs + noise
        return noisy_obs


class RewardShapingWrapper(Wrapper):
    """
    Wrapper that modifies reward function (reward shaping).

    Modifications:
    1. Extra penalty for horizontal drift (distance from center)
    2. Bonus for soft landings (low velocity + small angle)
    3. Fuel efficiency penalty (discourages excessive engine use)
    """

    def __init__(self, env, drift_penalty=0.1, soft_landing_bonus=50.0,
                 fuel_penalty=0.05):
        """
        Initialize reward shaping wrapper.

        Args:
            env: Base environment
            drift_penalty: Penalty coefficient for horizontal drift
            soft_landing_bonus: Bonus for very soft landings
            fuel_penalty: Penalty for engine usage
        """
        super().__init__(env)
        self.drift_penalty = drift_penalty
        self.soft_landing_bonus = soft_landing_bonus
        self.fuel_penalty = fuel_penalty
        self.prev_state = None

    def reset(self, **kwargs):
        """Reset environment."""
        obs, info = self.env.reset(**kwargs)
        self.prev_state = obs
        return obs, info

    def step(self, action):
        """Step with modified reward."""
        obs, reward, terminated, truncated, info = self.env.step(action)

        # Original reward
        shaped_reward = reward

        # State variables:
        # 0: horizontal position, 1: vertical position
        # 2: horizontal velocity, 3: vertical velocity
        # 4: angle, 5: angular velocity
        # 6: left leg contact, 7: right leg contact

        x_pos = obs[0]  # Horizontal position
        y_pos = obs[1]  # Vertical position
        x_vel = obs[2]  # Horizontal velocity
        y_vel = obs[3]  # Vertical velocity
        angle = obs[4]  # Angle
        left_leg = obs[6]  # Left leg contact
        right_leg = obs[7]  # Right leg contact

        # 1. Horizontal drift penalty (penalize being far from center)
        drift_distance = abs(x_pos)
        shaped_reward -= self.drift_penalty * drift_distance

        # 2. Soft landing bonus (if landed with low velocity and small angle)
        if terminated and left_leg and right_leg:
            # Check if landing was soft
            velocity_magnitude = np.sqrt(x_vel**2 + y_vel**2)
            if velocity_magnitude < 0.5 and abs(angle) < 0.1:
                shaped_reward += self.soft_landing_bonus

        # 3. Fuel efficiency penalty (penalize engine usage)
        # Actions: 0=do nothing, 1=left engine, 2=main engine, 3=right engine
        if action != 0:  # If using any engine
            shaped_reward -= self.fuel_penalty

        self.prev_state = obs

        return obs, shaped_reward, terminated, truncated, info


class ModifiedLunarLanderTrainer:
    """Trainer for modified Lunar Lander experiments."""

    def __init__(self, modification_type='sensor', num_episodes=2000,
                 max_steps_per_episode=1000, print_every=100, save_every=250,
                 device=None):
        """
        Initialize trainer with modification.

        Args:
            modification_type: 'sensor' or 'reward'
            num_episodes: Number of episodes to train
            max_steps_per_episode: Maximum steps per episode
            print_every: Print stats every N episodes
            save_every: Save model every N episodes
            device: Device to use
        """
        self.modification_type = modification_type
        self.num_episodes = num_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.print_every = print_every
        self.save_every = save_every
        self.device = device

        # Create base environment
        base_env = gym.make('LunarLander-v3')

        # Apply modification
        if modification_type == 'sensor':
            self.env = NoisySensorWrapper(base_env, noise_std=0.1)
            print(f"Environment: LunarLander-v3 with Sensor Noise (std=0.1)")
        elif modification_type == 'reward':
            self.env = RewardShapingWrapper(
                base_env,
                drift_penalty=0.1,
                soft_landing_bonus=50.0,
                fuel_penalty=0.05
            )
            print(f"Environment: LunarLander-v3 with Reward Shaping")
        else:
            raise ValueError(f"Unknown modification type: {modification_type}")

        # Get dimensions
        self.state_dim = self.env.observation_space.shape[0]
        self.action_dim = self.env.action_space.n

        print(f"State dimension: {self.state_dim}")
        print(f"Action dimension: {self.action_dim}")

        # Create agent
        self.agent = DQNAgent(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dims=[256, 256],
            lr=0.0005,
            gamma=0.99,
            epsilon_start=1.0,
            epsilon_end=0.01,
            epsilon_decay=0.995,
            buffer_capacity=100000,
            batch_size=64,
            use_target_network=True,
            target_update_freq=10,
            device=device
        )

        # Training history
        self.episode_rewards = []
        self.episode_lengths = []
        self.training_losses = []
        self.moving_avg_rewards = []

    def train(self):
        """Main training loop."""
        print("\n" + "="*60)
        print(f"Starting DQN Training - {self.modification_type.upper()} Modification")
        print("="*60)

        best_avg_reward = -float('inf')

        for episode in range(self.num_episodes):
            # Reset environment
            state, info = self.env.reset()
            episode_reward = 0
            episode_losses = []

            # Episode loop
            for step in range(self.max_steps_per_episode):
                # Select action
                action = self.agent.select_action(state, evaluation=False)

                # Take action
                next_state, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated

                # Store transition
                self.agent.store_transition(state, action, reward, next_state, done)

                # Train agent
                loss = self.agent.train_step()
                if loss is not None:
                    episode_losses.append(loss)

                episode_reward += reward
                state = next_state

                if done:
                    break

            # Update epsilon
            self.agent.update_epsilon()

            # Update target network
            if self.agent.should_update_target():
                self.agent.update_target_network()

            # Store episode stats
            self.episode_rewards.append(episode_reward)
            self.episode_lengths.append(step + 1)

            if episode_losses:
                avg_loss = np.mean(episode_losses)
                self.training_losses.append(avg_loss)
            else:
                self.training_losses.append(0)

            # Compute moving average
            if len(self.episode_rewards) >= 100:
                moving_avg = np.mean(self.episode_rewards[-100:])
            else:
                moving_avg = np.mean(self.episode_rewards)
            self.moving_avg_rewards.append(moving_avg)

            # Print progress
            if (episode + 1) % self.print_every == 0:
                print(f"\nEpisode {episode + 1}/{self.num_episodes}")
                print(f"  Reward: {episode_reward:.2f}")
                print(f"  Moving Avg (100): {moving_avg:.2f}")
                print(f"  Epsilon: {self.agent.epsilon:.4f}")
                print(f"  Steps: {step + 1}")
                if episode_losses:
                    print(f"  Avg Loss: {avg_loss:.4f}")

            # Save best model
            if moving_avg > best_avg_reward:
                best_avg_reward = moving_avg
                self.save_model('best')
                if (episode + 1) % self.print_every == 0:
                    print(f"  ✓ New best model! (Avg Reward: {moving_avg:.2f})")

            # Periodic save
            if (episode + 1) % self.save_every == 0:
                self.save_model(f'episode_{episode + 1}')

        print("\n" + "="*60)
        print("Training Complete!")
        print(f"Best Moving Average Reward: {best_avg_reward:.2f}")
        print("="*60)

        # Close environment
        self.env.close()

    def save_model(self, name):
        """Save model."""
        os.makedirs('../models/part2', exist_ok=True)
        self.agent.save(f'../models/part2/{self.modification_type}_{name}.pth')

    def save_results(self):
        """Save training results."""
        os.makedirs('../results/part2', exist_ok=True)

        # Convert NumPy types to Python native types for JSON serialization
        results = {
            'modification_type': self.modification_type,
            'episode_rewards': [float(x) for x in self.episode_rewards],
            'episode_lengths': [int(x) for x in self.episode_lengths],
            'training_losses': [float(x) for x in self.training_losses],
            'moving_avg_rewards': [float(x) for x in self.moving_avg_rewards],
            'config': {
                'num_episodes': self.num_episodes,
                'max_steps': self.max_steps_per_episode
            }
        }

        with open(f'../results/part2/{self.modification_type}_results.json', 'w') as f:
            json.dump(results, f, indent=4)

        print(f"\nResults saved to: ../results/part2/{self.modification_type}_results.json")

    def plot_results(self):
        """Plot training results."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Episode rewards
        axes[0, 0].plot(self.episode_rewards, alpha=0.3, label='Episode Reward')
        axes[0, 0].plot(self.moving_avg_rewards, linewidth=2, label='Moving Avg (100)')
        axes[0, 0].axhline(y=200, color='g', linestyle='--', label='Solved (200)')
        axes[0, 0].axhline(y=100, color='orange', linestyle='--', label='Target (100)')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].set_title(f'Episode Rewards - {self.modification_type.upper()} Modification')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Moving average
        axes[0, 1].plot(self.moving_avg_rewards, linewidth=2, color='blue')
        axes[0, 1].axhline(y=200, color='g', linestyle='--', label='Solved (200)')
        axes[0, 1].axhline(y=100, color='orange', linestyle='--', label='Target (100)')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Moving Average Reward')
        axes[0, 1].set_title('100-Episode Moving Average')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # Training loss
        axes[1, 0].plot(self.training_losses, alpha=0.6)
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Average Loss')
        axes[1, 0].set_title('Training Loss')
        axes[1, 0].grid(True, alpha=0.3)

        # Episode lengths
        axes[1, 1].plot(self.episode_lengths, alpha=0.6, color='green')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Steps')
        axes[1, 1].set_title('Episode Lengths')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'../results/part2/{self.modification_type}_training_curves.png',
                    dpi=300, bbox_inches='tight')
        print(f"Training curves saved to: ../results/part2/{self.modification_type}_training_curves.png")
        plt.close()


def main():
    """Main function."""
    import argparse

    parser = argparse.ArgumentParser(description='Train DQN with Modifications')
    parser.add_argument('--type', type=str, required=True, choices=['sensor', 'reward'],
                        help='Modification type: sensor or reward')
    parser.add_argument('--episodes', type=int, default=2000, help='Number of episodes')
    parser.add_argument('--max_steps', type=int, default=1000, help='Max steps per episode')
    parser.add_argument('--print_every', type=int, default=100, help='Print frequency')

    args = parser.parse_args()

    # Create trainer
    trainer = ModifiedLunarLanderTrainer(
        modification_type=args.type,
        num_episodes=args.episodes,
        max_steps_per_episode=args.max_steps,
        print_every=args.print_every
    )

    # Train
    trainer.train()

    # Save results
    trainer.save_results()

    # Plot results
    trainer.plot_results()


if __name__ == "__main__":
    main()
