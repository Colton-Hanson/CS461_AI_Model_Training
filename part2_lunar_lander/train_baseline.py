"""
Baseline DQN Training for Lunar Lander
CS461 Final Project - Part 2

Trains DQN agent on standard Lunar Lander environment.
"""

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import json
import os
from tqdm import tqdm

from dqn_agent import DQNAgent


class LunarLanderTrainer:
    """Trainer for Lunar Lander DQN agent."""
    # TEMP FOR TESTING 
    def __init__(self, num_episodes=2000, max_steps_per_episode=1000,
                 print_every=100, save_every=250, device=None):
    
        """
        Initialize trainer.

        Args:
            num_episodes: Number of episodes to train
            max_steps_per_episode: Maximum steps per episode
            print_every: Print stats every N episodes
            save_every: Save model every N episodes
            device: Device to use
        """
        self.num_episodes = num_episodes
        self.max_steps_per_episode = max_steps_per_episode
        self.print_every = print_every
        self.save_every = save_every
        self.device = device

        # Create environment
        self.env = gym.make('LunarLander-v3')

        # Get state and action dimensions
        self.state_dim = self.env.observation_space.shape[0]
        self.action_dim = self.env.action_space.n

        print(f"Environment: LunarLander-v3")
        print(f"State dimension: {self.state_dim}")
        print(f"Action dimension: {self.action_dim}")

        # Create agent
        self.agent = DQNAgent(
            state_dim=self.state_dim,
            action_dim=self.action_dim,
            hidden_dims=[256, 256],  # Larger network for better performance
            lr=0.0005,  # Learning rate
            gamma=0.99,  # Discount factor
            epsilon_start=1.0,  # Initial exploration
            epsilon_end=0.01,  # Minimum exploration
            epsilon_decay=0.995,  # Decay rate
            buffer_capacity=100000,  # Large replay buffer
            batch_size=64,
            use_target_network=True,
            target_update_freq=10,  # Update target every 10 episodes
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
        print("Starting DQN Training - Baseline")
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

            # Compute moving average (last 100 episodes)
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
        """Save model and training stats."""
        os.makedirs('../models/part2', exist_ok=True)
        self.agent.save(f'../models/part2/baseline_{name}.pth')

    def save_results(self):
        """Save training results."""
        os.makedirs('../results/part2', exist_ok=True)

        # Convert NumPy types to Python native types for JSON serialization
        results = {
            'episode_rewards': [float(x) for x in self.episode_rewards],
            'episode_lengths': [int(x) for x in self.episode_lengths],
            'training_losses': [float(x) for x in self.training_losses],
            'moving_avg_rewards': [float(x) for x in self.moving_avg_rewards],
            'config': {
                'num_episodes': self.num_episodes,
                'max_steps': self.max_steps_per_episode,
                'state_dim': self.state_dim,
                'action_dim': self.action_dim,
                'hidden_dims': [256, 256],
                'lr': 0.0005,
                'gamma': 0.99,
                'epsilon_start': 1.0,
                'epsilon_end': 0.01,
                'epsilon_decay': 0.995,
                'buffer_capacity': 100000,
                'batch_size': 64,
                'use_target_network': True,
                'target_update_freq': 10
            }
        }

        with open('../results/part2/baseline_results.json', 'w') as f:
            json.dump(results, f, indent=4)

        print(f"\nResults saved to: ../results/part2/baseline_results.json")

    def plot_results(self):
        """Plot training results."""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Episode rewards
        axes[0, 0].plot(self.episode_rewards, alpha=0.3, label='Episode Reward')
        axes[0, 0].plot(self.moving_avg_rewards, linewidth=2, label='Moving Avg (100)')
        axes[0, 0].axhline(y=200, color='g', linestyle='--', label='Solved Threshold (200)')
        axes[0, 0].axhline(y=100, color='orange', linestyle='--', label='Target (100)')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].set_title('Episode Rewards - Baseline DQN')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # Moving average (zoomed)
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
        plt.savefig('../results/part2/baseline_training_curves.png', dpi=300, bbox_inches='tight')
        print(f"Training curves saved to: ../results/part2/baseline_training_curves.png")
        plt.close()


def main():
    """Main function."""
    import argparse

    parser = argparse.ArgumentParser(description='Train DQN on Lunar Lander (Baseline)')
    parser.add_argument('--episodes', type=int, default=2000, help='Number of episodes')
    parser.add_argument('--max_steps', type=int, default=1000, help='Max steps per episode')
    parser.add_argument('--print_every', type=int, default=100, help='Print frequency')

    args = parser.parse_args()

    # Create trainer
    trainer = LunarLanderTrainer(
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
