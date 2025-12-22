"""
Evaluation and Visualization Script for Lunar Lander
CS461 Final Project - Part 2

Functions:
1. Evaluate trained agents
2. Render episodes and save videos
3. Compare baseline vs modified experiments
"""

import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import json
import os
from tqdm import tqdm
import imageio
a
from dqn_agent import DQNAgent
from train_modified import NoisySensorWrapper, RewardShapingWrapper


class LunarLanderEvaluator:
    """Evaluator for trained Lunar Lander agents."""

    def __init__(self, model_path, modification_type='baseline', device=None):
        """
        Initialize evaluator.

        Args:
            model_path: Path to trained model
            modification_type: 'baseline', 'sensor', or 'reward'
            device: Device to use
        """
        self.model_path = model_path
        self.modification_type = modification_type
        self.device = device

        # Create environment based on modification type
        base_env = gym.make('LunarLander-v3')

        if modification_type == 'sensor':
            self.env = NoisySensorWrapper(base_env, noise_std=0.1)
        elif modification_type == 'reward':
            self.env = RewardShapingWrapper(base_env)
        else:  # baseline
            self.env = base_env

        # Create agent
        self.agent = DQNAgent(
            state_dim=8,
            action_dim=4,
            hidden_dims=[256, 256],
            device=device
        )

        # Load trained model
        self.agent.load(model_path)
        self.agent.epsilon = 0.0  # Greedy evaluation (no exploration)

        print(f"Loaded model from: {model_path}")
        print(f"Modification type: {modification_type}")

    def evaluate(self, num_episodes=100, render=False):
        """
        Evaluate agent performance.

        Args:
            num_episodes: Number of episodes to evaluate
            render: Whether to render episodes

        Returns:
            results: Dictionary with evaluation statistics
        """
        print(f"\nEvaluating agent for {num_episodes} episodes...")

        episode_rewards = []
        episode_lengths = []
        successes = 0

        for episode in tqdm(range(num_episodes)):
            state, info = self.env.reset()
            episode_reward = 0
            steps = 0

            while True:
                # Select action (greedy)
                action = self.agent.select_action(state, evaluation=True)

                # Take action
                next_state, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated

                episode_reward += reward
                steps += 1
                state = next_state

                if done:
                    break

            episode_rewards.append(episode_reward)
            episode_lengths.append(steps)

            # Count successes (reward > 200 typically means successful landing)
            if episode_reward >= 200:
                successes += 1

        # Compute statistics
        avg_reward = np.mean(episode_rewards)
        std_reward = np.std(episode_rewards)
        success_rate = (successes / num_episodes) * 100

        results = {
            'num_episodes': num_episodes,
            'avg_reward': avg_reward,
            'std_reward': std_reward,
            'min_reward': np.min(episode_rewards),
            'max_reward': np.max(episode_rewards),
            'success_rate': success_rate,
            'episode_rewards': episode_rewards,
            'episode_lengths': episode_lengths
        }

        # Print results
        print("\n" + "="*60)
        print("Evaluation Results")
        print("="*60)
        print(f"Average Reward: {avg_reward:.2f} ± {std_reward:.2f}")
        print(f"Min Reward: {results['min_reward']:.2f}")
        print(f"Max Reward: {results['max_reward']:.2f}")
        print(f"Success Rate: {success_rate:.1f}%")
        print(f"Avg Episode Length: {np.mean(episode_lengths):.1f}")
        print("="*60)

        return results

    def render_episode(self, output_path=None, max_steps=1000):
        """
        Render a single episode and optionally save as video.

        Args:
            output_path: Path to save video (None = just render)
            max_steps: Maximum steps in episode

        Returns:
            episode_reward: Total reward for the episode
        """
        # Create render environment
        if output_path:
            env = gym.make('LunarLander-v3', render_mode='rgb_array')
        else:
            env = gym.make('LunarLander-v3', render_mode='human')

        # Apply modification if needed
        if self.modification_type == 'sensor':
            env = NoisySensorWrapper(env, noise_std=0.1)
        elif self.modification_type == 'reward':
            env = RewardShapingWrapper(env)

        state, info = env.reset()
        episode_reward = 0
        frames = []

        for step in range(max_steps):
            # Render
            if output_path:
                frame = env.render()
                frames.append(frame)

            # Select action
            action = self.agent.select_action(state, evaluation=True)

            # Take action
            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            episode_reward += reward
            state = next_state

            if done:
                # Render final frame
                if output_path:
                    frame = env.render()
                    frames.append(frame)
                break

        env.close()

        # Save video
        if output_path and frames:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            imageio.mimsave(output_path, frames, fps=30)
            print(f"Video saved to: {output_path}")

        return episode_reward


def compare_experiments():
    """Compare baseline vs modified experiments."""
    print("\n" + "="*60)
    print("Comparing Baseline vs Modified Experiments")
    print("="*60)

    # Load results
    results = {}
    experiment_names = ['baseline', 'sensor', 'reward']

    for name in experiment_names:
        result_path = f'../results/part2/{name}_results.json'
        if os.path.exists(result_path):
            with open(result_path, 'r') as f:
                results[name] = json.load(f)
            print(f"Loaded {name} results")
        else:
            print(f"Warning: {name} results not found")

    if len(results) == 0:
        print("No results found to compare!")
        return

    # Create comparison plots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    colors = {'baseline': 'blue', 'sensor': 'red', 'reward': 'green'}
    labels = {
        'baseline': 'Baseline',
        'sensor': 'Sensor Noise',
        'reward': 'Reward Shaping'
    }

    # Plot 1: Moving average rewards
    for name, data in results.items():
        if 'moving_avg_rewards' in data:
            axes[0, 0].plot(data['moving_avg_rewards'],
                           label=labels[name],
                           color=colors[name],
                           linewidth=2,
                           alpha=0.8)

    axes[0, 0].axhline(y=200, color='gray', linestyle='--', alpha=0.5, label='Solved (200)')
    axes[0, 0].axhline(y=100, color='gray', linestyle=':', alpha=0.5, label='Target (100)')
    axes[0, 0].set_xlabel('Episode', fontsize=12)
    axes[0, 0].set_ylabel('Moving Average Reward', fontsize=12)
    axes[0, 0].set_title('Learning Curves Comparison', fontsize=14, fontweight='bold')
    axes[0, 0].legend(fontsize=10)
    axes[0, 0].grid(True, alpha=0.3)

    # Plot 2: Episode rewards (last 500 episodes)
    for name, data in results.items():
        if 'episode_rewards' in data:
            rewards = data['episode_rewards'][-500:]  # Last 500 episodes
            axes[0, 1].plot(rewards,
                           label=labels[name],
                           color=colors[name],
                           alpha=0.4)

    axes[0, 1].set_xlabel('Episode (Last 500)', fontsize=12)
    axes[0, 1].set_ylabel('Episode Reward', fontsize=12)
    axes[0, 1].set_title('Episode Rewards (Final 500 Episodes)', fontsize=14, fontweight='bold')
    axes[0, 1].legend(fontsize=10)
    axes[0, 1].grid(True, alpha=0.3)

    # Plot 3: Final performance distribution
    final_rewards = {}
    for name, data in results.items():
        if 'episode_rewards' in data:
            # Take last 100 episodes as final performance
            final_rewards[name] = data['episode_rewards'][-100:]

    if final_rewards:
        positions = range(len(final_rewards))
        box_data = [final_rewards[name] for name in final_rewards.keys()]
        bp = axes[1, 0].boxplot(box_data,
                                labels=[labels[name] for name in final_rewards.keys()],
                                patch_artist=True)

        # Color boxes
        for patch, name in zip(bp['boxes'], final_rewards.keys()):
            patch.set_facecolor(colors[name])
            patch.set_alpha(0.6)

        axes[1, 0].axhline(y=200, color='gray', linestyle='--', alpha=0.5)
        axes[1, 0].axhline(y=100, color='gray', linestyle=':', alpha=0.5)
        axes[1, 0].set_ylabel('Reward', fontsize=12)
        axes[1, 0].set_title('Final Performance Distribution (Last 100 Episodes)',
                             fontsize=14, fontweight='bold')
        axes[1, 0].grid(True, alpha=0.3, axis='y')

    # Plot 4: Summary statistics table
    axes[1, 1].axis('off')

    summary_data = []
    for name, data in results.items():
        if 'moving_avg_rewards' in data:
            final_avg = data['moving_avg_rewards'][-1]
            max_avg = max(data['moving_avg_rewards'])
            summary_data.append([
                labels[name],
                f"{final_avg:.1f}",
                f"{max_avg:.1f}"
            ])

    if summary_data:
        table = axes[1, 1].table(
            cellText=summary_data,
            colLabels=['Experiment', 'Final Avg', 'Best Avg'],
            cellLoc='center',
            loc='center',
            colWidths=[0.4, 0.3, 0.3]
        )
        table.auto_set_font_size(False)
        table.set_fontsize(12)
        table.scale(1, 2)

        # Color header
        for i in range(3):
            table[(0, i)].set_facecolor('#40466e')
            table[(0, i)].set_text_props(weight='bold', color='white')

        # Color rows
        for i, name in enumerate(results.keys(), start=1):
            table[(i, 0)].set_facecolor(colors[name])
            table[(i, 0)].set_alpha(0.3)

    axes[1, 1].set_title('Performance Summary', fontsize=14, fontweight='bold')

    plt.tight_layout()
    plt.savefig('../results/part2/comparison.png', dpi=300, bbox_inches='tight')
    print(f"\nComparison plot saved to: ../results/part2/comparison.png")
    plt.close()


def main():
    """Main function."""
    import argparse

    parser = argparse.ArgumentParser(description='Evaluate Lunar Lander Agent')
    parser.add_argument('--model', type=str, required=True, help='Path to model file')
    parser.add_argument('--type', type=str, default='baseline',
                        choices=['baseline', 'sensor', 'reward'],
                        help='Modification type')
    parser.add_argument('--episodes', type=int, default=100,
                        help='Number of evaluation episodes')
    parser.add_argument('--render', action='store_true', help='Render episodes')
    parser.add_argument('--save_video', type=str, help='Path to save video')
    parser.add_argument('--compare', action='store_true', help='Generate comparison plots')

    args = parser.parse_args()

    if args.compare:
        compare_experiments()
    else:
        # Create evaluator
        evaluator = LunarLanderEvaluator(args.model, args.type)

        # Evaluate
        results = evaluator.evaluate(num_episodes=args.episodes, render=args.render)

        # Save results
        os.makedirs('../results/part2', exist_ok=True)
        with open(f'../results/part2/{args.type}_evaluation.json', 'w') as f:
            json.dump(results, f, indent=4)

        # Render and save video if requested
        if args.save_video:
            print("\nRendering episode...")
            reward = evaluator.render_episode(output_path=args.save_video)
            print(f"Episode reward: {reward:.2f}")


if __name__ == "__main__":
    main()
