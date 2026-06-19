"""
Visualization and Analysis Script
BONUS FEATURE B: Visualize training performance using graphs

This module creates visualizations of:
- Training progress (success rate over episodes)
- Reward learning curve
- Epsilon decay schedule
- Episode length trends
"""

import numpy as np
import json
import matplotlib.pyplot as plt
from typing import Dict, List


class TrainingVisualizer:
    """
    Visualizes training metrics and learning curves.
    """
    
    def __init__(self, training_results_path: str = "results/training_results.json"):
        """
        Initialize visualizer with training results.
        
        Args:
            training_results_path (str): Path to training results JSON
        """
        with open(training_results_path, 'r') as f:
            self.results = json.load(f)
        
        self.episode_rewards = self.results['episode_rewards']
        self.episode_lengths = self.results['episode_lengths']
        self.episode_successes = self.results['episode_successes']
        self.epsilon_history = self.results['epsilon_history']
    
    def plot_success_rate(self, window_size: int = 100, save_path: str = "results/success_rate.png"):
        """
        Plot success rate over training episodes.
        
        Args:
            window_size (int): Window for moving average
            save_path (str): Path to save figure
        """
        # Compute moving average
        moving_avg = []
        for i in range(len(self.episode_successes)):
            start = max(0, i - window_size + 1)
            avg = np.mean(self.episode_successes[start:i+1])
            moving_avg.append(avg * 100)
        
        plt.figure(figsize=(12, 6))
        plt.plot(moving_avg, linewidth=2, label=f'Success Rate (moving avg, window={window_size})')
        plt.xlabel('Episode', fontsize=12)
        plt.ylabel('Success Rate (%)', fontsize=12)
        plt.title('Training Progress: Success Rate Over Episodes', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()
    
    def plot_reward_curve(self, window_size: int = 100, save_path: str = "results/reward_curve.png"):
        """
        Plot reward learning curve.
        
        Args:
            window_size (int): Window for moving average
            save_path (str): Path to save figure
        """
        # Compute moving average of rewards
        moving_avg = []
        for i in range(len(self.episode_rewards)):
            start = max(0, i - window_size + 1)
            avg = np.mean(self.episode_rewards[start:i+1])
            moving_avg.append(avg)
        
        plt.figure(figsize=(12, 6))
        plt.plot(moving_avg, linewidth=2, color='green', label=f'Average Reward (window={window_size})')
        plt.xlabel('Episode', fontsize=12)
        plt.ylabel('Average Reward', fontsize=12)
        plt.title('Training Progress: Cumulative Reward Over Episodes', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        plt.axhline(y=0, color='red', linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()
    
    def plot_epsilon_decay(self, save_path: str = "results/epsilon_decay.png"):
        """
        Plot epsilon decay schedule.
        
        Args:
            save_path (str): Path to save figure
        """
        plt.figure(figsize=(12, 6))
        plt.plot(self.epsilon_history, linewidth=2, color='purple')
        plt.xlabel('Episode', fontsize=12)
        plt.ylabel('Epsilon (ε)', fontsize=12)
        plt.title('Exploration Rate Decay Over Training', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.axhline(y=0.01, color='red', linestyle='--', label='ε_min = 0.01', alpha=0.5)
        plt.legend(fontsize=10)
        plt.yscale('log')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()
    
    def plot_episode_length_trend(self, window_size: int = 100, save_path: str = "results/episode_length.png"):
        """
        Plot episode length trend (efficiency improvement).
        
        Args:
            window_size (int): Window for moving average
            save_path (str): Path to save figure
        """
        # Compute moving average of episode lengths
        moving_avg = []
        for i in range(len(self.episode_lengths)):
            start = max(0, i - window_size + 1)
            avg = np.mean(self.episode_lengths[start:i+1])
            moving_avg.append(avg)
        
        plt.figure(figsize=(12, 6))
        plt.plot(moving_avg, linewidth=2, color='orange', label=f'Avg Episode Length (window={window_size})')
        plt.xlabel('Episode', fontsize=12)
        plt.ylabel('Episode Length (steps)', fontsize=12)
        plt.title('Path Efficiency: Episode Length Over Training', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.legend(fontsize=10)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()
    
    def plot_combined_metrics(self, save_path: str = "results/combined_metrics.png"):
        """
        Plot all metrics in one figure (4 subplots).
        
        Args:
            save_path (str): Path to save figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        window = 100
        
        # 1. Success Rate
        moving_success = []
        for i in range(len(self.episode_successes)):
            start = max(0, i - window + 1)
            avg = np.mean(self.episode_successes[start:i+1]) * 100
            moving_success.append(avg)
        
        axes[0, 0].plot(moving_success, linewidth=2, color='blue')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Success Rate (%)')
        axes[0, 0].set_title('Success Rate')
        axes[0, 0].grid(True, alpha=0.3)
        
        # 2. Reward Curve
        moving_reward = []
        for i in range(len(self.episode_rewards)):
            start = max(0, i - window + 1)
            avg = np.mean(self.episode_rewards[start:i+1])
            moving_reward.append(avg)
        
        axes[0, 1].plot(moving_reward, linewidth=2, color='green')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Average Reward')
        axes[0, 1].set_title('Reward Learning Curve')
        axes[0, 1].grid(True, alpha=0.3)
        
        # 3. Epsilon Decay
        axes[1, 0].plot(self.epsilon_history, linewidth=2, color='purple')
        axes[1, 0].axhline(y=0.01, color='red', linestyle='--', alpha=0.5)
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Epsilon (ε)')
        axes[1, 0].set_title('Exploration Rate Decay')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].set_yscale('log')
        
        # 4. Episode Length
        moving_length = []
        for i in range(len(self.episode_lengths)):
            start = max(0, i - window + 1)
            avg = np.mean(self.episode_lengths[start:i+1])
            moving_length.append(avg)
        
        axes[1, 1].plot(moving_length, linewidth=2, color='orange')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Episode Length (steps)')
        axes[1, 1].set_title('Path Efficiency (Episode Length)')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.suptitle('Q-Learning Training Metrics', fontsize=16, fontweight='bold', y=1.00)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()
    
    def create_all_visualizations(self):
        """Create all visualizations."""
        print("\nGenerating visualizations...")
        self.plot_success_rate()
        self.plot_reward_curve()
        self.plot_epsilon_decay()
        self.plot_episode_length_trend()
        self.plot_combined_metrics()
        print("All visualizations saved to results/ directory\n")


def compare_exploration_strategies():
    """
    BONUS FEATURE C: Compare Pure ε-Greedy vs. Decaying ε-Greedy
    
    This function trains two agents with identical hyperparameters except:
    - Agent 1: Fixed ε (pure ε-greedy, no decay)
    - Agent 2: Decaying ε (exponential decay)
    """
    from environment import FrozenLakeEnv
    from agent import QLearningAgent
    from train import TrainingManager
    
    print("\n" + "=" * 80)
    print("BONUS FEATURE C: EXPLORATION STRATEGY COMPARISON")
    print("=" * 80)
    print("\nComparing Pure ε-Greedy vs. Decaying ε-Greedy\n")
    
    num_episodes = 2000
    
    # Strategy 1: Fixed epsilon
    print("Training Agent 1: Fixed ε = 0.1 (Pure ε-Greedy)...")
    env1 = FrozenLakeEnv()
    agent1 = QLearningAgent(
        num_states=env1.num_states,
        num_actions=env1.num_actions,
        alpha=0.1,
        gamma=0.99,
        epsilon=0.1,
        epsilon_decay=1.0,  # No decay
        epsilon_min=0.1
    )
    trainer1 = TrainingManager(env1, agent1)
    trainer1.train(num_episodes, verbose=False)
    stats1 = trainer1._compute_statistics()
    
    # Strategy 2: Decaying epsilon
    print("Training Agent 2: Decaying ε (Initial 1.0, decay=0.995)...")
    env2 = FrozenLakeEnv()
    agent2 = QLearningAgent(
        num_states=env2.num_states,
        num_actions=env2.num_actions,
        alpha=0.1,
        gamma=0.99,
        epsilon=1.0,
        epsilon_decay=0.995,
        epsilon_min=0.01
    )
    trainer2 = TrainingManager(env2, agent2)
    trainer2.train(num_episodes, verbose=False)
    stats2 = trainer2._compute_statistics()
    
    # Create comparison visualization
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Convert successes to percentages
    moving_window = 100
    success1 = []
    for i in range(len(trainer1.episode_successes)):
        start = max(0, i - moving_window + 1)
        avg = np.mean(trainer1.episode_successes[start:i+1]) * 100
        success1.append(avg)
    
    success2 = []
    for i in range(len(trainer2.episode_successes)):
        start = max(0, i - moving_window + 1)
        avg = np.mean(trainer2.episode_successes[start:i+1]) * 100
        success2.append(avg)
    
    axes[0].plot(success1, label='Fixed ε = 0.1', linewidth=2, color='blue')
    axes[0].plot(success2, label='Decaying ε (decay=0.995)', linewidth=2, color='orange')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Success Rate (%)')
    axes[0].set_title('Exploration Strategy Comparison: Success Rate')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Epsilon comparison
    axes[1].plot(trainer2.epsilon_history, linewidth=2, color='purple', label='Decaying ε')
    axes[1].axhline(y=0.1, color='blue', linestyle='--', linewidth=2, label='Fixed ε = 0.1')
    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Epsilon Value')
    axes[1].set_title('Exploration Rate Over Time')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    axes[1].set_yscale('log')
    
    plt.tight_layout()
    plt.savefig("results/exploration_strategy_comparison.png", dpi=300, bbox_inches='tight')
    print("Saved: results/exploration_strategy_comparison.png")
    plt.close()
    
    # Print comparison table
    print("\n" + "=" * 80)
    print("COMPARISON RESULTS")
    print("=" * 80)
    print(f"\n{'Metric':<30} {'Fixed ε=0.1':<20} {'Decaying ε':<20}")
    print("-" * 70)
    print(f"{'Overall Success Rate':<30} {stats1['overall_success_rate']:<19.2f}% {stats2['overall_success_rate']:<19.2f}%")
    print(f"{'Last 100 Episodes Success':<30} {stats1['last_100_success_rate']:<19.2f}% {stats2['last_100_success_rate']:<19.2f}%")
    print(f"{'Average Reward':<30} {stats1['average_reward']:<20.4f} {stats2['average_reward']:<20.4f}")
    print(f"{'Average Episode Length':<30} {stats1['average_length']:<20.2f} {stats2['average_length']:<20.2f}")
    print("-" * 70)
    
    print("\nConclusion:")
    if stats2['last_100_success_rate'] > stats1['last_100_success_rate']:
        print(f"✓ Decaying ε performs {stats2['last_100_success_rate'] - stats1['last_100_success_rate']:.2f}% better in final episodes")
        print("  → Allows early exploration, then converges to exploitation")
    else:
        print(f"✓ Fixed ε performs {stats1['last_100_success_rate'] - stats2['last_100_success_rate']:.2f}% better in final episodes")
        print("  → Maintains consistent exploration level")
    
    print("=" * 80 + "\n")


if __name__ == "__main__":
    # Create visualizations from training results
    print("\n" + "=" * 80)
    print("BONUS FEATURE B: TRAINING VISUALIZATION")
    print("=" * 80)
    
    try:
        visualizer = TrainingVisualizer("results/training_results.json")
        visualizer.create_all_visualizations()
    except FileNotFoundError:
        print("Training results not found. Run train.py first.")
    
    # Compare exploration strategies (bonus feature C)
    compare_exploration_strategies()
