"""
Training Script for Q-Learning Agent
Part C - Training & Hyperparameter Experimentation for DSCD 614 Assignment 1

This module trains the Q-Learning agent on the Frozen Lake environment,
experimenting with different hyperparameters and tracking statistics.
"""

import numpy as np
from environment import FrozenLakeEnv
from agent import QLearningAgent
from typing import Tuple, List, Dict
import json


class TrainingManager:
    """
    Manages the training process for the Q-Learning agent.
    
    Responsibilities:
    - Execute training episodes
    - Track training statistics
    - Experiment with different hyperparameters
    - Save training results
    """
    
    def __init__(self, env: FrozenLakeEnv, agent: QLearningAgent):
        """
        Initialize the training manager.
        
        Args:
            env (FrozenLakeEnv): The environment
            agent (QLearningAgent): The Q-Learning agent
        """
        self.env = env
        self.agent = agent
        
        # Statistics tracking
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_successes = []
        self.epsilon_history = []
        self.training_history = []
    
    def train_episode(self) -> Tuple[float, int, bool]:
        """
        Train the agent for one episode.
        
        Returns:
            tuple: (episode_reward, episode_length, success)
        """
        state = self.env.reset()
        episode_reward = 0.0
        episode_length = 0
        success = False
        
        # Maximum steps per episode to prevent infinite loops
        max_steps = 100
        
        while not self.env.is_terminal() and episode_length < max_steps:
            # Select action using epsilon-greedy
            action = self.agent.select_action(state, training=True)
            
            # Take action in environment
            next_state, reward, done = self.env.step(action)
            
            # Update Q-table
            self.agent.update(state, action, reward, next_state, done)
            
            episode_reward += reward
            episode_length += 1
            state = next_state
        
        # Check if episode was successful
        success = (self.env.current_state == self.env.goal_pos)
        
        # Decay epsilon for next episode
        self.agent.decay_epsilon()
        self.agent.training_episodes += 1
        
        return episode_reward, episode_length, success
    
    def train(self, num_episodes: int, verbose: bool = True) -> Dict:
        """
        Train the agent for multiple episodes.
        
        Args:
            num_episodes (int): Number of episodes to train
            verbose (bool): Print progress (default True)
        
        Returns:
            dict: Training statistics
        """
        print(f"\nStarting training for {num_episodes} episodes...")
        print(f"Agent hyperparameters: {self.agent.get_hyperparameters()}\n")
        
        for episode in range(num_episodes):
            reward, length, success = self.train_episode()
            
            self.episode_rewards.append(reward)
            self.episode_lengths.append(length)
            self.episode_successes.append(success)
            self.epsilon_history.append(self.agent.epsilon)
            
            # Print progress
            if verbose and (episode + 1) % (num_episodes // 10) == 0:
                avg_reward = np.mean(self.episode_rewards[-100:])
                success_rate = np.mean(self.episode_successes[-100:]) * 100
                print(
                    f"Episode {episode + 1}/{num_episodes} | "
                    f"Avg Reward: {avg_reward:.3f} | "
                    f"Success Rate (last 100): {success_rate:.1f}% | "
                    f"ε: {self.agent.epsilon:.4f}"
                )
        
        # Compute final statistics
        stats = self._compute_statistics()
        return stats
    
    def _compute_statistics(self) -> Dict:
        """
        Compute training statistics.
        
        Returns:
            dict: Training statistics
        """
        total_episodes = len(self.episode_rewards)
        total_successes = sum(self.episode_successes)
        success_rate = (total_successes / total_episodes * 100) if total_episodes > 0 else 0
        
        avg_reward = np.mean(self.episode_rewards) if self.episode_rewards else 0
        avg_length = np.mean(self.episode_lengths) if self.episode_lengths else 0
        
        # Last 100 episodes statistics
        last_n = min(100, total_episodes)
        last_100_success_rate = (
            sum(self.episode_successes[-last_n:]) / last_n * 100
            if last_n > 0 else 0
        )
        last_100_reward = np.mean(self.episode_rewards[-last_n:]) if last_n > 0 else 0
        
        stats = {
            "total_episodes": total_episodes,
            "total_successes": total_successes,
            "overall_success_rate": success_rate,
            "average_reward": avg_reward,
            "average_length": avg_length,
            "last_100_success_rate": last_100_success_rate,
            "last_100_reward": last_100_reward,
            "final_epsilon": self.agent.epsilon,
            "hyperparameters": self.agent.get_hyperparameters()
        }
        
        return stats
    
    def print_statistics(self) -> None:
        """Print training statistics."""
        stats = self._compute_statistics()
        
        print("\n" + "=" * 60)
        print("TRAINING STATISTICS")
        print("=" * 60)
        print(f"Total Episodes: {stats['total_episodes']}")
        print(f"Total Successes: {stats['total_successes']}")
        print(f"Overall Success Rate: {stats['overall_success_rate']:.2f}%")
        print(f"Average Reward: {stats['average_reward']:.4f}")
        print(f"Average Episode Length: {stats['average_length']:.2f}")
        print(f"\nLast 100 Episodes:")
        print(f"  Success Rate: {stats['last_100_success_rate']:.2f}%")
        print(f"  Average Reward: {stats['last_100_reward']:.4f}")
        print(f"\nFinal Epsilon: {stats['final_epsilon']:.6f}")
        print("=" * 60 + "\n")
    
    def save_results(self, filepath: str) -> None:
        """
        Save training results to a JSON file.
        
        Args:
            filepath (str): Path to save results
        """
        stats = self._compute_statistics()
        results = {
            "statistics": stats,
            "episode_rewards": self.episode_rewards,
            "episode_lengths": self.episode_lengths,
            "episode_successes": self.episode_successes,
            "epsilon_history": self.epsilon_history
        }
        
        # Convert numpy types to Python types for JSON serialization
        results_serializable = {
            "statistics": stats,
            "episode_rewards": [float(x) for x in self.episode_rewards],
            "episode_lengths": [int(x) for x in self.episode_lengths],
            "episode_successes": [bool(x) for x in self.episode_successes],
            "epsilon_history": [float(x) for x in self.epsilon_history]
        }
        
        with open(filepath, 'w') as f:
            json.dump(results_serializable, f, indent=2)
        print(f"Training results saved to {filepath}")


def hyperparameter_experiment() -> Dict:
    """
    Run hyperparameter experiments with different configurations.
    
    Tests combinations of:
    - Learning rates: [0.05, 0.1, 0.2]
    - Discount factors: [0.9, 0.95, 0.99]
    - Epsilon decay: [0.99, 0.995, 0.9975]
    
    Returns:
        dict: Results from all experiments
    """
    learning_rates = [0.05, 0.1, 0.2]
    discount_factors = [0.9, 0.95, 0.99]
    epsilon_decays = [0.99, 0.995, 0.9975]
    
    num_episodes = 2000
    results = {}
    
    print("\n" + "=" * 70)
    print("HYPERPARAMETER EXPERIMENT")
    print("=" * 70)
    print(f"Testing combinations of learning rates, discount factors, and epsilon decay")
    print(f"Training episodes: {num_episodes}")
    print("=" * 70 + "\n")
    
    experiment_count = 0
    total_experiments = len(learning_rates) * len(discount_factors) * len(epsilon_decays)
    
    for alpha in learning_rates:
        for gamma in discount_factors:
            for epsilon_decay in epsilon_decays:
                experiment_count += 1
                
                # Create fresh environment and agent
                env = FrozenLakeEnv()
                agent = QLearningAgent(
                    num_states=env.num_states,
                    num_actions=env.num_actions,
                    alpha=alpha,
                    gamma=gamma,
                    epsilon=1.0,
                    epsilon_decay=epsilon_decay,
                    epsilon_min=0.01
                )
                
                # Train
                trainer = TrainingManager(env, agent)
                stats = trainer.train(num_episodes, verbose=False)
                
                # Store results
                config_name = f"α={alpha}_γ={gamma}_decay={epsilon_decay}"
                results[config_name] = stats
                
                print(
                    f"[{experiment_count}/{total_experiments}] {config_name} | "
                    f"Success Rate: {stats['last_100_success_rate']:.1f}% | "
                    f"Avg Reward: {stats['last_100_reward']:.4f}"
                )
    
    # Find best configuration
    best_config = max(
        results.items(),
        key=lambda x: x[1]['last_100_success_rate']
    )
    
    print("\n" + "=" * 70)
    print(f"BEST CONFIGURATION: {best_config[0]}")
    print(f"Success Rate (last 100): {best_config[1]['last_100_success_rate']:.2f}%")
    print(f"Average Reward (last 100): {best_config[1]['last_100_reward']:.4f}")
    print("=" * 70 + "\n")
    
    return results


def train_best_agent(
    alpha: float = 0.1,
    gamma: float = 0.99,
    epsilon_decay: float = 0.995,
    num_episodes: int = 5000
) -> Tuple[FrozenLakeEnv, QLearningAgent, TrainingManager]:
    """
    Train the agent using best hyperparameters for full training.
    
    Args:
        alpha (float): Learning rate
        gamma (float): Discount factor
        epsilon_decay (float): Epsilon decay rate
        num_episodes (int): Number of episodes to train
    
    Returns:
        tuple: (environment, agent, trainer)
    """
    env = FrozenLakeEnv()
    agent = QLearningAgent(
        num_states=env.num_states,
        num_actions=env.num_actions,
        alpha=alpha,
        gamma=gamma,
        epsilon=1.0,
        epsilon_decay=epsilon_decay,
        epsilon_min=0.01
    )
    
    trainer = TrainingManager(env, agent)
    trainer.train(num_episodes, verbose=True)
    trainer.print_statistics()
    
    return env, agent, trainer


if __name__ == "__main__":
    # Run hyperparameter experiment
    exp_results = hyperparameter_experiment()
    
    # Save experiment results
    with open("results/hyperparameter_experiment.json", "w") as f:
        # Convert to serializable format
        serializable_results = {}
        for config, stats in exp_results.items():
            serializable_results[config] = {
                k: (float(v) if isinstance(v, (int, float, np.number)) else v)
                for k, v in stats.items()
                if k != "hyperparameters"
            }
        json.dump(serializable_results, f, indent=2)
    
    print("Hyperparameter experiment results saved to results/hyperparameter_experiment.json")
    
    # Train final agent with best hyperparameters
    print("\n" + "=" * 70)
    print("TRAINING FINAL AGENT WITH BEST HYPERPARAMETERS")
    print("=" * 70 + "\n")
    
    env, agent, trainer = train_best_agent(
        alpha=0.1,
        gamma=0.99,
        epsilon_decay=0.995,
        num_episodes=5000
    )
    
    # Save final agent
    agent.save_q_table("results/q_table.npy")
    agent.save_policy("results/learned_policy.json")
    trainer.save_results("results/training_results.json")
    
    # Display learned policy
    policy = agent.get_policy()
    env.render_policy(policy)
