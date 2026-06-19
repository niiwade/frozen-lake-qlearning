"""
Evaluation Script for Q-Learning Agent
Part E - Evaluation of Trained Agent for DSCD 614 Assignment 1

This module evaluates the trained Q-Learning agent on the Frozen Lake
environment over multiple episodes without exploration.
"""

import numpy as np
from environment import FrozenLakeEnv
from agent import QLearningAgent
from typing import Dict, List, Tuple


class EvaluationManager:
    """
    Manages evaluation of the trained Q-Learning agent.
    
    Responsibilities:
    - Run evaluation episodes (no exploration)
    - Compute evaluation metrics
    - Track paths taken by the agent
    - Generate detailed evaluation reports
    """
    
    def __init__(self, env: FrozenLakeEnv, agent: QLearningAgent):
        """
        Initialize the evaluation manager.
        
        Args:
            env (FrozenLakeEnv): The environment
            agent (QLearningAgent): The trained Q-Learning agent
        """
        self.env = env
        self.agent = agent
        
        # Evaluation statistics
        self.eval_episode_rewards = []
        self.eval_episode_lengths = []
        self.eval_successes = []
        self.eval_paths = []
        self.eval_episodes = 0
    
    def evaluate_episode(self, render: bool = False) -> Tuple[float, int, bool, List[Tuple[int, int]]]:
        """
        Evaluate the agent for one episode (exploitation only).
        
        Args:
            render (bool): Whether to render the environment (default False)
        
        Returns:
            tuple: (episode_reward, episode_length, success, path)
        """
        state = self.env.reset()
        episode_reward = 0.0
        episode_length = 0
        path = [self.env.current_state]
        
        # Maximum steps per episode
        max_steps = 100
        
        while not self.env.is_terminal() and episode_length < max_steps:
            # Select best action (exploitation only, training=False)
            action = self.agent.select_action(state, training=False)
            
            # Take action
            next_state, reward, done = self.env.step(action)
            
            episode_reward += reward
            episode_length += 1
            path.append(self.env.current_state)
            state = next_state
            
            if render:
                self.env.render()
        
        # Check if successful
        success = (self.env.current_state == self.env.goal_pos)
        
        return episode_reward, episode_length, success, path
    
    def evaluate(self, num_episodes: int, verbose: bool = True) -> Dict:
        """
        Evaluate the agent over multiple episodes.
        
        Args:
            num_episodes (int): Number of evaluation episodes
            verbose (bool): Print progress (default True)
        
        Returns:
            dict: Evaluation statistics
        """
        print(f"\nEvaluating agent over {num_episodes} episodes...")
        print(f"Agent hyperparameters: {self.agent.get_hyperparameters()}\n")
        
        for episode in range(num_episodes):
            reward, length, success, path = self.evaluate_episode(render=False)
            
            self.eval_episode_rewards.append(reward)
            self.eval_episode_lengths.append(length)
            self.eval_successes.append(success)
            self.eval_paths.append(path)
            self.eval_episodes += 1
            
            # Print progress
            if verbose and (episode + 1) % max(1, num_episodes // 10) == 0:
                current_success_rate = np.mean(self.eval_successes) * 100
                current_avg_reward = np.mean(self.eval_episode_rewards)
                print(
                    f"Episode {episode + 1}/{num_episodes} | "
                    f"Success Rate: {current_success_rate:.2f}% | "
                    f"Avg Reward: {current_avg_reward:.4f}"
                )
        
        # Compute statistics
        stats = self._compute_statistics()
        return stats
    
    def _compute_statistics(self) -> Dict:
        """
        Compute evaluation statistics.
        
        Returns:
            dict: Evaluation statistics
        """
        num_episodes = len(self.eval_episode_rewards)
        num_successes = sum(self.eval_successes)
        num_failures = num_episodes - num_successes
        
        success_rate = (num_successes / num_episodes * 100) if num_episodes > 0 else 0
        avg_reward = np.mean(self.eval_episode_rewards) if self.eval_episode_rewards else 0
        avg_length = np.mean(self.eval_episode_lengths) if self.eval_episode_lengths else 0
        
        stats = {
            "num_episodes": num_episodes,
            "num_successes": num_successes,
            "num_failures": num_failures,
            "success_rate_percent": success_rate,
            "average_reward": avg_reward,
            "average_episode_length": avg_length,
            "min_episode_length": int(np.min(self.eval_episode_lengths)) if self.eval_episode_lengths else 0,
            "max_episode_length": int(np.max(self.eval_episode_lengths)) if self.eval_episode_lengths else 0,
            "std_episode_length": float(np.std(self.eval_episode_lengths)) if self.eval_episode_lengths else 0
        }
        
        return stats
    
    def print_evaluation_report(self) -> None:
        """Print comprehensive evaluation report."""
        stats = self._compute_statistics()
        
        print("\n" + "=" * 70)
        print("EVALUATION REPORT")
        print("=" * 70)
        print(f"Evaluation Episodes: {stats['num_episodes']}")
        print(f"\nResults:")
        print(f"  Successful Episodes: {stats['num_successes']}")
        print(f"  Failed Episodes: {stats['num_failures']}")
        print(f"  Success Rate: {stats['success_rate_percent']:.2f}%")
        print(f"\nReward Statistics:")
        print(f"  Average Reward: {stats['average_reward']:.4f}")
        print(f"\nEpisode Length Statistics:")
        print(f"  Average: {stats['average_episode_length']:.2f} steps")
        print(f"  Min: {stats['min_episode_length']} steps")
        print(f"  Max: {stats['max_episode_length']} steps")
        print(f"  Std Dev: {stats['std_episode_length']:.2f}")
        print("=" * 70 + "\n")
    
    def show_sample_paths(self, num_samples: int = 5) -> None:
        """
        Show sample paths taken by the agent.
        
        Args:
            num_samples (int): Number of sample paths to show
        """
        if not self.eval_paths:
            print("No evaluation paths recorded. Run evaluation first.")
            return
        
        num_samples = min(num_samples, len(self.eval_paths))
        
        print("\n" + "=" * 70)
        print(f"SAMPLE PATHS (showing {num_samples} episodes)")
        print("=" * 70)
        
        for i, (path, success) in enumerate(
            zip(self.eval_paths[:num_samples], self.eval_successes[:num_samples])
        ):
            status = "✓ SUCCESS" if success else "✗ FAILURE"
            print(f"\nEpisode {i + 1}: {status} ({len(path)} steps)")
            print(f"  Path: {' → '.join([str(p) for p in path[:10]])}", end="")
            if len(path) > 10:
                print(f" ... → {path[-1]}")
            else:
                print()
    
    def get_success_episodes(self) -> List[int]:
        """
        Get indices of successful episodes.
        
        Returns:
            list: Indices of successful episodes
        """
        return [i for i, success in enumerate(self.eval_successes) if success]
    
    def get_failure_episodes(self) -> List[int]:
        """
        Get indices of failed episodes.
        
        Returns:
            list: Indices of failed episodes
        """
        return [i for i, success in enumerate(self.eval_successes) if not success]
    
    def analyze_failures(self) -> None:
        """Analyze failure patterns."""
        failure_indices = self.get_failure_episodes()
        
        if not failure_indices:
            print("\nNo failures to analyze - agent achieved 100% success rate!")
            return
        
        print("\n" + "=" * 70)
        print(f"FAILURE ANALYSIS ({len(failure_indices)} failures)")
        print("=" * 70)
        
        failure_paths = [self.eval_paths[i] for i in failure_indices]
        failure_lengths = [self.eval_episode_lengths[i] for i in failure_indices]
        
        avg_failure_length = np.mean(failure_lengths)
        
        print(f"Total Failures: {len(failure_indices)}")
        print(f"Average Steps to Failure: {avg_failure_length:.2f}")
        
        print(f"\nShowing first 3 failure paths:")
        for i, (idx, path) in enumerate(zip(failure_indices[:3], failure_paths[:3])):
            final_pos = path[-1] if path else None
            in_hole = final_pos in self.env.holes if final_pos else False
            print(f"\nFailure {i + 1}: {path[-1]} {'(hole)' if in_hole else '(other)'}")
            print(f"  Path: {' → '.join([str(p) for p in path[:10]])}", end="")
            if len(path) > 10:
                print(f" ... → {path[-1]}")
            else:
                print()
        
        print("=" * 70 + "\n")


def evaluate_trained_agent(
    agent_q_table_path: str = "results/q_table.npy",
    num_episodes: int = 100
) -> Tuple[FrozenLakeEnv, QLearningAgent, EvaluationManager]:
    """
    Evaluate a trained agent loaded from saved Q-table.
    
    Args:
        agent_q_table_path (str): Path to saved Q-table
        num_episodes (int): Number of evaluation episodes
    
    Returns:
        tuple: (environment, agent, evaluator)
    """
    env = FrozenLakeEnv()
    agent = QLearningAgent(
        num_states=env.num_states,
        num_actions=env.num_actions
    )
    
    # Load trained Q-table
    try:
        agent.load_q_table(agent_q_table_path)
    except FileNotFoundError:
        print(f"Warning: Q-table not found at {agent_q_table_path}")
        print("Using untrained agent")
    
    # Evaluate
    evaluator = EvaluationManager(env, agent)
    evaluator.evaluate(num_episodes, verbose=True)
    
    return env, agent, evaluator


if __name__ == "__main__":
    # Evaluate trained agent over 100 episodes
    print("=" * 70)
    print("EVALUATING TRAINED AGENT")
    print("=" * 70)
    
    env, agent, evaluator = evaluate_trained_agent(
        agent_q_table_path="results/q_table.npy",
        num_episodes=100
    )
    
    # Print evaluation report
    evaluator.print_evaluation_report()
    
    # Show sample paths
    evaluator.show_sample_paths(num_samples=5)
    
    # Analyze failures
    evaluator.analyze_failures()
    
    # Extract and display learned policy
    policy = agent.get_policy()
    env.render_policy(policy)
