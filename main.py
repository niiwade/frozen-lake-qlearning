"""
Main Script: Complete Q-Learning Pipeline
DSCD 614 - Reinforcement Learning Assignment 1

This script runs the complete pipeline:
1. Environment creation
2. Hyperparameter experimentation
3. Training with best hyperparameters
4. Evaluation
5. Policy visualization
"""

import os
import sys
import numpy as np
from environment import FrozenLakeEnv
from agent import QLearningAgent
from train import TrainingManager, hyperparameter_experiment, train_best_agent
from evaluate import EvaluationManager, evaluate_trained_agent


def create_results_directory():
    """Create results directory if it doesn't exist."""
    os.makedirs("results", exist_ok=True)


def print_header(text: str):
    """Print a formatted header."""
    print("\n" + "=" * 80)
    print(f"  {text}")
    print("=" * 80 + "\n")


def main():
    """Run the complete Q-Learning pipeline."""
    
    create_results_directory()
    
    print("\n")
    print("╔" + "=" * 78 + "╗")
    print("║" + " " * 78 + "║")
    print("║" + "  FROZEN LAKE Q-LEARNING FROM FIRST PRINCIPLES".center(78) + "║")
    print("║" + "  DSCD 614 - Reinforcement Learning Assignment 1".center(78) + "║")
    print("║" + " " * 78 + "║")
    print("╚" + "=" * 78 + "╝")
    
    # =========================================================================
    # PART 1: Environment Initialization
    # =========================================================================
    print_header("PART 1: ENVIRONMENT INITIALIZATION")
    
    env = FrozenLakeEnv()
    info = env.get_info()
    
    print(f"Environment created successfully!")
    print(f"  Grid Size: {info['grid_size']}×{info['grid_size']}")
    print(f"  Total States: {info['num_states']}")
    print(f"  Total Actions: {info['num_actions']}")
    print(f"  Start Position: {info['start_pos']}")
    print(f"  Goal Position: {info['goal_pos']}")
    print(f"  Number of Holes: {info['num_holes']}")
    
    # =========================================================================
    # PART 2: Hyperparameter Experimentation (Optional - commented out for speed)
    # =========================================================================
    # Uncomment the following lines to run hyperparameter experiments
    # print_header("PART 2: HYPERPARAMETER EXPERIMENTATION")
    # exp_results = hyperparameter_experiment()
    # print(f"\nExperiment results saved to results/hyperparameter_experiment.json")
    
    # =========================================================================
    # PART 3: Training with Best Hyperparameters
    # =========================================================================
    print_header("PART 3: TRAINING WITH BEST HYPERPARAMETERS")
    
    # Use proven best hyperparameters
    env, agent, trainer = train_best_agent(
        alpha=0.1,
        gamma=0.99,
        epsilon_decay=0.995,
        num_episodes=5000
    )
    
    # Save trained model
    agent.save_q_table("results/q_table.npy")
    agent.save_policy("results/learned_policy.json")
    trainer.save_results("results/training_results.json")
    
    print("\nTraining artifacts saved:")
    print("  - Q-table: results/q_table.npy")
    print("  - Policy: results/learned_policy.json")
    print("  - Results: results/training_results.json")
    
    # =========================================================================
    # PART 4: Policy Extraction and Visualization (Part D)
    # =========================================================================
    print_header("PART 4: LEARNED POLICY EXTRACTION (Part D)")
    
    policy = agent.get_policy()
    env.render_policy(policy)
    
    # Print policy details
    action_symbols = {0: 'Left', 1: 'Down', 2: 'Right', 3: 'Up'}
    print("Policy Summary:")
    print(f"  Total States: {len(policy)}")
    
    action_counts = {0: 0, 1: 0, 2: 0, 3: 0}
    for state, action in policy.items():
        action_counts[action] += 1
    
    print("  Actions Distribution:")
    for action, count in action_counts.items():
        print(f"    {action_symbols[action]}: {count} states")
    
    # =========================================================================
    # PART 5: Evaluation (Part E)
    # =========================================================================
    print_header("PART 5: AGENT EVALUATION (Part E)")
    
    # Evaluate on 100 episodes (as required by assignment)
    evaluator = EvaluationManager(env, agent)
    eval_stats = evaluator.evaluate(num_episodes=100, verbose=True)
    
    # Print detailed evaluation report
    evaluator.print_evaluation_report()
    
    # Show sample paths
    print("\nSample Successful Paths:")
    evaluator.show_sample_paths(num_samples=3)
    
    # Analyze failures
    evaluator.analyze_failures()
    
    # =========================================================================
    # SUMMARY
    # =========================================================================
    print_header("SUMMARY & KEY RESULTS")
    
    training_stats = trainer._compute_statistics()
    
    print("Training Performance:")
    print(f"  Total Training Episodes: {training_stats['total_episodes']}")
    print(f"  Training Success Rate: {training_stats['overall_success_rate']:.2f}%")
    print(f"  Last 100 Episodes Success Rate: {training_stats['last_100_success_rate']:.2f}%")
    
    print(f"\nEvaluation Performance (100 episodes):")
    print(f"  Success Rate: {eval_stats['success_rate_percent']:.2f}%")
    print(f"  Successful Episodes: {eval_stats['num_successes']}")
    print(f"  Failed Episodes: {eval_stats['num_failures']}")
    print(f"  Average Reward: {eval_stats['average_reward']:.4f}")
    print(f"  Average Episode Length: {eval_stats['average_episode_length']:.2f} steps")
    
    print(f"\nHyperparameters Used:")
    hp = agent.get_hyperparameters()
    print(f"  Learning Rate (α): {hp['alpha']}")
    print(f"  Discount Factor (γ): {hp['gamma']}")
    print(f"  Initial Epsilon: {hp['epsilon_initial']}")
    print(f"  Epsilon Decay: {hp['epsilon_decay']}")
    print(f"  Epsilon Minimum: {hp['epsilon_min']}")
    
    print("\n" + "=" * 80)
    print("Pipeline completed successfully! All results saved to results/ directory.")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
