"""
Q-Learning Agent Implementation
Part B - Q-Learning Agent for DSCD 614 Assignment 1

This module implements a Q-Learning agent from first principles using the
standard Q-Learning update rule with epsilon-greedy exploration.
"""

import numpy as np
from typing import Tuple, Optional
import json


class QLearningAgent:
    """
    Q-Learning Agent Implementation
    
    A reinforcement learning agent that learns an optimal policy using the Q-Learning
    algorithm. The agent maintains a Q-table (state-action value function) and updates
    it based on experience using the Bellman equation.
    
    The Q-Learning update rule:
        Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') − Q(s,a)]
    
    Attributes:
        num_states (int): Number of states in the environment
        num_actions (int): Number of actions in the environment
        q_table (np.ndarray): Q-table of shape (num_states, num_actions)
        alpha (float): Learning rate (0-1)
        gamma (float): Discount factor (0-1)
        epsilon (float): Exploration rate (0-1)
        epsilon_decay (float): Decay rate for epsilon
        epsilon_min (float): Minimum epsilon value
    """
    
    def __init__(
        self,
        num_states: int,
        num_actions: int,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_decay: float = 0.995,
        epsilon_min: float = 0.01
    ):
        """
        Initialize the Q-Learning agent.
        
        Args:
            num_states (int): Number of states
            num_actions (int): Number of actions
            alpha (float): Learning rate (default 0.1)
            gamma (float): Discount factor (default 0.99)
            epsilon (float): Initial exploration rate (default 1.0)
            epsilon_decay (float): Epsilon decay per episode (default 0.995)
            epsilon_min (float): Minimum epsilon (default 0.01)
        """
        self.num_states = num_states
        self.num_actions = num_actions
        
        # Hyperparameters
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_initial = epsilon
        self.epsilon_decay = epsilon_decay
        self.epsilon_min = epsilon_min
        
        # Q-table initialization
        # Initialize with small random values to break symmetry
        # Random initialization encourages exploration initially
        self.q_table = np.random.normal(0, 0.01, (num_states, num_actions))
        
        # Training statistics
        self.training_episodes = 0
    
    def select_action(self, state: int, training: bool = True) -> int:
        """
        Select an action using epsilon-greedy strategy.
        
        During training: With probability epsilon, select a random action (explore).
        With probability 1-epsilon, select the best action from Q-table (exploit).
        
        During evaluation: Always select the best action (exploitation only).
        
        Args:
            state (int): Current state
            training (bool): Whether in training mode (default True)
        
        Returns:
            int: Selected action
        """
        if training and np.random.random() < self.epsilon:
            # Exploration: random action
            return np.random.randint(0, self.num_actions)
        else:
            # Exploitation: best action from Q-table
            return np.argmax(self.q_table[state])
    
    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        done: bool
    ) -> float:
        """
        Update the Q-table using the Q-Learning update rule.
        
        Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') − Q(s,a)]
        
        Args:
            state (int): Current state
            action (int): Action taken
            reward (float): Reward received
            next_state (int): Next state
            done (bool): Whether the episode is terminal
        
        Returns:
            float: TD error (magnitude of update)
        """
        # Current Q-value
        old_q = self.q_table[state, action]
        
        # Best Q-value for next state (0 if terminal state)
        max_next_q = 0.0 if done else np.max(self.q_table[next_state])
        
        # Q-Learning update rule
        td_target = reward + self.gamma * max_next_q
        td_error = td_target - old_q
        new_q = old_q + self.alpha * td_error
        
        self.q_table[state, action] = new_q
        
        return abs(td_error)
    
    def decay_epsilon(self) -> None:
        """
        Decay the exploration rate (epsilon) after each episode.
        
        Implements exponential decay: epsilon = max(epsilon_min, epsilon * epsilon_decay)
        """
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
    
    def get_policy(self) -> dict:
        """
        Extract the learned policy from the Q-table.
        
        For each state, select the action with the highest Q-value.
        
        Returns:
            dict: Mapping from state index to action
        """
        policy = {}
        for state in range(self.num_states):
            policy[state] = np.argmax(self.q_table[state])
        return policy
    
    def get_state_value(self, state: int) -> float:
        """
        Get the value of a state (maximum Q-value across all actions).
        
        Args:
            state (int): State index
        
        Returns:
            float: Maximum Q-value for the state
        """
        return np.max(self.q_table[state])
    
    def reset_epsilon(self) -> None:
        """Reset epsilon to its initial value."""
        self.epsilon = self.epsilon_initial
    
    def get_hyperparameters(self) -> dict:
        """
        Get the current hyperparameters.
        
        Returns:
            dict: Hyperparameter values
        """
        return {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_initial": self.epsilon_initial,
            "epsilon_decay": self.epsilon_decay,
            "epsilon_min": self.epsilon_min,
            "training_episodes": self.training_episodes
        }
    
    def save_q_table(self, filepath: str) -> None:
        """
        Save the Q-table to a file.
        
        Args:
            filepath (str): Path to save the Q-table
        """
        np.save(filepath, self.q_table)
        print(f"Q-table saved to {filepath}")
    
    def load_q_table(self, filepath: str) -> None:
        """
        Load a Q-table from a file.
        
        Args:
            filepath (str): Path to load the Q-table from
        """
        self.q_table = np.load(filepath)
        print(f"Q-table loaded from {filepath}")
    
    def save_policy(self, filepath: str) -> None:
        """
        Save the learned policy to a JSON file.
        
        Args:
            filepath (str): Path to save the policy
        """
        policy = self.get_policy()
        policy_json = {str(k): int(v) for k, v in policy.items()}
        with open(filepath, 'w') as f:
            json.dump(policy_json, f, indent=2)
        print(f"Policy saved to {filepath}")
    
    def load_policy(self, filepath: str) -> dict:
        """
        Load a policy from a JSON file.
        
        Args:
            filepath (str): Path to load the policy from
        
        Returns:
            dict: Loaded policy
        """
        with open(filepath, 'r') as f:
            policy_json = json.load(f)
        policy = {int(k): int(v) for k, v in policy_json.items()}
        print(f"Policy loaded from {filepath}")
        return policy
    
    def __repr__(self) -> str:
        """String representation of the agent."""
        return (
            f"QLearningAgent(\n"
            f"  states={self.num_states}, actions={self.num_actions},\n"
            f"  α={self.alpha}, γ={self.gamma}, ε={self.epsilon:.4f}\n"
            f")"
        )
