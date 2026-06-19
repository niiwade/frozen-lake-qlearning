"""
FrozenLakeEnv: Custom Grid-World Environment Implementation
Part A - Environment Implementation for DSCD 614 Assignment 1

This module implements a custom Frozen Lake environment from first principles.
The environment consists of an 8x8 grid with states: S (start), F (frozen/safe),
H (hole - terminal), and G (goal - terminal).
"""

import numpy as np
from typing import Tuple, Optional


class FrozenLakeEnv:
    """
    Custom Frozen Lake Environment Implementation
    
    A grid-world environment where an agent navigates from start to goal
    while avoiding holes. The agent can take 4 actions: left, down, right, up.
    
    Attributes:
        grid_size (int): Size of the grid (8x8)
        map_layout (str): String representation of the map
        start_pos (tuple): Starting position (row, col)
        goal_pos (tuple): Goal position (row, col)
        holes (set): Set of hole positions
        current_state (tuple): Current agent position (row, col)
        state_to_index (dict): Mapping from (row, col) to state index
        index_to_state (dict): Mapping from state index to (row, col)
    """
    
    # Action space: 0=Left, 1=Down, 2=Right, 3=Up
    ACTIONS = {
        0: (0, -1),   # Left
        1: (1, 0),    # Down
        2: (0, 1),    # Right
        3: (-1, 0)    # Up
    }
    
    ACTION_SYMBOLS = {
        0: '←',
        1: '↓',
        2: '→',
        3: '↑'
    }
    
    def __init__(self):
        """Initialize the Frozen Lake environment with the standard 8x8 map."""
        self.grid_size = 8
        
        # Standard Frozen Lake map from assignment
        self.map_layout = [
            "SFFFFFFF",
            "FFFFFFFF",
            "FFFHFFFF",
            "FFFHFFFF",
            "FFFHFFFF",
            "FHHFFFHF",
            "FHFFHFHF",
            "FFFHFFFG"
        ]
        
        # Parse the map
        self.start_pos = None
        self.goal_pos = None
        self.holes = set()
        
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                cell = self.map_layout[row][col]
                if cell == 'S':
                    self.start_pos = (row, col)
                elif cell == 'G':
                    self.goal_pos = (row, col)
                elif cell == 'H':
                    self.holes.add((row, col))
        
        # Create state mapping (state index 0-63)
        self.state_to_index = {}
        self.index_to_state = {}
        state_idx = 0
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                self.state_to_index[(row, col)] = state_idx
                self.index_to_state[state_idx] = (row, col)
                state_idx += 1
        
        self.num_states = state_idx
        self.num_actions = 4
        
        # Initialize current state
        self.current_state = self.start_pos
        self.steps_taken = 0
        self.episode_reward = 0.0
    
    def reset(self) -> int:
        """
        Reset the environment to the initial state.
        
        Returns:
            int: Initial state as index (0-63)
        """
        self.current_state = self.start_pos
        self.steps_taken = 0
        self.episode_reward = 0.0
        return self.state_to_index[self.current_state]
    
    def step(self, action: int) -> Tuple[int, float, bool]:
        """
        Execute one step in the environment.
        
        Args:
            action (int): Action to take (0=Left, 1=Down, 2=Right, 3=Up)
        
        Returns:
            tuple: (next_state_index, reward, done)
                - next_state_index: New state as index
                - reward: Reward for this transition
                - done: Whether episode is terminal
        """
        if not 0 <= action < 4:
            raise ValueError(f"Invalid action: {action}. Must be 0-3.")
        
        if self.is_terminal():
            raise RuntimeError("Episode is already done. Call reset() to start a new episode.")
        
        # Calculate next position
        row, col = self.current_state
        delta_row, delta_col = self.ACTIONS[action]
        next_row = row + delta_row
        next_col = col + delta_col
        
        # Enforce boundary constraints
        next_row = max(0, min(next_row, self.grid_size - 1))
        next_col = max(0, min(next_col, self.grid_size - 1))
        
        next_state = (next_row, next_col)
        
        # Determine reward and terminal state
        reward = 0.0
        done = False
        
        if next_state == self.goal_pos:
            reward = 1.0  # Reward for reaching goal
            done = True
        elif next_state in self.holes:
            reward = 0.0  # No reward for falling in hole
            done = True
        else:
            reward = 0.0  # Small penalty for each step (encourages shorter paths)
        
        # Update state
        self.current_state = next_state
        self.steps_taken += 1
        self.episode_reward += reward
        
        return self.state_to_index[next_state], reward, done
    
    def get_state(self) -> int:
        """
        Get the current state as an index.
        
        Returns:
            int: Current state index (0-63)
        """
        return self.state_to_index[self.current_state]
    
    def get_state_coords(self) -> Tuple[int, int]:
        """
        Get the current state as grid coordinates.
        
        Returns:
            tuple: (row, col)
        """
        return self.current_state
    
    def is_terminal(self) -> bool:
        """
        Check if the current state is terminal (goal or hole).
        
        Returns:
            bool: True if at goal or hole, False otherwise
        """
        return (self.current_state == self.goal_pos or 
                self.current_state in self.holes)
    
    def render(self, policy: Optional[dict] = None) -> None:
        """
        Render the current state of the environment.
        
        Args:
            policy (dict, optional): Policy to display (state_idx -> action)
        """
        print("\n" + "=" * 20)
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                if (row, col) == self.current_state:
                    print("◎", end=" ")  # Agent position
                elif (row, col) == self.goal_pos:
                    print("G", end=" ")
                elif (row, col) in self.holes:
                    print("H", end=" ")
                elif (row, col) == self.start_pos:
                    print("S", end=" ")
                else:
                    print("·", end=" ")
            print()
        print("=" * 20)
    
    def render_policy(self, policy: dict) -> None:
        """
        Render the policy in grid form.
        
        Args:
            policy (dict): Mapping from state index to action
        """
        print("\nLearned Policy:")
        print("=" * 20)
        for row in range(self.grid_size):
            for col in range(self.grid_size):
                state = (row, col)
                state_idx = self.state_to_index[state]
                
                if state == self.goal_pos:
                    print("G", end=" ")
                elif state in self.holes:
                    print("H", end=" ")
                elif state_idx in policy:
                    action = policy[state_idx]
                    print(self.ACTION_SYMBOLS[action], end=" ")
                else:
                    print("?", end=" ")
            print()
        print("=" * 20 + "\n")
    
    def get_info(self) -> dict:
        """
        Get information about the environment.
        
        Returns:
            dict: Environment metadata
        """
        return {
            "num_states": self.num_states,
            "num_actions": self.num_actions,
            "grid_size": self.grid_size,
            "start_pos": self.start_pos,
            "goal_pos": self.goal_pos,
            "num_holes": len(self.holes),
            "current_state": self.current_state,
            "steps_taken": self.steps_taken,
            "is_terminal": self.is_terminal()
        }
