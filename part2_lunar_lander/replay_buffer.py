"""
Experience Replay Buffer for DQN
CS461 Final Project - Part 2

Stores transitions (state, action, reward, next_state, done) for training.
"""

import numpy as np
import random
from collections import deque, namedtuple


# Transition tuple
Transition = namedtuple('Transition', ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    """
    Fixed-size buffer to store experience tuples.
    Enables experience replay for DQN training.
    """

    def __init__(self, capacity=50000):
        """
        Initialize replay buffer.

        Args:
            capacity: Maximum number of transitions to store
        """
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """
        Add a transition to the buffer.

        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state
            done: Whether episode terminated
        """
        transition = Transition(state, action, reward, next_state, done)
        self.buffer.append(transition)

    def sample(self, batch_size):
        """
        Sample a batch of transitions randomly.

        Args:
            batch_size: Number of transitions to sample

        Returns:
            batch: List of Transition tuples
        """
        return random.sample(self.buffer, batch_size)

    def sample_arrays(self, batch_size):
        """
        Sample a batch and return as numpy arrays.

        Args:
            batch_size: Number of transitions to sample

        Returns:
            states: numpy array of states
            actions: numpy array of actions
            rewards: numpy array of rewards
            next_states: numpy array of next states
            dones: numpy array of done flags
        """
        batch = self.sample(batch_size)

        states = np.array([t.state for t in batch])
        actions = np.array([t.action for t in batch])
        rewards = np.array([t.reward for t in batch])
        next_states = np.array([t.next_state for t in batch])
        dones = np.array([t.done for t in batch], dtype=np.float32)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        """Return current size of buffer."""
        return len(self.buffer)

    def is_ready(self, batch_size):
        """Check if buffer has enough samples for training."""
        return len(self.buffer) >= batch_size

    def clear(self):
        """Clear the buffer."""
        self.buffer.clear()


if __name__ == "__main__":
    # Test the replay buffer
    buffer = ReplayBuffer(capacity=1000)

    print("Testing Replay Buffer...")

    # Add some dummy transitions
    for i in range(100):
        state = np.random.rand(8)
        action = np.random.randint(0, 4)
        reward = np.random.randn()
        next_state = np.random.rand(8)
        done = (i % 10 == 0)

        buffer.push(state, action, reward, next_state, done)

    print(f"Buffer size: {len(buffer)}")
    print(f"Ready for batch_size=32: {buffer.is_ready(32)}")

    # Sample a batch
    states, actions, rewards, next_states, dones = buffer.sample_arrays(32)

    print(f"\nSampled batch:")
    print(f"  States shape: {states.shape}")
    print(f"  Actions shape: {actions.shape}")
    print(f"  Rewards shape: {rewards.shape}")
    print(f"  Next states shape: {next_states.shape}")
    print(f"  Dones shape: {dones.shape}")

    print("\nReplay buffer working correctly!")
