"""
Deep Q-Network (DQN) Agent for Lunar Lander
CS461 Final Project - Part 2

Implements DQN algorithm with:
- Q-network for action-value approximation
- Target network (optional but recommended)
- Epsilon-greedy exploration
- Experience replay
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from replay_buffer import ReplayBuffer


class QNetwork(nn.Module):
    """
    Q-Network: Approximates Q(state, action) for all actions.

    Architecture:
    - Input: State vector (8 dimensions for Lunar Lander)
    - Hidden layers: Fully connected with ReLU
    - Output: Q-values for each action (4 actions for Lunar Lander)
    """

    def __init__(self, state_dim=8, action_dim=4, hidden_dims=[128, 128]):
        """
        Initialize Q-Network.

        Args:
            state_dim: Dimension of state space
            action_dim: Number of actions
            hidden_dims: List of hidden layer sizes
        """
        super(QNetwork, self).__init__()

        layers = []
        prev_dim = state_dim

        # Build hidden layers
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim

        # Output layer (Q-values for each action)
        layers.append(nn.Linear(prev_dim, action_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, state):
        """
        Forward pass.

        Args:
            state: State tensor [batch_size, state_dim]

        Returns:
            q_values: Q-values for all actions [batch_size, action_dim]
        """
        return self.network(state)


class DQNAgent:
    """
    DQN Agent for Lunar Lander.

    Features:
    - Q-network and target network
    - Epsilon-greedy exploration
    - Experience replay
    - Soft target network updates
    """

    def __init__(self, state_dim=8, action_dim=4, hidden_dims=[128, 128],
                 lr=0.001, gamma=0.99, epsilon_start=1.0, epsilon_end=0.01,
                 epsilon_decay=0.995, buffer_capacity=50000, batch_size=64,
                 use_target_network=True, target_update_freq=10, device=None):
        """
        Initialize DQN agent.

        Args:
            state_dim: Dimension of state space
            action_dim: Number of actions
            hidden_dims: Hidden layer sizes
            lr: Learning rate
            gamma: Discount factor
            epsilon_start: Initial exploration rate
            epsilon_end: Minimum exploration rate
            epsilon_decay: Epsilon decay rate per episode
            buffer_capacity: Replay buffer capacity
            batch_size: Mini-batch size for training
            use_target_network: Whether to use target network
            target_update_freq: Frequency (in episodes) to update target network
            device: Device to use (None = auto-detect)
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.use_target_network = use_target_network
        self.target_update_freq = target_update_freq

        # Device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device

        # Q-network
        self.q_network = QNetwork(state_dim, action_dim, hidden_dims).to(self.device)

        # Target network (copy of Q-network)
        if use_target_network:
            self.target_network = QNetwork(state_dim, action_dim, hidden_dims).to(self.device)
            self.target_network.load_state_dict(self.q_network.state_dict())
            self.target_network.eval()  # Target network is always in eval mode

        # Optimizer
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)

        # Replay buffer
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity)

        # Training stats
        self.training_step = 0
        self.episode_count = 0

    def select_action(self, state, evaluation=False):
        """
        Select action using epsilon-greedy policy.

        Args:
            state: Current state (numpy array)
            evaluation: If True, use greedy policy (no exploration)

        Returns:
            action: Selected action (int)
        """
        # Epsilon-greedy
        if not evaluation and np.random.rand() < self.epsilon:
            # Random action (exploration)
            return np.random.randint(self.action_dim)
        else:
            # Greedy action (exploitation)
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.q_network(state_tensor)
                action = q_values.argmax(dim=1).item()
            return action

    def store_transition(self, state, action, reward, next_state, done):
        """Store transition in replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train_step(self):
        """
        Perform one training step (sample batch and update Q-network).

        Returns:
            loss: TD loss value (None if buffer not ready)
        """
        # Check if buffer has enough samples
        if not self.replay_buffer.is_ready(self.batch_size):
            return None

        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample_arrays(self.batch_size)

        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # Compute current Q-values
        current_q_values = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        # Compute target Q-values
        with torch.no_grad():
            if self.use_target_network:
                # Use target network for stability
                next_q_values = self.target_network(next_states).max(1)[0]
            else:
                # Use Q-network directly
                next_q_values = self.q_network(next_states).max(1)[0]

            target_q_values = rewards + (1 - dones) * self.gamma * next_q_values

        # Compute loss (MSE between current and target Q-values)
        loss = nn.MSELoss()(current_q_values, target_q_values)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()

        # Gradient clipping for stability
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=10.0)

        self.optimizer.step()

        self.training_step += 1

        return loss.item()

    def update_epsilon(self):
        """Decay epsilon after each episode."""
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self.episode_count += 1

    def update_target_network(self):
        """Update target network with Q-network weights."""
        if self.use_target_network:
            self.target_network.load_state_dict(self.q_network.state_dict())

    def should_update_target(self):
        """Check if it's time to update target network."""
        return self.use_target_network and (self.episode_count % self.target_update_freq == 0)

    def save(self, filepath):
        """Save agent state."""
        state = {
            'q_network': self.q_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'training_step': self.training_step,
            'episode_count': self.episode_count
        }
        if self.use_target_network:
            state['target_network'] = self.target_network.state_dict()

        torch.save(state, filepath)

    def load(self, filepath):
        """Load agent state."""
        state = torch.load(filepath, map_location=self.device)
        self.q_network.load_state_dict(state['q_network'])
        self.optimizer.load_state_dict(state['optimizer'])
        self.epsilon = state['epsilon']
        self.training_step = state['training_step']
        self.episode_count = state['episode_count']

        if self.use_target_network and 'target_network' in state:
            self.target_network.load_state_dict(state['target_network'])


if __name__ == "__main__":
    # Test the DQN agent
    print("Testing DQN Agent...")

    agent = DQNAgent(
        state_dim=8,
        action_dim=4,
        hidden_dims=[128, 128],
        lr=0.001
    )

    print(f"Device: {agent.device}")
    print(f"Q-Network:\n{agent.q_network}")
    print(f"\nTotal parameters: {sum(p.numel() for p in agent.q_network.parameters()):,}")

    # Test action selection
    state = np.random.rand(8)
    action = agent.select_action(state)
    print(f"\nTest state: {state}")
    print(f"Selected action: {action}")

    # Test training step
    for _ in range(100):
        state = np.random.rand(8)
        action = np.random.randint(4)
        reward = np.random.randn()
        next_state = np.random.rand(8)
        done = False
        agent.store_transition(state, action, reward, next_state, done)

    loss = agent.train_step()
    print(f"\nTraining loss: {loss:.4f}")

    print("\nDQN agent working correctly!")
