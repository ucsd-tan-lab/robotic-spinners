import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ============================================================
# Actor Network
# ============================================================

class SimplifiedActor(nn.Module):
    """
    Decentralized actor.
    Maps local observation -> action (d_omega in [-1, 1]).
    """

    def __init__(self, obs_dim=7, hidden_dim=64):
        super(SimplifiedActor, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Tanh()   # action range [-1, 1]
        )

    def forward(self, observation):
        return self.network(observation)


# ============================================================
# Critic Network
# ============================================================

class SimplifiedCritic(nn.Module):
    """
    Decentralized critic (per-agent).
    Takes observation + action and predicts Q-value.
    """

    def __init__(self, obs_dim=7, action_dim=1, hidden_dim=64):
        super(SimplifiedCritic, self).__init__()

        self.network = nn.Sequential(
            nn.Linear(obs_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, observation, action):
        x = torch.cat([observation, action], dim=-1)
        return self.network(x)


# ============================================================
# Agent (DDPG-style)
# ============================================================

class SimplifiedAgent:
    """
    Decentralized actor + Decentralized critic agent.
    """

    def __init__(self,
                 obs_dim=7,
                 hidden_dim=16,
                 device='cpu',
                 seed=None):

        self.device = device
        self.obs_dim = obs_dim
        self.rng = np.random.default_rng(seed)

        # Networks
        self.actor = SimplifiedActor(obs_dim, hidden_dim).to(device)
        self.critic = SimplifiedCritic(obs_dim, 1, hidden_dim).to(device)

        self.target_actor = SimplifiedActor(obs_dim, hidden_dim).to(device)
        self.target_critic = SimplifiedCritic(obs_dim, 1, hidden_dim).to(device)

        # Initialize targets
        self.target_actor.load_state_dict(self.actor.state_dict())
        self.target_critic.load_state_dict(self.critic.state_dict())

        # Optimizers
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=5e-3)           #lr learning rates 5e-3
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=5e-3)

        # Replay buffer
        self.replay_buffer = []
        self.batch_size = 64
        self.buffer_limit = 1_000_000

        # RL hyperparameters
        self.gamma = 0.98
        self.tau = 1e-3 

    # --------------------------------------------------------
    # Action Selection
    # --------------------------------------------------------

    def select_action(self, observation, add_noise=False, noise_scale=0.1):

        self.actor.eval()

        if isinstance(observation, np.ndarray):
            observation = torch.FloatTensor(observation)

        if len(observation.shape) == 1:
            observation = observation.unsqueeze(0)

        observation = observation.to(self.device)

        with torch.no_grad():
            action = self.actor(observation)

        action = action.cpu().numpy()[0, 0]

        if add_noise:
            noise = self.rng.normal(0, noise_scale)
            action = np.clip(action + noise, -1.0, 1.0)

        return action

    # --------------------------------------------------------
    # Replay Buffer
    # --------------------------------------------------------

    def store_transition(self,
                         observation,
                         action,
                         reward,
                         next_observation,
                         done):

        self.replay_buffer.append({
            'obs': observation,
            'action': action,
            'reward': reward,
            'next_obs': next_observation,
            'done': done
        })

        if len(self.replay_buffer) > self.buffer_limit:
            self.replay_buffer.pop(0)

    # --------------------------------------------------------
    # Training Update (DDPG)
    # --------------------------------------------------------

    def update(self):

        if len(self.replay_buffer) < self.batch_size:
            return

        indices = self.rng.choice(len(self.replay_buffer), self.batch_size, replace=False)

        batch = [self.replay_buffer[i] for i in indices]

        observations = torch.FloatTensor(
            np.array([b['obs'] for b in batch])
        ).to(self.device)

        actions = torch.FloatTensor(
            np.array([b['action'] for b in batch])
        ).unsqueeze(-1).to(self.device)

        rewards = torch.FloatTensor(
            np.array([b['reward'] for b in batch])
        ).to(self.device)

        next_observations = torch.FloatTensor(
            np.array([b['next_obs'] for b in batch])
        ).to(self.device)

        dones = torch.BoolTensor(
            np.array([b['done'] for b in batch])
        ).to(self.device)

        # ------------------ Critic Update ------------------

        with torch.no_grad():
            next_actions = self.target_actor(next_observations)
            target_q = self.target_critic(next_observations, next_actions)
            target_q = rewards + self.gamma * target_q.squeeze() * (~dones)

        current_q = self.critic(observations, actions).squeeze()

        critic_loss = F.mse_loss(current_q, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()

        # ------------------ Actor Update ------------------

        predicted_actions = self.actor(observations)
        actor_loss = -self.critic(observations, predicted_actions).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_optimizer.step()

        # ------------------ Target Updates ------------------

        for target_param, param in zip(self.target_actor.parameters(),
                                       self.actor.parameters()):
            target_param.data.copy_(
                target_param.data * (1.0 - self.tau) +
                param.data * self.tau
            )

        for target_param, param in zip(self.target_critic.parameters(),
                                       self.critic.parameters()):
            target_param.data.copy_(
                target_param.data * (1.0 - self.tau) +
                param.data * self.tau
            )

    # --------------------------------------------------------
    # Save / Load
    # --------------------------------------------------------

    def save(self, filepath):
        torch.save({
            'actor_state_dict': self.actor.state_dict(),
            'critic_state_dict': self.critic.state_dict(),
            'target_actor_state_dict': self.target_actor.state_dict(),
            'target_critic_state_dict': self.target_critic.state_dict(),
        }, filepath)

    def load(self, filepath):
        try:
            checkpoint = torch.load(filepath, map_location=self.device)
            self.actor.load_state_dict(checkpoint['actor_state_dict'])
            self.critic.load_state_dict(checkpoint['critic_state_dict'])
            self.target_actor.load_state_dict(checkpoint['target_actor_state_dict'])
            self.target_critic.load_state_dict(checkpoint['target_critic_state_dict'])
        except:
            print('Issue loading model from the .pth file. Check that the observation dimensions are the same!')