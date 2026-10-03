import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ============================================================
# Shared Cross-Attention Encoder
# ============================================================

class NeighborhoodAttentionEncoder(nn.Module):
    """
    Encodes a variable-size neighborhood.

    Inputs:
        self_state : [B, self_dim]
        neighbors  : [B, N, neighbor_dim]

    Output:
        pooled feature vector
    """

    def __init__(self, self_dim=3, neighbor_dim=5, latent_dim=16):
        super().__init__()

        self.latent_dim = latent_dim

        # Neighbor feature extractor
        self.neighbor_encoder = nn.Sequential(
            nn.Linear(neighbor_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU()
        )

        self.self_encoder = nn.Sequential(
            nn.Linear(self_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU()
        )

        # Cross-attention projections
        self.query_net = nn.Linear(self_dim, latent_dim)
        self.key_net = nn.Linear(latent_dim, latent_dim)
        self.value_net = nn.Linear(latent_dim, latent_dim)

        self.scale = latent_dim ** -0.5

    def forward(self, self_state, neighbors, mask):
        """
        self_state : [B, self_dim]

        neighbors : [B, N, neighbor_dim]

        mask : [B, N]   Use this so that we can efficiently batch. Set a N_max number of neighbors and pad to that.
            True = valid neighbor
            False = padding.
        """

        self_features = self.self_encoder(self_state)
        neighbor_features = self.neighbor_encoder(neighbors)

        Q = self.query_net(self_state).unsqueeze(1)
        K = self.key_net(neighbor_features)
        V = self.value_net(neighbor_features)

        scores = torch.sum(Q * K, dim=-1) * self.scale
        scores = scores.masked_fill(~mask, -1e9)
        
        weights = F.softmax(scores, dim=1)

        attended = (V * weights.unsqueeze(-1) * mask.unsqueeze(-1).float())

        counts = mask.sum(dim=1, keepdim=True).float()
        safe_counts = counts.clamp(min=1.0)

        pooled_max = attended.max(dim=1).values
        pooled_mean = attended.sum(dim=1) / safe_counts

        isolated = (counts == 0)    # Treating bots that don't observe any neighbors

        pooled_max = pooled_max.masked_fill(isolated, 0.0)
        pooled_mean = pooled_mean.masked_fill(isolated, 0.0)

        Nmax = mask.size(1)
        combined = torch.cat(
            [
                pooled_max,
                pooled_mean,
                self_features,
                counts / Nmax   # Gives bots info on how dense their environment is
            ],
            dim=-1
        )

        return combined     # Combined has dimensions (3 * latent_dim) + 1

        


# ============================================================
# Actor Network
# ============================================================

class AttentionActor(nn.Module):

    def __init__(self, self_dim=3, neighbor_dim=5, latent_dim=16, hidden_dim=32):
        super().__init__()

        self.encoder = NeighborhoodAttentionEncoder(
            self_dim=self_dim,
            neighbor_dim=neighbor_dim,
            latent_dim=latent_dim
        )

        self.policy_head = nn.Sequential(
            nn.Linear((3 * latent_dim) + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
            nn.Tanh()
        )

    def forward(self, self_state, neighbors, mask):
        combined = self.encoder(
            self_state,
            neighbors,
            mask
        )

        return self.policy_head(combined)


# ============================================================
# Critic Network
# ============================================================

class AttentionCritic(nn.Module):

    def __init__( self, self_dim=3, neighbor_dim=5, latent_dim=16, hidden_dim=32):
        super().__init__()

        self.encoder = NeighborhoodAttentionEncoder(
            self_dim=self_dim + 1,      #critic also takes the proposed action as input
            neighbor_dim=neighbor_dim,
            latent_dim=latent_dim
        )

        self.value_head = nn.Sequential(
            nn.Linear((3 * latent_dim) + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward( self, self_state, neighbors, action, mask):
        query_state = torch.cat(
            [self_state, action],       #append action to the self_state of the bot
            dim=-1
        )


        combined = self.encoder(
            query_state,
            neighbors,
            mask
        )

        return self.value_head(combined)


# ============================================================
# Agent
# ============================================================

class AttentionAgent:

    def __init__( self, self_dim=3, neighbor_dim=5, latent_dim=16, hidden_dim=32, device='cpu', seed=None):

        self.device = device
        self.rng = np.random.default_rng(seed)

        # ---------------- Actor ----------------

        self.actor = AttentionActor(
            self_dim,
            neighbor_dim,
            latent_dim,
            hidden_dim
        ).to(device)

        self.target_actor = AttentionActor(
            self_dim,
            neighbor_dim,
            latent_dim,
            hidden_dim
        ).to(device)

        # ---------------- Critic ----------------

        self.critic = AttentionCritic(
            self_dim,
            neighbor_dim,
            latent_dim,
            hidden_dim
        ).to(device)

        self.target_critic = AttentionCritic(
            self_dim,
            neighbor_dim,
            latent_dim,
            hidden_dim
        ).to(device)

        self.target_actor.load_state_dict(self.actor.state_dict())

        self.target_critic.load_state_dict(self.critic.state_dict())

        # ---------------- Optimizers ----------------

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-4)           #tuning these is very important, can make the difference between totally failing and learning. lr = 1e-4 to 5e-4 are typical for actor and critic
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4)         #If actor outputs are saturated (always off or on), it might mean the actor is learning too quickly before the critic learns how to judge the actions

        # ---------------- Replay Buffer ----------------

        self.replay_buffer = []
        self.batch_size = 64
        self.buffer_limit = 50_000

        # ---------------- RL Hyperparameters ----------------

        self.gamma = 0.95      #ensure that gamma^(#ofsteps in a coherent swarm movement) hasn't decayed too close to zero. If its too close to one, swarm will little incentive to move.
        self.tau = 5e-3         #ensure that tau^(#ofupdates in a reasonable learning time) is not too close to zero or one. 1 episode is decent rule of thumb for "reasonable learning time"

    # ========================================================
    # Action Selection
    # ========================================================

    def select_action(self, self_state, neighbors, mask, add_noise=False, noise_scale=0.1, estQval=False):

        self.actor.eval()

        self_state = torch.FloatTensor(self_state).unsqueeze(0).to(self.device)
        neighbors = torch.FloatTensor(neighbors).unsqueeze(0).to(self.device)
        mask = torch.BoolTensor(mask).unsqueeze(0).to(self.device)

        with torch.no_grad():

            action = self.actor(
                self_state,
                neighbors,
                mask
            )

        action = action.cpu().numpy()[0, 0]

        if add_noise:
            noise = self.rng.normal(0, noise_scale)
            action = np.clip(action + noise, -1.0, 1.0)

        return action
    

    # ========================================================
    # Critic Value Estimation
    # ========================================================

    def estimate_Qvalue(self, self_state, neighbors, mask, action):

        self.critic.eval()

        self_state = torch.FloatTensor(self_state).unsqueeze(0).to(self.device)
        neighbors = torch.FloatTensor(neighbors).unsqueeze(0).to(self.device)
        mask = torch.BoolTensor(mask).unsqueeze(0).to(self.device)
        action = torch.tensor([[action]], dtype=torch.float32, device=self.device)

        with torch.no_grad():
            Qval = self.critic(
                self_state,
                neighbors,
                action,
                mask
            )

        return Qval.item() 



    # ========================================================
    # Replay Buffer
    # ========================================================

    def store_transition(
        self,
        self_state,
        neighbors,
        mask,
        action,
        reward,
        next_self_state,
        next_neighbors,
        next_mask,
        done
    ):

        self.replay_buffer.append({

            'self_state': self_state,
            'neighbors': neighbors,
            'mask': mask,

            'action': action,
            'reward': reward,

            'next_self_state': next_self_state,
            'next_neighbors': next_neighbors,
            'next_mask': next_mask,

            'done': done
        })

        if len(self.replay_buffer) > self.buffer_limit:
            self.rng.shuffle(self.replay_buffer)        #shuffle the replay buffer, because we want to randomly delete experiences
                                                        # this way old experiences slowly fade away, but can persist for a while
            del_num = int(0.1 * self.buffer_limit)           # prune 10% of experiences
            del self.replay_buffer[:del_num]

    
    def clear_buffer(self):
        self.replay_buffer = []           # completeley clear the buffer




    def _grad_norm(self, model):        #Computes gradient normsto check that they are in a healthy range ~(0.01-1.0)
        total_sq = 0.0
        for p in model.parameters():
            if p.grad is not None:
                total_sq += p.grad.detach().pow(2).sum().item()
        return total_sq ** 0.5
     


    # ========================================================
    # Update
    # ========================================================

    def update(self, only_critic=False):

        if len(self.replay_buffer) < self.batch_size:
            return

        indices = self.rng.choice(
            len(self.replay_buffer),
            self.batch_size,
            replace=False
        )

        batch = [
            self.replay_buffer[i]
            for i in indices
        ]

        self_state = torch.FloatTensor(
            np.array([b['self_state'] for b in batch])
        ).to(self.device)

        neighbors = torch.FloatTensor(
            np.array([b['neighbors'] for b in batch])
        ).to(self.device)

        mask = torch.BoolTensor(
            np.array([b['mask'] for b in batch])
        ).to(self.device)

        actions = torch.FloatTensor(
            np.array([b['action'] for b in batch])
        ).unsqueeze(-1).to(self.device)

        rewards = torch.FloatTensor(
            np.array([b['reward'] for b in batch])
        ).to(self.device)

        next_self_state = torch.FloatTensor(
            np.array([b['next_self_state'] for b in batch])
        ).to(self.device)

        next_neighbors = torch.FloatTensor(
            np.array([b['next_neighbors'] for b in batch])
        ).to(self.device)

        next_mask = torch.BoolTensor(
            np.array([b['next_mask'] for b in batch])
        ).to(self.device)

        dones = torch.BoolTensor(
            np.array([b['done'] for b in batch])
        ).to(self.device)

        # ----------------------------------------------------
        # Critic Update
        # ----------------------------------------------------

        with torch.no_grad():

            next_actions = self.target_actor(
                next_self_state,
                next_neighbors,
                next_mask
            )

            target_q = self.target_critic(
                next_self_state,
                next_neighbors,
                next_actions,
                next_mask
            )

            target_q = rewards + (
                self.gamma
                * target_q.squeeze()
                * (~dones)
            )

        current_q = self.critic(
            self_state,
            neighbors,
            actions,
            mask
        ).squeeze()

        critic_loss = F.mse_loss(
            current_q,
            target_q
        )

        self.critic_optimizer.zero_grad()
        critic_loss.backward()

        critic_grad_norm = self._grad_norm(self.critic)

        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
        self.critic_optimizer.step()

        # ----------------------------------------------------
        # Actor Update
        # ----------------------------------------------------
        if(not only_critic):
            predicted_actions = self.actor(
                self_state,
                neighbors,
                mask
            )

            actor_loss = -self.critic(
                self_state,
                neighbors,
                predicted_actions,
                mask
            ).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()

            actor_grad_norm = self._grad_norm(self.actor)

            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
            self.actor_optimizer.step()

        # ----------------------------------------------------
        # Soft Updates
        # ----------------------------------------------------
        if(not only_critic):
            for target_param, param in zip(
                self.target_actor.parameters(),
                self.actor.parameters()
            ):
                target_param.data.copy_(
                    target_param.data * (1.0 - self.tau)
                    + param.data * self.tau
                )

        for target_param, param in zip(
            self.target_critic.parameters(),
            self.critic.parameters()
        ):
            target_param.data.copy_(
                target_param.data * (1.0 - self.tau)
                + param.data * self.tau
            )

        
        if(only_critic):
            return
        else:
            return (
                critic_loss.item(),
                actor_loss.item(),
                critic_grad_norm,
                actor_grad_norm,
            )

                   
            
        
 
    # ========================================================
    # Save / Load
    # ========================================================

    def save(self, filepath):

        torch.save({

            'actor_state_dict':
                self.actor.state_dict(),

            'critic_state_dict':
                self.critic.state_dict(),

            'target_actor_state_dict':
                self.target_actor.state_dict(),

            'target_critic_state_dict':
                self.target_critic.state_dict(),

            'actor_optimizer':
                self.actor_optimizer.state_dict(),

            'critic_optimizer':
                self.critic_optimizer.state_dict(),

            'replay_buffer':
                self.replay_buffer

        }, filepath)

    def load(self, filepath):

        try:

            checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)

            self.actor.load_state_dict(checkpoint['actor_state_dict'])
            self.critic.load_state_dict(checkpoint['critic_state_dict'])
            self.target_actor.load_state_dict(checkpoint['target_actor_state_dict'])
            self.target_critic.load_state_dict(checkpoint['target_critic_state_dict'])

            self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
            self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])

            self.replay_buffer = checkpoint.get(
                'replay_buffer',
                []
            )

        except Exception as e:

            print(
                "Issue loading model:",
                e
            )



#debugging

# def main():
#     N_SAMPLES = 500
#     NMAX = 8

#     self_states = []
#     neighbors_all = []
#     masks_all = []

#     actions = []
#     q_values = []

#     rng = np.random.default_rng(0)

#     for _ in range(N_SAMPLES):

#         self_state = rng.normal(size=3)

#         n_neighbors = rng.integers(1, NMAX + 1)

#         neighbors = np.zeros((NMAX, 5), dtype=np.float32)
#         mask = np.zeros(NMAX, dtype=bool)

#         nbr_data = rng.normal(size=(n_neighbors, 5))

#         neighbors[:n_neighbors] = nbr_data
#         mask[:n_neighbors] = True

#         mean0 = nbr_data[:, 0].mean()
#         mean1 = nbr_data[:, 1].mean()

#         action_target = np.tanh(
#             self_state[0]
#             + 0.3 * mean0
#             - 0.2 * mean1
#         )

#         q_target = (
#             action_target
#             + 0.5 * self_state[1]
#         )

#         self_states.append(self_state)
#         neighbors_all.append(neighbors)
#         masks_all.append(mask)

#         actions.append(action_target)
#         q_values.append(q_target)

#     self_states = np.asarray(self_states, dtype=np.float32)
#     neighbors_all = np.asarray(neighbors_all, dtype=np.float32)
#     masks_all = np.asarray(masks_all)

#     actions = np.asarray(actions, dtype=np.float32)
#     q_values = np.asarray(q_values, dtype=np.float32)

#     actor = AttentionActor(
#         self_dim=3,
#         neighbor_dim=5,
#         latent_dim=32,
#         hidden_dim=32
#     )

#     critic = AttentionCritic(
#         self_dim=3,
#         neighbor_dim=5,
#         latent_dim=32,
#         hidden_dim=32
#     )

#     actor_optimizer = torch.optim.Adam(
#         actor.parameters(),
#         lr=1e-3
#     )

#     critic_optimizer = torch.optim.Adam(
#         critic.parameters(),
#         lr=1e-3
#     )

#     self_states_t = torch.tensor(self_states)
#     neighbors_t = torch.tensor(neighbors_all)
#     masks_t = torch.tensor(masks_all)

#     actions_t = torch.tensor(actions).unsqueeze(-1)
#     q_values_t = torch.tensor(q_values).unsqueeze(-1)





#     batch_size = 64

#     for epoch in range(10):

#         perm = torch.randperm(N_SAMPLES)

#         actor_loss_sum = 0.0
#         critic_loss_sum = 0.0

#         n_batches = 0

#         for start in range(0, N_SAMPLES, batch_size):

#             idx = perm[start:start+batch_size]

#             self_batch = self_states_t[idx]
#             nbr_batch = neighbors_t[idx]
#             mask_batch = masks_t[idx]

#             action_batch = actions_t[idx]
#             q_batch = q_values_t[idx]

#             # -----------------------------
#             # Actor
#             # -----------------------------

#             predicted_action = actor(
#                 self_batch,
#                 nbr_batch,
#                 mask_batch
#             )

#             actor_loss = F.mse_loss(
#                 predicted_action,
#                 action_batch
#             )

#             actor_optimizer.zero_grad()
#             actor_loss.backward()
#             actor_optimizer.step()

#             # -----------------------------
#             # Critic
#             # -----------------------------

#             predicted_q = critic(
#                 self_batch,
#                 nbr_batch,
#                 action_batch,
#                 mask_batch
#             )

#             critic_loss = F.mse_loss(
#                 predicted_q,
#                 q_batch
#             )

#             critic_optimizer.zero_grad()
#             critic_loss.backward()
#             critic_optimizer.step()

#             actor_loss_sum += actor_loss.item()
#             critic_loss_sum += critic_loss.item()

#             n_batches += 1

#         print(
#             f"Epoch {epoch+1} | "
#             f"Actor Loss: {actor_loss_sum/n_batches:.6f} | "
#             f"Critic Loss: {critic_loss_sum/n_batches:.6f}"
#         )

# if __name__ == "__main__":
#     main()