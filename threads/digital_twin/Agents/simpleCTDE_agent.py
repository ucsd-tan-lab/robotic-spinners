import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ============================================================
# Shared Cross-Attention Encoder
# ============================================================

class NeighborhoodAttentionEncoder(nn.Module):
    """
    Encodes a variable-size neighborhood. It takes the set of observations from every robot in the swarm, attends to them with a self_state
    (a swarmwide state vector like COM) and then pools to satisfy permutation invariance and different numbers of bots.

    Inputs:
        self_state : [B, self_dim]
        neighbors  : [B, N, neighbor_dim]

    Output:
        pooled feature vector
    """

    def __init__(self, self_dim, neighbor_dim, latent_dim):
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

        self.query_net = nn.Linear(latent_dim, latent_dim)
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

        Q = self.query_net(self_features).unsqueeze(1)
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

        combined = torch.cat(
            [
                pooled_max,
                pooled_mean,
            ],
            dim=-1
        )

        return combined     # Combined has dimensions (2 * latent_dim)

        


# ============================================================
# Actor Network
# ============================================================

class SimpleActor(nn.Module):

    def __init__(self, obs_dim, hidden_dim=8):
        super().__init__()

        self.obs_dim = obs_dim

        self.policy_head = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),       #the weights here could represent the importance of each parameter
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),   
            nn.Tanh()
        )

    def forward(self, obs):
        return self.policy_head(obs)


# ============================================================
# Critic Network
# ============================================================

class AttentionCritic(nn.Module):
    """
    Uses attention-and-pooling, but attends from
    the central swarm COM to per-robot feature vectors that include the action.
    """

    def __init__(self, critic_obs_dim, central_query_dim, latent_dim=8, hidden_dim=16):
        super().__init__()

        self.encoder = NeighborhoodAttentionEncoder(
            self_dim=central_query_dim,
            neighbor_dim=critic_obs_dim+1,              #each "neighbor" (bot in the swarm) has a critic observation vector + action
            latent_dim=latent_dim
        )

        self.value_head = nn.Sequential(
            nn.Linear(2 * latent_dim, hidden_dim),      #2*latent_dim is for maxpooling the features and meanpooling the features
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(
        self,
        critic_obs,
        central_query,
        actions,
        global_mask,
        return_latent=False
    ):
        mask = global_mask.bool()
       

        robot_features = torch.cat(
            [
                critic_obs[:, :, :],
                actions.unsqueeze(-1)
            ],
            dim=-1
        )

        combined = self.encoder(
            central_query,
            robot_features,
            mask
        )

        q_value = self.value_head(combined)

        if return_latent:
            return q_value, combined

        return q_value


# ============================================================
# Agent
# ============================================================

class SimpleCTDEAgent:

    def __init__( self, actor_obs_dim, critic_obs_dim, central_query_dim, latent_dim=16, hidden_dim=32, device='cpu', seed=None):

        self.device = device
        self.rng = np.random.default_rng(seed)
        
        # ---------------- Actor ----------------

        self.actor = SimpleActor(
            obs_dim=actor_obs_dim,
        ).to(device)

        self.target_actor = SimpleActor(
            obs_dim=actor_obs_dim,
        ).to(device)

        # ---------------- Critic ----------------

        self.critic = AttentionCritic(
            critic_obs_dim=critic_obs_dim, 
            central_query_dim=central_query_dim,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim
        ).to(device)

        self.target_critic = AttentionCritic(
            critic_obs_dim=critic_obs_dim,
            central_query_dim=central_query_dim,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim
        ).to(device)

        self.target_actor.load_state_dict(self.actor.state_dict())

        self.target_critic.load_state_dict(self.critic.state_dict())

        # ---------------- Optimizers ----------------

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-4)           #tuning these is very important, can make the difference between totally failing and learning. lr = 1e-4 to 5e-4 are typical for actor and critic
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4)         #If actor outputs are saturated (always off or on), it might mean the actor is learning too quickly before the critic learns how to judge the actions

        # ---------------- Replay Buffer ----------------

        self.replay_buffer = []
        self.batch_size = 64
        self.buffer_limit = 10_000

        # ---------------- RL Hyperparameters ----------------

        self.gamma = 0.995      #ensure that gamma^(#ofsteps in a coherent swarm movement) hasn't decayed too close to zero. If its too close to one, swarm will little incentive to move.
        self.tau = 2e-3         #ensure that (1-tau)^(#ofupdates in a reasonable learning time) is not too close to zero or one. 1 episode is decent rule of thumb for "reasonable learning time"

    # ========================================================
    # Action Selection
    # ========================================================

    def select_actions(
        self,
        actor_obs,
        global_mask,
        add_noise=False,
        noise_scale=0.1
    ):
        """
        Calculate the actions of each robot given their actor observations.
        """

        self.actor.eval()
        actor_obs = torch.FloatTensor(actor_obs).to(self.device)

        with torch.no_grad():

            actions = self.actor(actor_obs).squeeze(-1)

        actions = actions.cpu().numpy()

        if add_noise:
            actions += self.rng.normal(0.0, noise_scale, size=actions.shape)
        
        actions = np.clip(actions, -1.0, 1.0)

        # Zero padded robots
        actions *= global_mask.astype(np.float32)
        
        return actions
    

    # ========================================================
    # Critic Value Estimation
    # ========================================================

    def estimate_Qvalue(
        self,
        critic_obs,
        central_query,
        global_mask,
        actions
    ):

        self.critic.eval()
        critic_obs = torch.FloatTensor(critic_obs).unsqueeze(0).to(self.device)
        central_query = torch.FloatTensor(central_query).unsqueeze(0).to(self.device)
        global_mask = torch.BoolTensor(global_mask).unsqueeze(0).to(self.device)
        actions = torch.FloatTensor(actions).unsqueeze(0).to(self.device)

        with torch.no_grad():

            Qval, Neigh_latent = self.critic(
                critic_obs,
                central_query,
                actions,
                global_mask,
                return_latent=True
            )

        return Qval.item(), Neigh_latent.squeeze(0).cpu().numpy()



    # ========================================================
    # Replay Buffer
    # ========================================================


    def store_transition(
        self,
        actor_obs,
        critic_obs,
        central_query,
        global_mask,

        actions,

        next_actor_obs,
        next_critic_obs,
        next_central_query,
        next_global_mask,

        n_step_return,
        valid_steps,
        done,

    ):

        self.replay_buffer.append({

            # -------- Actor observations --------

            "actor_obs": actor_obs,

            # -------- Critic observations --------

            "critic_obs": critic_obs,

            "central_query": central_query,

            # -------- Masks --------
            
            "global_mask": global_mask,

            # -------- Actions --------

            "actions": actions,

            

            # -------- Next actor observations --------

            "next_actor_obs": next_actor_obs,

            # -------- Next critic observations --------

            "next_critic_obs": next_critic_obs,

            "next_central_query": next_central_query,

            # -------- Next masks --------

            "next_global_mask": next_global_mask,

            # -------- Reward --------
            
            "n_step_return": n_step_return,

            "valid_steps": valid_steps,

            # -------- Done --------

            "done": done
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

        indices = self.rng.choice(len(self.replay_buffer), self.batch_size, replace=False)      #randomly select entries in replay

        batch = [self.replay_buffer[i] for i in indices]

        # Actor observations
        actor_obs = torch.FloatTensor(
            np.array([b["actor_obs"] for b in batch])       #[batch_size, max_n_robots, actor_obs_dim]
        ).to(self.device)

        # Critic observations
        critic_obs = torch.FloatTensor(
            np.array([b["critic_obs"] for b in batch])      #[batch_size, max_n_robots, critic_obs_dim]
        ).to(self.device)

        central_query = torch.FloatTensor(
            np.array([b["central_query"] for b in batch])      #[batch_size, central_query_dim]
        ).to(self.device)

        global_mask = torch.BoolTensor(
            np.array([b["global_mask"] for b in batch])     #[batch_size, max_n_robots]
        ).to(self.device)

        next_actor_obs = torch.FloatTensor(
            np.array([b["next_actor_obs"] for b in batch])  #[batch_size, max_n_robots, actor_obs_dim]
        ).to(self.device)

        next_critic_obs = torch.FloatTensor(
            np.array([b["next_critic_obs"] for b in batch]) #[batch_size, max_n_robots, critic_obs_dim]
        ).to(self.device)

        next_central_query = torch.FloatTensor(
            np.array([b["next_central_query"] for b in batch])      #[batch_size, central_query_dim]
        ).to(self.device)

        next_global_mask = torch.BoolTensor(
            np.array([b["next_global_mask"] for b in batch])    #[batch_size, max_n_robots]
        ).to(self.device)

        # Actions / rewards
        actions = torch.FloatTensor(
            np.array([b["actions"] for b in batch])     #[batch_size, max_n_robots]
        ).to(self.device)

        rewards = torch.FloatTensor(
            np.array([b["n_step_return"] for b in batch])      #[batch_size]
        ).to(self.device)

        valid_steps = torch.LongTensor(
            np.array([b["valid_steps"] for b in batch])      #[batch_size]
        ).to(self.device)

        dones = torch.BoolTensor(
            np.array([b["done"] for b in batch])        #[batch_size]
        ).to(self.device)


        # ----------------------------------------------------
        # Critic Update
        # ----------------------------------------------------

        with torch.no_grad():

            next_actions = self.target_actor(next_actor_obs).squeeze(-1)

            
            target_q = self.target_critic(
                next_critic_obs,
                next_central_query,
                next_actions,
                next_global_mask,
            )

            target_q = rewards + (
                (self.gamma ** valid_steps)
                * target_q.squeeze()
                * (~dones)
            )

        
        current_q = self.critic(
            critic_obs,
            central_query,
            actions,
            global_mask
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

            predicted_actions = self.actor(actor_obs).squeeze(-1)

            actor_loss = -self.critic(
                critic_obs,
                central_query,
                predicted_actions,
                global_mask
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