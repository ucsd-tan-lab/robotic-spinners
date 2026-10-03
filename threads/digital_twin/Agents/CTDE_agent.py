import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ============================================================
# Shared Cross-Attention Encoder
# ============================================================

class NeighborhoodAttentionEncoder(nn.Module):
    """
    Encodes a variable-size neighborhood. 20260902: Fixed some issues with softmaxing.

    Inputs:
        self_state : [B, self_dim]
        neighbors  : [B, N, neighbor_dim]

    Output:
        pooled feature vector
    """

    def __init__(self, self_dim, neighbor_dim, latent_dim=16):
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
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)

        weights = F.softmax(scores, dim=1)
        weights = weights * mask.float()
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)        #Renormalize after masking

        attended = V * weights.unsqueeze(-1)
        pooled_mean = attended.sum(dim=1)       # This is an average not a sum, because softmax normalizes sums to 1

        
        # Set masked values to -inf, so they never get selected by max
        masked_V = V.masked_fill(~mask.unsqueeze(-1), torch.finfo(V.dtype).min)
        pooled_max = masked_V.max(dim=1).values

        counts = mask.sum(dim=1, keepdim=True).float()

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

    def forward(self, self_state, neighbors, mask, return_latents=False):
        actor_latents = self.encoder(
            self_state,
            neighbors,
            mask
        )

        actions = self.policy_head(actor_latents)

        if return_latents:
            return actions, actor_latents                    #Return actions, and the latent vector representing the neighborhood
        else:
            return actions


# ============================================================
# Critic Network
# ============================================================

class ZernikeCritic(nn.Module):
    """
    For each field (there are num_fields fields), we matrix multiply Zvecs [max_n_robots, Zernike_dim] by the column vector storing the value of the field for each robot. [max_n_robots].
    This matrix multiplication will give us a vector of shape [Zernike_dim], representing the global distribution of that field. 
    We repeat this for each field, and also for the action "field", which just uses the column vector of the action of each robot. 
    These global distributions then go into a simple MLP which outputs the Q-value.
    """

    def __init__(self,
                 zernike_dim,
                 num_fields,
                 Z_info_dim,
                 hidden_dim=64):

        super().__init__()

        input_dim = zernike_dim * (num_fields + 1) + Z_info_dim

        self.value_head = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, Zvecs, field_vals, actions, global_mask, Z_info, return_latents=False):

        mask = global_mask.unsqueeze(-1).float()

        field_vals = field_vals * mask
        actions = actions.unsqueeze(-1) * mask

        all_fields = torch.cat(
            [field_vals, actions,],
            dim=-1
        )

        global_fields = torch.matmul(         # [batch, zernike_dim, num_fields+1]  
            Zvecs.transpose(1, 2),
            all_fields
        )

        critic_latent = global_fields.transpose(1, 2).reshape(      #Transpose is necessary to get things in the order [dfield0, dfield1, dfield2,... afield0, afield1...]
            global_fields.shape[0],                                 # [batch, num_fields+1 * zernike_dim]
            -1
        )

        critic_latent = torch.cat(       # add Z_info before value_head
            [critic_latent, Z_info],
            dim=-1
        )

        Qval = self.value_head(critic_latent)

        if return_latents:
            return Qval, critic_latent.squeeze(0)                   #Return Qvalue and the critic latent space vector, squeeze(0) will work if return_latents is only ever called on batch size 1, which it should be
        else:
            return Qval


# ============================================================
# Agent
# ============================================================

class CTDEAgent:

    def __init__( self, self_dim, neighbor_dim, latent_dim=16, hidden_dim=32, zernike_dim=28, num_fields=1, Z_info_dim=2, device='cpu', seed=None):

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

        self.critic = ZernikeCritic(
            zernike_dim,
            num_fields, 
            Z_info_dim
        ).to(device)

        self.target_critic = ZernikeCritic(
            zernike_dim,
            num_fields,
            Z_info_dim,
        ).to(device)

        self.critic2 = ZernikeCritic(
            zernike_dim,
            num_fields,
            Z_info_dim
        ).to(device)

        self.target_critic2 = ZernikeCritic(
            zernike_dim,
            num_fields,
            Z_info_dim
        ).to(device)


        self.target_actor.load_state_dict(self.actor.state_dict())

        self.target_critic.load_state_dict(self.critic.state_dict())

        self.target_critic2.load_state_dict(self.critic2.state_dict())

        # ---------------- Optimizers ----------------

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=1e-4)           #tuning these is very important, can make the difference between totally failing and learning. lr = 1e-4 to 5e-4 are typical for actor and critic
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=3e-4)  
        self.critic2_optimizer = torch.optim.Adam(self.critic2.parameters(), lr=3e-4)

        #If actor outputs are saturated (always off or on), it might mean the actor is learning too quickly before the critic learns how to judge the actions

        # ---------------- Replay Buffer ----------------

        self.replay_buffer = []
        self.batch_size = 64
        self.buffer_limit = 10_000

        # ---------------- RL Hyperparameters ----------------

        self.gamma = 0.995      #ensure that gamma^(#ofsteps in a coherent swarm movement) hasn't decayed too close to zero. If its too close to one, swarm will little incentive to move.
        self.tau = 5e-3         #ensure that tau^(#ofupdates in a reasonable learning time) is not too close to zero or one. 1 episode is decent rule of thumb for "reasonable learning time"

        self.target_policy_noise = 0.2
        self.target_noise_clip = 0.5
    # ========================================================
    # Action Selection
    # ========================================================

    def select_actions(
        self,
        self_state,
        neighbors,
        mask,
        global_mask,
        add_noise=False,
        noise_scale=0.1,
    ):
        """
        Calculate the actions of each robot given their local observations. We batch by [max_n_robots], to calculate all actions per timestep at once.
        If return_latent, we also return a copy of the latent vector before the MLP.
        """

        self.actor.eval()
        self_state = torch.FloatTensor(self_state).to(self.device)
        neighbors = torch.FloatTensor(neighbors).to(self.device)
        mask = torch.BoolTensor(mask).to(self.device)

        with torch.no_grad():

            actions, actor_latents = self.actor(
                self_state,
                neighbors,
                mask,
                return_latents=True
            )

            actions=actions.squeeze(-1)

        actions = actions.cpu().numpy()
        actor_latents = actor_latents.detach().cpu().numpy()

        if add_noise:
            actions += self.rng.normal(0.0, noise_scale, size=actions.shape)
        
        actions = np.clip(actions, -1.0, 1.0)

        # Zero padded robots
        global_mask = np.asarray(global_mask, dtype=np.float32)
        actions *= global_mask
        
        return actions, actor_latents
    

    # ========================================================
    # Critic Value Estimation
    # ========================================================

    def estimate_Qvalue(
        self,
        Zvecs,
        field_vals,
        global_mask,
        Z_info,
        actions
    ):

        self.critic.eval()
        Zvecs = torch.FloatTensor(Zvecs).unsqueeze(0).to(self.device)
        field_vals = torch.FloatTensor(field_vals).unsqueeze(0).to(self.device)
        global_mask = torch.BoolTensor(global_mask).unsqueeze(0).to(self.device)
        Z_info = torch.FloatTensor(Z_info).unsqueeze(0).to(self.device)
        actions = torch.FloatTensor(actions).unsqueeze(0).to(self.device)

        with torch.no_grad():

            Qval, critic_latent = self.critic(
                Zvecs,
                field_vals,
                actions,
                global_mask,
                Z_info,
                return_latents=True
            )



        return Qval.item(), critic_latent.detach().cpu().numpy()



    # ========================================================
    # Replay Buffer
    # ========================================================

    def store_transition(
        self,
        self_states,
        neighbor_states,
        masks,

        Zvecs,
        field_vals,
        global_mask,
        Z_info,

        actions,

        next_self_states,
        next_neighbor_states,
        next_masks,

        next_Zvecs,
        next_field_vals,
        next_global_mask,
        next_Z_info,

        n_step_return,
        valid_steps,
        done
    ):

        self.replay_buffer.append({

            # -------- Local observations --------

            "self_states": self_states,
            "neighbors": neighbor_states,
            "masks": masks,

            # -------- Global observations --------
            
            "Zvecs": Zvecs,
            "field_vals": field_vals,
            "global_mask": global_mask,
            "Z_info": Z_info,

            # -------- Actions --------

            "actions": actions,

            # -------- Next local observations --------

            "next_self_states": next_self_states,
            "next_neighbors": next_neighbor_states,
            "next_masks": next_masks,

            # -------- Next global observations --------

            "next_Zvecs": next_Zvecs,
            "next_field_vals": next_field_vals,
            "next_global_mask": next_global_mask,
            "next_Z_info": next_Z_info,

            "reward": n_step_return,
            "valid_steps": valid_steps,
            "done": done
        })

        if len(self.replay_buffer) > self.buffer_limit:
            #self.rng.shuffle(self.replay_buffer)        #shuffle the replay buffer, because we want to randomly delete experiences
                                                        # this way old experiences slowly fade away, but can persist for a while. Is this deterministic with a seed?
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

        if len(self.replay_buffer) < self.batch_size * 100:
            return 0.0, 0.0, 0.0, 0.0

        indices = self.rng.choice(len(self.replay_buffer), self.batch_size, replace=False)      #randomly select entries in replay

        batch = [self.replay_buffer[i] for i in indices]

        # Global observations
        Zvecs = torch.FloatTensor(
            np.array([b["Zvecs"] for b in batch])           #shape [batch_size, max_n_robots, Zernike_dim]
        ).to(self.device)

        field_vals = torch.FloatTensor(
            np.array([b["field_vals"] for b in batch])       #[batch_size, max_n_robots, num_fields] 
        ).to(self.device)

        global_mask = torch.BoolTensor(
            np.array([b["global_mask"] for b in batch])     #[batch_size, max_n_robots]
        ).to(self.device)

        Z_info = torch.FloatTensor(
            np.array([b["Z_info"] for b in batch])     #[batch_size, Z_info_dim]
        ).to(self.device)


        # Local observations
        self_state = torch.FloatTensor(
            np.array([b["self_states"] for b in batch])     #[batch_size, max_n_robots, self_state_dim]         Don't need to mask because n_robots doesn't change during an episode?
        ).to(self.device)

        neighbors = torch.FloatTensor(
            np.array([b["neighbors"] for b in batch])       #[batch_size, max_n_robots, max_neighbors, neighbor_dim]
        ).to(self.device)

        mask = torch.BoolTensor(
            np.array([b["masks"] for b in batch])           #[batch_size, max_n_robots, max_neighbors]          Mask for when there are fewer than max_neighbors.
        ).to(self.device)

        
        # Actions / rewards
        actions = torch.FloatTensor(
            np.array([b["actions"] for b in batch])     #[batch_size, max_n_robots]
        ).to(self.device)

        rewards = torch.FloatTensor(
            np.array([b["reward"] for b in batch])      #[batch_size]
        ).to(self.device)

        dones = torch.BoolTensor(
            np.array([b["done"] for b in batch])        #[batch_size]
        ).to(self.device)

        valid_steps = torch.LongTensor(
            np.array([b["valid_steps"] for b in batch])      #[batch_size]
        ).to(self.device)

    
        # Next observations

        next_Zvecs = torch.FloatTensor(
            np.array([b["next_Zvecs"] for b in batch])      #[batch_size, max_n_robots, Zernike_dim]
        ).to(self.device)

        next_field_vals = torch.FloatTensor(
            np.array([b["next_field_vals"] for b in batch]) #[batch_size, max_n_robots, num_fields]
        ).to(self.device)

        next_global_mask = torch.BoolTensor(
            np.array([b["next_global_mask"] for b in batch])    #[batch_size, max_n_robots]
        ).to(self.device)

        next_Z_info = torch.FloatTensor(
            np.array([b["next_Z_info"] for b in batch])     #[batch_size, Z_info_dim]
        ).to(self.device)

        next_self_state = torch.FloatTensor(
            np.array([b["next_self_states"] for b in batch])      #[batch_size, max_n_robots, self_dim]
        ).to(self.device)

        next_neighbors = torch.FloatTensor(
            np.array([b["next_neighbors"] for b in batch])      #[batch_size, max_n_robots, max_neighbors, neighbor_dim]
        ).to(self.device)

        next_mask = torch.BoolTensor(
            np.array([b["next_masks"] for b in batch])      #[batch_size, max_n_robots, max_neighbors]
        ).to(self.device)


        B, R, _ = self_state.shape          #flattening because the actor is decentralized, is from POV of 1 bot
        Nmax = neighbors.shape[2]

        flat_self = self_state.reshape(B*R, -1)
        flat_neighbors = neighbors.reshape(B*R, Nmax, -1)
        flat_mask = mask.reshape(B*R, Nmax)

        flat_next_self = next_self_state.reshape(B*R, -1)
        flat_next_neighbors = next_neighbors.reshape(B*R, Nmax, -1)
        flat_next_mask = next_mask.reshape(B*R, Nmax)

        # ----------------------------------------------------
        # Critic Update
        # ----------------------------------------------------

        with torch.no_grad():

            next_actions = self.target_actor(
                flat_next_self,
                flat_next_neighbors,
                flat_next_mask
            )

            next_actions = next_actions.reshape(B, R)

            # TD3 target policy smoothing
            target_noise = torch.randn_like(next_actions) * self.target_policy_noise
            target_noise = target_noise.clamp(
                -self.target_noise_clip,
                self.target_noise_clip
            )

            next_actions = next_actions + target_noise

            # Keep smoothed target actions in the valid action range
            next_actions = next_actions.clamp(-1.0, 1.0)

            target_q1 = self.target_critic(
                next_Zvecs,
                next_field_vals,
                next_actions,
                next_global_mask,
                next_Z_info
            ).squeeze()

            target_q2 = self.target_critic2(
                next_Zvecs,
                next_field_vals,
                next_actions,
                next_global_mask,
                next_Z_info
            ).squeeze()

            # TD3 clipped double-Q target
            target_q = torch.minimum(target_q1, target_q2)

            target_q = rewards + (
                (self.gamma ** valid_steps)
                * target_q
                * (~dones)
            )

        current_q1 = self.critic(
            Zvecs,
            field_vals,
            actions,
            global_mask,
            Z_info
        ).squeeze()

        current_q2 = self.critic2(
            Zvecs,
            field_vals,
            actions,
            global_mask,
            Z_info
        ).squeeze()

        critic_loss1 = F.mse_loss(current_q1, target_q)
        critic_loss2 = F.mse_loss(current_q2, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss1.backward()

        critic_grad_norm = self._grad_norm(self.critic)

        torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(),
            1.0
        )
        self.critic_optimizer.step()

        self.critic2_optimizer.zero_grad()
        critic_loss2.backward()

        critic2_grad_norm = self._grad_norm(self.critic2)

        torch.nn.utils.clip_grad_norm_(
            self.critic2.parameters(),
            1.0
        )
        self.critic2_optimizer.step()

        critic_loss = critic_loss1 + critic_loss2


        # ----------------------------------------------------
        # Actor Update
        # ----------------------------------------------------
        if(not only_critic):

            predicted_actions = self.actor(
                flat_self,
                flat_neighbors,
                flat_mask
            )
            predicted_actions = predicted_actions.reshape(B, R)

            actor_loss = -self.critic(
                Zvecs,
                field_vals,
                predicted_actions,
                global_mask,
                Z_info
            ).mean()                #So loss doesn't depend on batch size.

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

        for target_param, param in zip(
            self.target_critic2.parameters(),
            self.critic2.parameters()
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