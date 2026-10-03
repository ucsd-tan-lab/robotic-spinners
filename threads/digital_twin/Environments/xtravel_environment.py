import numpy as np
from scipy.spatial.distance import cdist

from threads.digital_twin.RL_environment import RLEnvironment
from threads.digital_twin.Agents.attention_agent import AttentionAgent


class XTravelEnvironment(RLEnvironment):
    """
        A decentralized environment.
    """
    def __init__(self, n_robots, seed=None):
        
        # Initialize physics
        super().__init__(n_robots=n_robots, seed=seed)  
        # Leaving a slight gap to prevent bots rounding outside detection zone of Zernike modes
        #Also, Training runs are reproducible if you use a seed
        

        self.neighbor_dim = 5          #observation dimensions
        self.self_dim = 3

        self.agent = AttentionAgent(self_dim=self.self_dim, neighbor_dim=self.neighbor_dim, seed=seed)
        


        self.max_neighbors = 6          #these two parameters put limits on how many neighbors robots can perceive
        self.sensing_range = 10.0

        self.max_n_robots = 20

        self.rewards = np.zeros(self.n_robots)      #Might need to initialize in the reset()
        self.reward_cap = 1.0

        self.current_self_state_list = None      #we store these since they get used twice, once for the current step and once for the next step
        self.current_neighbors_list = None
        self.current_mask_list = None  

        #Episode tracking
        self.steps_per_ep = 0

        

    def reset(self, n_robots, steps_per_ep, init_cond=True):
        """
        Reset the environment, including n_robots and the max number of steps in an episode.
        If n_robots=None, just keep it the same.
        Also reset initial conditions of the robots if init_cond=True.
        """

        super().reset(n_robots, steps_per_ep)

        if(init_cond):

            #Completely random intial configuration. Don't need to worry about overlaps because physics will immediately separate them.
            # L = np.sqrt(self.n_robots - 1) * 5.0     #giving bots a reasonable amount of space
            # pos = self.rng.uniform(L/2.0, L/2.0, (self.n_robots, 2))
            # vel = self.rng.uniform(-0.0, 0.0, (self.n_robots, 2))
            # omega = self.rng.uniform(-3.0, 3.0, self.n_robots)
        
            # Place robots close together around the origin, ensures they start as a cohesive group
            init_randomness = 0.5
            
            angles = np.linspace(0, 2*np.pi, self.n_robots + 1) + self.rng.uniform(0, 2*np.pi)
            angles = angles[:-1]  # Remove duplicate final angle
            init_radius = self.n_robots * self.radius / np.pi
            init_radii = init_radius * self.rng.uniform(1, 1+init_randomness, self.n_robots)  #adds some randomness to initial config
            pos = init_radii[:, np.newaxis] * np.column_stack([np.cos(angles), np.sin(angles)])
            vel = np.zeros((self.n_robots, 2))
            omega = self.rng.uniform(-3.0, 3.0, self.n_robots)      # Robots start with random angular velocities

            
            self.reset_physics(pos, vel, omega, reset_bound=3.0*init_radius)

            self.run_poststep(learning=False, step=0)           # Initialize observations.
        

    def run_prestep(self, action_biases, env_flag=0):
        """
        Calculates the actions and critic Q-values before we step the environment.
        Stores actions into self.actions.
        """

        actions = []                # each bot selects it's own action using a decentralized actor
        Qvals = []
        
        for i in range(self.n_robots):
            action = self.agent.select_action(
                self.current_self_state_list[i], 
                self.current_neighbors_list[i], 
                self.current_mask_list[i],
                add_noise=False,               #not adding gaussian noise to the actions anymore, one timestep isn't long enough to do anything
                )     
        
            action += action_biases[i]
            action = np.clip(action, -1.0, 1.0)
        
            Qval = self.agent.estimate_Qvalue(              # Estimate Qvalue of the action we just computed
                self.current_self_state_list[i], 
                self.current_neighbors_list[i], 
                self.current_mask_list[i],
                action
            )
        
            actions.append(action)
            Qvals.append(Qval)
        
        self.actions = np.array(actions, dtype=np.float32)

        return Qval, None, None       # no latent vecs here

    

    def run_poststep(self, learning, step, env_flag=0):
        """
        Stores rewards, extracts next observations, stores transitions and updates agent, 
        and finally moves next observations to current observations before the cycle repeats.
        """
        next_self_state_list = []     # these lists store info about each robot for the next timestep.
        next_neighbors_list = []
        next_mask_list = []
        
        
        for i in range(self.n_robots):
            next_self_state, next_neighbors, next_mask = self.extract_individual_obs(i)
            #next_self_state, next_neighbors = self.add_sensing_noise(next_self_state, next_neighbors, next_mask)
            next_self_state_list.append(next_self_state)
            next_neighbors_list.append(next_neighbors)
            next_mask_list.append(next_mask)
        
        c_loss = a_loss = c_gnorm = a_gnorm = update_ct = 0     # initializing debugging info we will return at the end
        
        if (learning and self.current_self_state_list is not None):
        
            for i in range(self.n_robots):
                robot_reward = self.rewards[i]       #For decentralized, we store the experience of each individual
                self.agent.store_transition(        #Store transitions for each robot
                    self.current_self_state_list[i],
                    self.current_neighbors_list[i],
                    self.current_mask_list[i],
                    self.actions[i],
                    robot_reward, 
                    next_self_state_list[i],
                    next_neighbors_list[i],
                    next_mask_list[i],
                    self.done
                )
        
            # Update agent
            steps_per_update = 2    #update twice per second
            steps_per_critic_update = 1     #We add some chances for the critic to update by itself, so when the actor updates the value function is more accurate
        
            if len(self.agent.replay_buffer) >= (self.agent.batch_size):
                if(step%steps_per_update==0):
                    c_loss, a_loss, c_gnorm, a_gnorm  = self.agent.update()
                    update_ct = 1       # Iterate the counter so we can average losses and norms later.
        
                elif(step%steps_per_critic_update==0):
                    self.agent.update(only_critic=True)
        
        
        
        self.current_self_state_list = next_self_state_list      #copying observations over for the next episode
        self.current_neighbors_list = next_neighbors_list
        self.current_mask_list = next_mask_list

        return a_loss, c_loss, a_gnorm, c_gnorm, update_ct



    def check_done(self):
        """
        Episodes aren't terminated early for this environment.
        """ 
        self.done = (self.current_step >= self.steps_per_ep)

        pos = self.pos.copy()
        isNan = np.any(np.isnan(pos))       # Catch when sim physics crashes.
        if isNan:
            self.done=True

        return self.done
    




    # --------------------------------------------------
    # Rewards
    # --------------------------------------------------
    def compute_total_reward(self):
        """
        Includes only a global reward.
        Global: Reward movement in the x-direction of the furthest back robot. Global reward, given to all robots.
        """
        if(len(self.vel)>0):

            xcoords = self.pos[:, 0]
            straggler_idx = np.argmin(xcoords)
            s_reward = self.vel[straggler_idx, 0] * self.dt * 2.0

            xvels = self.vel[:, 0]
            COM_reward = np.mean(xvels) * self.dt * 2.0

            total = s_reward + COM_reward
            self.rewards = np.ones(self.n_robots) * total   # Store rewards in the environment so run_poststep can access it.

            return total
        else:
            self.rewards = np.zeros(self.n_robots)
            return 0.0
    


    

    def extract_individual_obs(self, robot_id):
        """
        Extract local observation for a robot. Returns self_state (vx, vy, w), state of each neighbor (rx, ry, vx, vy, w), and a mask to handle fewer than max_neighbors being sensed.
        Uses numpy vectorization.
        """

        self_state = np.array([
            self.vel[robot_id, 0],
            self.vel[robot_id, 1],
            self.omega[robot_id]
        ], dtype=np.float32)

        robot_pos = self.pos[robot_id]
        displacement = self.pos - robot_pos
        distance = np.linalg.norm(displacement, axis=1)

        valid = (
            (distance <= self.sensing_range + self.radius)
            & (np.arange(self.n_robots) != robot_id)
        )

        indices = np.where(valid)[0]

        if len(indices) > 0:
            order = np.argsort(distance[indices])
            indices = indices[order]

        indices = indices[:self.max_neighbors]      #which bots are we able to sense

        neighbor_states = np.zeros((self.max_neighbors, 5), dtype=np.float32)

        mask = np.zeros(self.max_neighbors, dtype=bool)
        n = len(indices)

        if n > 0:
            neighbor_states[:n, 0:2] = displacement[indices]
            neighbor_states[:n, 2:4] = self.vel[indices]
            neighbor_states[:n, 4] = self.omega[indices]

            mask[:n] = True

        return self_state, neighbor_states, mask
    
    

    def extract_global_obs(self):
        """
        No global observation for the fully decentralized swarm.
        """
        pass









#old code for getting robots to sense pool geometry, and be punished for hitting walls

# dist_from_center = np.linalg.norm(robot_pos)
# if dist_from_center > 0:
#     dir_to_edge = robot_pos / dist_from_center
# else:
#     dir_to_edge = np.array([0.0, 0.0]) # Default fallback direction if perfectly centered
    
# dist_from_edge = self.pool_rad - dist_from_center
# magnitude = min(1.0 / max(dist_from_edge, 1e-3), 1.0)          #this vector becomes large if the robot is close to the edge, making it more important
# edge_vector_feat = dir_to_edge * magnitude


# Pairwise distance matrix
# dists = squareform(pdist(positions))
# # Adjacency: 1 if within link_dist (excluding self-connections)
# adjacency = (dists <= self.link_dist) & (dists > 0)
# graph = csr_matrix(adjacency)    # Convert to sparse graph
# n_components, labels = connected_components(csgraph=graph, directed=False)  # Find connected components

# dists_from_center = np.linalg.norm(positions, axis=1)
# dists_from_edge = self.pool_rad * np.ones(self.n_robots) - dists_from_center        # Positive means inside pool, negative means outside pool
# distance_outside = np.maximum(0, -dists_from_edge)
# penalty = min(1.0, 0.1*np.sum(distance_outside))
