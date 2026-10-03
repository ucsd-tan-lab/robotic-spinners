import numpy as np
from collections import deque
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from threads.digital_twin.RL_environment import RLEnvironment
from threads.digital_twin.Agents.CTDE_agent import CTDEAgent
from threads.digital_twin.utility_funcs import build_grid, precompute_zernike_basis, find_closest_Zernike, align_to_x_axis


class ChainsCTDEEnvironment(RLEnvironment):
    """
        A CTDE environment.  The functions are always run in the same order (1. prestep 2. sim_step or real_step, 3. poststep), controlled by train_swarm.py or real_time_RL.py.
    """
    def __init__(self, n_robots, pool_rad, experiment=False, seed=None):
        
        self.pool_rad = pool_rad

        # Initialize physics
        super().__init__(n_robots=n_robots, barrier_rad=self.pool_rad-0.5, experiment=experiment, seed=seed)  
        # Leaving a slight gap to prevent bots rounding outside detection zone of Zernike modes
        #Also, Training runs are reproducible if you use a seed

        self.neighbor_dim = 3       #observation dimensions
        self.self_dim = 2

        #Precomputed Zernike field
        self.grid_size = 100
        r, theta, mask = build_grid(self.grid_size)  #higher N increases resolution
        self.basis = precompute_zernike_basis(r, theta, mask, Ntruncate=6)
        self.zernike_dim = self.basis.shape[0]          # Number of Zernike coefficients

        self.agent = CTDEAgent(self_dim=self.self_dim, neighbor_dim=self.neighbor_dim, zernike_dim=self.zernike_dim, num_fields=1, Z_info_dim=2, seed=seed)

        # Number of steps to propagate reward information
        self.n_step = 5
        
        # We use these queues so we can access old observations, actions, and rewards up to n_steps backward
        self.obs_queue = deque()
        self.actions_queue = deque()
        self.rewards_queue = deque()

        self.last_value = None

        
        
        self.max_neighbors = 6          #these two parameters put limits on how many neighbors robots can perceive
        self.sensing_range = 10.0
        self.link_dist = 4.0

        self.max_n_robots = 10
        assert self.n_robots <= self.max_n_robots, "Error: N_robots is larger than the critic can observe!"

        self.reward_cap = 1.0              #prevent extremely large rewards during experiments when we move robots by hand
        
        self.actions = None         # Array of the most recent actions to be accessed by sim_step or real_step.

        self.rot_pos = None     # We store these as a rotationally invariant representation of the swarm.
        self.rot_vel = None
        self.rot_com = None

        self.wobble_amps = None # Store how large each robots wobble is.
        

        #Episode tracking
        self.steps_per_ep = 0

       

        

    def reset(self, n_robots, steps_per_ep, init_cond=True):
        """
        Reset the environment, including n_robots and the max number of steps in an episode.
        If n_robots=None, just keep it the same.
        Also reset initial conditions of the robots if init_cond=True.
        """

        super().reset(n_robots, steps_per_ep)

        self.obs_queue.clear()
        self.actions_queue.clear()
        self.rewards_queue.clear()
        self.last_value = None



        if(init_cond):
        
            #random COM, and then a compact hexagonal cluster
            spacing = 2.1 * self.radius 
            positions = [(0.0, 0.0)]

            layer = 1
            while len(positions) < n_robots:
                # Axial hex-grid coordinates at exactly this layer
                ring = []
                for q in range(-layer, layer + 1):
                    for r in range(-layer, layer + 1):
                        distance = max(abs(q), abs(r), abs(q + r))
                        if distance == layer:
                            ring.append((q, r))

                # Convert axial coordinates to Cartesian coordinates
                for q, r in ring:
                    x = spacing * (q + r / 2.0)
                    y = spacing * (np.sqrt(3) / 2.0) * r
                    positions.append((x, y))

                    if len(positions) == n_robots:
                        break

                layer += 1

            pos = np.asarray(positions) + self.rng.uniform(-self.pool_rad/4, self.pool_rad/4, 2)        #offset origin slightly
            vel = np.zeros((n_robots, 2))
            omega = self.rng.uniform(-2.0, 5.0, n_robots)      # Robots start with random angular velocities
        
            self.reset_physics(pos, vel, omega, reset_bound=self.pool_rad)
        

        self.wobble_pos = self.pos.copy()
        self.wobble_amps = np.random.normal(0.0, 0.1, (self.n_robots))

        self.add_wobbles_and_rotate_coords()                # Initializes rot_pos and rot_vel
        self.run_poststep(learning=False, step=0)           # Initialize observations.
        
        
    def run_prestep(self, bool_array, int_array, action_biases):
        """
        Calculates the actions and critic Q-values before we step the environment.
        Stores actions into self.actions.
        """

        if not self.obs_queue:
            raise RuntimeError("Observation queue is empty. Call reset() before run_prestep().")


        self_states = self.obs_queue[-1]["self_states"].copy()                       # Fetch the most recent actor observations
        neighbor_states = self.obs_queue[-1]['neighbor_states'].copy()
        mask = self.obs_queue[-1]['masks'].copy()

        global_mask = self.obs_queue[-1]['global_mask'].copy()                      # We also use this critic observation so we only compute for valid robot ids

        actions, actor_latents = self.agent.select_actions(
            self_states,
            neighbor_states,
            mask,
            global_mask,
            add_noise=False               #not adding gaussian noise to the actions anymore, one timestep isn't long enough to do anything
        )

        
        actions += action_biases        #Gaussian noise
        if(int_array is not None):
            actions[bool_array] = int_array[bool_array]     #Poisson noise, setting actions to -1, 0, or 1 occasionally.




        actions = np.clip(actions, -1.0, 1.0)
        self.actions_queue.append(actions)              # Append to the running queue
                    

        Zvecs = self.obs_queue[-1]['Zvecs'].copy()
        field_vals = self.obs_queue[-1]['field_vals'].copy()
        Z_info = self.obs_queue[-1]['Z_info'].copy()

        Qval, critic_latent = self.agent.estimate_Qvalue(          # Estimate Qvalue and critic latent of the actions we just computed
            Zvecs,
            field_vals,
            global_mask,
            Z_info,
            actions
        )

        self.actions = actions[global_mask]      # So we don't execute actions for nonexistent robots during simstep
        actor_latents = actor_latents[global_mask]

        return Qval, critic_latent, actor_latents


    
    # Sim_step and real_step would go here, but they are shared code between all the environments, and thus are in the parent class.

    
    
    def check_done(self):
        """
        Episodes aren't terminated early for this environment.
        """ 
        self.done = (self.current_step >= self.steps_per_ep)

        # pos = self.pos.copy()
        # isNan = np.any(np.isnan(pos))       # Catch when sim physics crashes.
        # if isNan:
        #     self.done=True

        return self.done



    def run_poststep(self, learning, step):
        """
        Stores rewards, extracts next observations, stores transitions and updates agent, 
        and finally moves next observations to current observations before the cycle repeats.
        """
        # Pad local observations up to max_n_robots
        max_bots = self.max_n_robots
        max_neigh = self.max_neighbors
        n_bots = self.n_robots

        pad_self_states = np.zeros((max_bots, self.self_dim), dtype=np.float32)
        pad_neighbor_states = np.zeros((max_bots, max_neigh, self.neighbor_dim), dtype=np.float32)
        pad_masks = np.zeros((max_bots, max_neigh), dtype=bool)

        
        for i in range(n_bots):

            self_state, neighbor_states, mask = self.extract_individual_obs(i)
            #actor_obs = self.add_sensing_noise(next_actor_obs, next_mask)
            pad_self_states[i] = self_state
            pad_neighbor_states[i] = neighbor_states
            pad_masks[i] = mask

        Zvecs, field_vals, global_mask, Z_info = self.extract_global_obs()


            
        self.obs_queue.append({
            "self_states": pad_self_states,              # For the actor
            "neighbor_states": pad_neighbor_states,
            "masks": pad_masks,

            "Zvecs": Zvecs,                   # For the critic
            "field_vals": field_vals,
            "global_mask": global_mask,
            "Z_info": Z_info
        })


        # At this point, obs_queue must always be one longer than actions_queue and rewards_queue
        assert len(self.obs_queue) == len(self.actions_queue) + 1 == len(self.rewards_queue) + 1, (
            f"Queue misalignment: obs={len(self.obs_queue)}, "
            f"actions={len(self.actions_queue)}, rewards={len(self.rewards_queue)}"
        )

        self.store_ready_n_step_transitions(learning)


        c_loss = a_loss = c_gnorm = a_gnorm = update_ct = 0     # initializing debugging info we will return at the end

        if(learning):
            # Update agent
            steps_per_update = 2
            steps_per_critic_update = 1     #We add some chances for the critic to update by itself, so when the actor updates the value function is more accurate
            
            if len(self.agent.replay_buffer) >= (self.agent.batch_size):
                if(step%steps_per_update==0):
                    c_loss, a_loss, c_gnorm, a_gnorm  = self.agent.update()
                    update_ct = 1       # Iterate the counter so we can average losses and norms later.
                    
                elif(step%steps_per_critic_update==0):
                    self.agent.update(only_critic=True)


        return a_loss, c_loss, a_gnorm, c_gnorm, update_ct



    
        
        

    # --------------------------------------------------
    # Rewards
    # --------------------------------------------------
    
    def compute_total_reward(self):
        """
        Reward forming chains.
        Call rotate_coords before calculating, so that we use the simplified coordinate system to calculate rewards and take observations after.
        """

        #Before allowing the agents to make observations, rotate their observed coordinate system. This increases sample efficiency.
        self.add_wobbles_and_rotate_coords()


        pos = (self.rot_pos).copy()

        COM = np.mean(pos, axis=0)
        pos = pos - COM         #put origin at COM, so align_to_x_axis finds the direction in which this group most extends

        aligned_pos = align_to_x_axis(pos)
        extension_value = np.sum(np.abs(aligned_pos)[:,0]) - 0.5 * np.sum(np.abs(aligned_pos)[:,1])     #reward long extension in this direction

        dists = squareform(pdist(pos))     # Pairwise distance matrix
        adjacency = (dists <= self.link_dist) & (dists > 0)      # Adjacency: 1 if within link_dist (excluding self-connections)
        graph = csr_matrix(adjacency)    # Convert to sparse graph
        n_components, labels = connected_components(csgraph=graph, directed=False)  # Find connected components
        
        # Find the largest group
        component_sizes = np.bincount(labels)
        largest_size = component_sizes.max()
        largest_components = np.flatnonzero(component_sizes == largest_size)

        # If there is a tie, choose the component whose COM is closest to the origin
        if len(largest_components) == 1:
            selected_component = largest_components[0]
        else:
            component_coms = np.array([
                pos[labels == component_id].mean(axis=0)
                for component_id in largest_components
            ])

            distances_to_origin = np.linalg.norm(component_coms, axis=1)
            selected_component = largest_components[np.argmin(distances_to_origin)]

        # Boolean mask for agents in the selected main group.
        main_group_mask = labels == selected_component
        outside_mask = ~main_group_mask


        if np.any(outside_mask):
            outside_positions = pos[outside_mask]
            main_group_positions = pos[main_group_mask]

            distances_to_main_group = cdist(outside_positions, main_group_positions)
            nearest_distances = np.min(distances_to_main_group, axis=1)
            penalties = nearest_distances - self.link_dist

            penalties = np.maximum(penalties, 0.0)  # Prevent numerical noise from creating negative penalties.
            total_penalty = np.sum(penalties)
        else:
            total_penalty = 0.0

        # The penalty is subtracted from the extension reward.
        value = 100.0 * self.dt * (extension_value - 2.0 * total_penalty) / self.n_robots            #scale appropriately
        #print(value)

        if(self.last_value is not None):
            reward = value - self.last_value
        else:
            reward = 0.0

        if(value > 20.0):
            reward += value * 0.02 * self.dt         #Allow agent to reap rewards

        self.last_value = value

        reward = np.clip(reward, -self.reward_cap, self.reward_cap) #Prevent huge rewards
        self.rewards_queue.append(reward)    # Store the reward in this environment so run_poststep can access it
        return reward

        

    # --------------------------------------------------
    # Observations
    # --------------------------------------------------


    def add_wobbles_and_rotate_coords(self):
        """
        1. If self.experiment=False, add wobbles to emulate the AprilTags not being perfectly centered.

        2. Rotate the coordinate system so that the COM lies on the y-axis.
        This makes any actions from the robots invariant to global rotation of coordinate system.
        Note, this gives bots some nonlocal information about the general shape of the swarm.

        Store the rot_pos so observation functions can access it.
        """
        # 1.
        pos = self.pos.copy()

        if(self.experiment):
            wobble_pos = pos
            wobble_vel = self.vel.copy()
   
        else:
            theta = self.theta.copy()
            omega = self.omega.copy()

            xwob = np.cos(theta) * self.wobble_amps     #Wobble displacements
            ywob = np.sin(theta) * self.wobble_amps

            xvwob = -ywob * omega       #and the contribution to velocity
            yvwob = xwob * omega

            wobble_pos = pos + np.column_stack((xwob, ywob))
            wobble_vel = self.vel + np.column_stack((xvwob, yvwob))
            

        # 2.
        com = np.mean(wobble_pos, axis=0)

        com_angle = np.arctan2(com[1], com[0])
        rot_angle = (np.pi / 2.0) - com_angle

        c = np.cos(rot_angle)       # Make the rotation matrix
        s = np.sin(rot_angle)

        rotation_matrix = np.array([
            [c, -s],
            [s,  c],
        ])

        self.rot_pos = wobble_pos @ rotation_matrix.T
        self.rot_vel = wobble_vel @ rotation_matrix.T
        self.rot_com = com @ rotation_matrix.T      #Store the COM for the global observation


    
        


    def extract_individual_obs(self, robot_id):
        """
        Extract local observation for a robot. Returns self_state (omega, dist from center), state of each neighbor (rx, ry, w), and a mask to handle fewer than max_neighbors being sensed.
        Uses numpy vectorization. Ensure this matches self.self_dim and self.neighbor_dim.
        """


        rx = self.rot_pos[robot_id, 0]
        ry = self.rot_pos[robot_id, 1]
        center_dist = (np.sqrt(rx**2 + ry**2)) / self.pool_rad  #dist from center, normalized by pool radius

        self_state = np.array([
            self.omega[robot_id],
            center_dist    
        ], dtype=np.float32)

        robot_pos = self.rot_pos[robot_id]
        displacement = self.rot_pos - robot_pos                 
        distance = np.linalg.norm(displacement, axis=1)     #array storing distances to all other bots

        valid = (
            (distance <= self.sensing_range + self.radius)
            & (np.arange(self.n_robots) != robot_id)
        )

        indices = np.where(valid)[0]

        if len(indices) > 0:
            order = np.argsort(distance[indices])
            indices = indices[order]

        indices = indices[:self.max_neighbors]      #which bots are we able to sense

        neighbor_states = np.zeros((self.max_neighbors, 3), dtype=np.float32)

        mask = np.zeros(self.max_neighbors, dtype=bool)
        n = len(indices)

        if n > 0:
            neighbor_states[:n, 0:2] = displacement[indices]
            neighbor_states[:n, 2] = self.omega[indices]

            mask[:n] = True

        return self_state, neighbor_states, mask
    


    
    def extract_global_obs(self):
        """
        Extract global observation for the centralized critic.

        Returns
        -------
        Zvecs : (max_n_robots, zernike_dim)
        field_vals : (max_n_robots, field_dim)
        mask : (max_n_robots,)
            True for real robots, False for padding. Order should be Trues up to n_robots, and then False.
        Z_info: (2,)
        """

        basis = self.basis              #created using utility_funcs.py
        grid_size = self.grid_size

        #Scale everything to the unit circle that is centered on the COM, and extends to the furthest away robot.
        rot_pos = (self.rot_pos).copy()
        centered_pos = rot_pos - self.rot_com
        Z_radius = np.max(np.linalg.norm(centered_pos, axis=1))     #furthest away bot

        normalized_pos = centered_pos / (Z_radius* 1.1)        #Leave a small gap so everything is within the unit circle, preventing rounding errors.
        
        
        Zvecs = np.zeros((self.max_n_robots, self.zernike_dim), dtype=np.float32)
        field_vals = np.zeros((self.max_n_robots, 1), dtype=np.float32)
        mask = np.zeros(self.max_n_robots, dtype=bool)

        for i in range(self.n_robots):
            Zvecs[i] = find_closest_Zernike(normalized_pos[i], grid_size, basis)
            field_vals[i, 0] = 1.0      # density field
            mask[i] = True

        Z_info = np.array([Z_radius / self.pool_rad, np.linalg.norm(self.rot_com) / self.pool_rad])      # Tell the critic how large the extent of the swarm is, and where the COM is.

        return Zvecs, field_vals, mask, Z_info



    # --------------------------------------------------
    # Handling n-step transitions
    # --------------------------------------------------
    
    def store_oldest_transition(self):
        """
        Store the oldest n-step transition in the storage buffers.
        The temporary buffer contains all the intermediate transitions, but only the first state and final state are returned for replay storage.
        """

        n_step_return = 0.0
        discount = 1.0
        valid_steps = 0

        # Calculate: r_0 + gamma*r_1 + gamma^2*r_2 + ...
        for r in self.rewards_queue:

            n_step_return += discount * r
            discount *= self.agent.gamma
            valid_steps += 1                    

            if valid_steps >= self.n_step:      # We go through the queue up to n_steps
                break

        og_obs = self.obs_queue[0]
        next_obs = self.obs_queue[valid_steps]

        self.agent.store_transition(        #Store transitions for each robot
            og_obs["self_states"].copy(),     
            og_obs["neighbor_states"].copy(),    
            og_obs["masks"].copy(),              
            og_obs["Zvecs"].copy(),
            og_obs["field_vals"].copy(),
            og_obs["global_mask"].copy(),
            og_obs["Z_info"].copy(),

            self.actions_queue[0].copy(),
                 
            next_obs["self_states"].copy(),       # States n steps later
            next_obs["neighbor_states"].copy(),    
            next_obs["masks"].copy(),              
            next_obs["Zvecs"].copy(),
            next_obs["field_vals"].copy(),
            next_obs["global_mask"].copy(),
            next_obs["Z_info"].copy(),

            np.float32(n_step_return),          # n-step return information
            valid_steps,
            self.done
        )

    def store_ready_n_step_transitions(self, learning):
        """
        Move completed n-step transitions from the temporary buffers into the agent replay buffer.
        During a normal episode, transitions are stored once n_step rewards are available.
        At the end of an episode, shorter transitions are flushed so that the final rewards are not discarded.
        """

        # Store full n-step transitions during the episode
        while len(self.obs_queue) > self.n_step:
            if(learning):
                self.store_oldest_transition()  
            self.all_queues_pop()

        # At the end of the episode, flush the remaining shorter transitions
        if self.done:
            while len(self.rewards_queue) > 0:
                if(learning):
                    self.store_oldest_transition()  
                self.all_queues_pop()


    def all_queues_pop(self):
        self.obs_queue.popleft()
        self.actions_queue.popleft()
        self.rewards_queue.popleft()
