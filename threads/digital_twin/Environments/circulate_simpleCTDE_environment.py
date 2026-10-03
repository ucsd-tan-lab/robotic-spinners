import numpy as np
from collections import deque

from threads.digital_twin.RL_environment import RLEnvironment
from threads.digital_twin.Agents.simpleCTDE_agent import SimpleCTDEAgent
from threads.digital_twin.utility_funcs import align_to_x_axis


class CirculateSimpleCTDEEnvironment(RLEnvironment):
    """
        A CTDE environment. The functions are always run in the same order (1. prestep 2. sim_step or real_step, 3. poststep), controlled by train_swarm.py or real_time_RL.py.
    """
    def __init__(self, n_robots, pool_rad, seed=None):
        
        self.pool_rad = pool_rad
        
        # Initialize physics
        super().__init__(n_robots=n_robots, barrier_rad=self.pool_rad-0.5, seed=seed)  
        # Leaving a slight gap to prevent bots rounding outside detection zone of Zernike modes
        #Also, Training runs are reproducible if you use a seed


        self.actor_dim = 6          #observation dimensions
        self.critic_dim = 3
        self.central_query_dim = 1

        # Number of steps to propagate reward information
        self.n_step = 5

        # We use these queues so we can access old observations, actions, and rewards up to n_steps backward
        self.obs_queue = deque()
        self.actions_queue = deque()
        self.rewards_queue = deque()

        self.agent = SimpleCTDEAgent(actor_obs_dim=self.actor_dim, critic_obs_dim=self.critic_dim, central_query_dim=self.central_query_dim, seed=seed)

        
        self.max_neighbors = 6          #these two parameters put limits on how many neighbors robots can perceive
        self.sensing_range = 10.0
     
        self.max_n_robots = 10
        assert self.n_robots <= self.max_n_robots, "Error: N_robots is larger than the critic can observe!"
        
        self.reward_cap = 1.0              #prevent extremely large rewards during experiments when we move robots by hand

        self.actions = None         # Array of the most recent actions to be accessed by sim_step or real_step.

        self.rot_pos = None     # We store these as a rotationally invariant representation of the swarm.


        #Sensing noise to improve transfer from simulation to experiment
        self.sensing_noise_w = 0.0 #0.5
        self.sensing_noise_v = 0.0 #0.03
        self.sensing_noise_r = 0.0 #0.3

        # Tracking over an episode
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
        

        if(init_cond):
            init_randomness = 0.5

            #random COM, and then a ball around it
            angles = np.linspace(0, 2*np.pi, self.n_robots + 1) + self.rng.uniform(0, 2*np.pi)
            angles = angles[:-1]  # Remove duplicate final angle
            init_radius = ((self.n_robots+2)* self.radius / np.pi) * self.rng.uniform(1, 1+init_randomness, self.n_robots)  #adds some randomness to initial config
            offset_origin = np.ones((self.n_robots, 2)) * self.rng.uniform(-3.0, 3.0, 2)
                    
            pos = (init_radius[:, np.newaxis] * np.column_stack([np.cos(angles), np.sin(angles)])) + offset_origin
            vel = np.zeros((self.n_robots, 2))
            omega = self.rng.uniform(-2.0, 5.0, self.n_robots)      # Robots start with random angular velocities

            self.reset_physics(pos, vel, omega, reset_bound=self.pool_rad)

            self.rot_pos = self.pos.copy()

        self.run_poststep(learning=False, step=0)           # Initialize observations.


    def run_prestep(self, action_biases):
        """
        Calculates the actions and critic Q-values before we step the environment.
        Stores actions into self.actions.
        """

        actor_obs = self.obs_queue[-1]["actor_obs"].copy()                       # Fetch the most recent observations
        global_mask = self.obs_queue[-1]['global_mask'].copy()

        actions = self.agent.select_actions(
            actor_obs,
            global_mask,
            add_noise=False               #not adding gaussian noise to the actions anymore, one timestep isn't long enough to do anything
        )

        
        actions += action_biases
        actions = np.clip(actions, -1.0, 1.0)
        self.actions_queue.append(actions)              # Append to the running queue
                    

        critic_obs = self.obs_queue[-1]['critic_obs'].copy()
        central_query = self.obs_queue[-1]['central_query'].copy()

        Qval, neigh_latent = self.agent.estimate_Qvalue(          # Estimate Qvalue and critic latent of the actions we just computed
            critic_obs,
            central_query,
            global_mask,
            actions
        )

        self.actions = actions[global_mask]      # So we don't execute actions for nonexistent robots during simstep

        return Qval, neigh_latent


    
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

        pad_actor_obs = np.zeros((max_bots, self.actor_dim), dtype=np.float32)
        pad_critic_obs = np.zeros((max_bots, self.critic_dim), dtype=np.float32)

        #Before allowing the agents to make observations, rotate their observed coordinate system. This increases sample efficiency.
        self.rotate_coords()
        
        for i in range(n_bots):
            actor_obs, critic_obs = self.extract_individual_obs(i)
            #actor_obs = self.add_sensing_noise(next_actor_obs, next_mask)
            pad_actor_obs[i] = actor_obs
            pad_critic_obs[i] = critic_obs

        central_query, global_mask = self.extract_global_obs()

            
        self.obs_queue.append({
            "actor_obs": pad_actor_obs.copy(),
            "critic_obs": pad_critic_obs.copy(),
            "central_query": central_query.copy(),
            "global_mask": global_mask.copy()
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
        Reward CW velocity of the COM.
        """
        pos = (self.pos).copy()
        vel = (self.vel).copy()
       
        COM_pos = np.mean(pos, axis=0)
        COM_vel = np.mean(vel, axis=0)
       
        ang_mom = COM_pos[0] * COM_vel[1] - COM_pos[1] * COM_vel[0]     #cross product. CCW becomes a positive value, CW negative
   
        r_COM = np.linalg.norm(COM_pos)
        if(r_COM<1.0):
            az_speed=0
        else:
            az_speed = ang_mom / r_COM                # divide angular momentum by r to get azimuthal speed


        reward_sum = -2.0 * az_speed * self.dt             #scale this appropriately

        self.rewards_queue.append(reward_sum)    # Store the reward in this environment so run_poststep can access it

        return reward_sum

        

    # --------------------------------------------------
    # Observations
    # --------------------------------------------------

    def rotate_coords(self):
        """
        Rotate the coordinate system so the x-axis points towards the majority of bots.
        This makes any actions from the robots invariant to global rotation of coordinate system.
        Note, this gives bots some nonlocal information about the general shape of the swarm.
        """

        pos = self.pos.copy() 
        self.rot_pos = align_to_x_axis(pos, return_info=False)    


    def extract_individual_obs(self, robot_id):
        """
        Extract individual observation for a robot, both actor and critic. Since the task is rotationally invariant, we prerotate the coordinate system for better sample efficiency.
        
        Critic: Returns state of this robot (rx, ry, w).
        Actor: Returns relevant physical variables of this robot's surroundings. Use a coordinate system where x-axis points along negative theta-hat for this bot, and y-axis points along r-hat.
        For now, let's do P_x (mean x of neighbors within sensing range), D_wx (mean omega*y of neighbors within sensing range), and r (distance from center of pool)
        Uses numpy vectorization. Ensure this matches self.actor_dim and self.critic_dim.
        """

        rx = self.rot_pos[robot_id, 0]
        ry = self.rot_pos[robot_id, 1]
        w = self.omega[robot_id]

        #Critic:
        critic_obs = np.array([rx, ry, w], dtype=np.float32)

        # Actor:
        robot_rot_pos = self.rot_pos[robot_id]
        displacement = self.rot_pos - robot_rot_pos                 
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

        r = np.linalg.norm(robot_rot_pos)
        safe_r = max(r, 1e-6)

        # Local frame: x along -theta_hat, y along r_hat.
        r_hat = robot_rot_pos / safe_r
        neg_theta_hat = np.array([r_hat[1], -r_hat[0]], dtype=np.float32)

        num_neigh = len(indices)

        if num_neigh > 0:
            neigh_disp = displacement[indices]
            neigh_omega = self.omega[indices]

            neigh_x_local = neigh_disp @ neg_theta_hat
            neigh_y_local = neigh_disp @ r_hat

            P_x = np.mean(neigh_x_local)
            P_y = np.mean(neigh_y_local)
            D_wx = np.mean(neigh_omega * neigh_x_local)
            D_wy = np.mean(neigh_omega * neigh_y_local)
            neigh_frac = num_neigh / self.max_neighbors

            actor_obs = np.array([P_x, P_y, D_wx, D_wy, r, neigh_frac], dtype=np.float32)
        else:
            actor_obs = np.zeros(self.actor_dim, dtype=np.float32)


        return actor_obs, critic_obs
    


    
    def extract_global_obs(self):
        """
        Extract global observation for the centralized critic. 

        Returns
        -------
        central_query:
            r coord of COM.

        global_mask:
            True for real robots, False for padding. Order should be Trues up to n_robots, and then False.
        """

        pos = (self.pos).copy()

        COM_pos = np.mean(pos, axis=0)
        COM_r = np.linalg.norm(COM_pos)

        central_query = np.array([COM_r], dtype=np.float32)

        global_mask = np.zeros(self.max_n_robots, dtype=bool)
        global_mask[:self.n_robots] = True

        return central_query, global_mask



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
            og_obs["actor_obs"].copy(),     
            og_obs["critic_obs"].copy(),    
            og_obs["central_query"].copy(),              
            og_obs["global_mask"].copy(),

            self.actions_queue[0].copy(),

            next_obs["actor_obs"].copy(),                  # States n steps later
            next_obs["critic_obs"].copy(),    
            next_obs["central_query"].copy(),              
            next_obs["global_mask"].copy(),

            # n-step return information
            np.float32(n_step_return),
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






    #def add_sensing_noise(self, self_state, neighbors, mask):

    #     self_state = self_state.copy()
    #     neighbors = neighbors.copy()
                    
    #     self_state[0:2] += np.random.normal(0.0, self.sensing_noise_v, size=2)
    #     self_state[2] += np.random.normal(0.0,self.sensing_noise_w)
        
    #     valid = mask
    #     neighbors[valid, 0:2] += np.random.normal(0.0, self.sensing_noise_r,size=(valid.sum(), 2))
    #     neighbors[valid, 2:4] += np.random.normal(0.0, self.sensing_noise_v, size=(valid.sum(), 2))
    #     neighbors[valid, 4] += np.random.normal(0.0, self.sensing_noise_w, size=valid.sum())

    #     return self_state, neighbors
    
    
    
    