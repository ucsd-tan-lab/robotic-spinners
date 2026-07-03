import numpy as np
from scipy.spatial.distance import pdist, squareform
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
import numpy as np

from threads.digital_twin.physics_environment import PhysicsEnvironment
from threads.digital_twin.reward_interface import RewardInterface
from threads.digital_twin.utility_funcs import align_to_x_axis, punish_identical_fpow

class AssemblyEnvironment(PhysicsEnvironment, RewardInterface):
    def __init__(self, n_robots, seed=None):
        
        # Initialize physics
        PhysicsEnvironment.__init__(self, n_robots=n_robots, seed=seed)

        self.rot_pos = None     # We store these as a rotationally invariant representation of the physics.
        self.rot_vel = None      # When  rotate_coords() is called, these will be calculated.
        
        self.rng = np.random.default_rng(seed)   #training runs are reproducible if you use a seed

        
        self.pool_rad = 12.0
        self.link_dist = 4.0
        
        self.max_neighbors = 5          #these two parameters put limits on how many neighbors robots can perceive
        self.sensing_range = 24.0       #they can see everyone for now

        #initial condition
        self.init_randomness = 2.5  #add random displacements to initial condition

        #tracking
        self.steps_per_ep = 0
        self.current_step = 0
        self.last_rewards = None        #these are stored in consecutive steps for the reward function
        self.group_labels = None
        

    def reset(self, steps_per_ep):
        """
        Reset the environment, including the max number of steps in an episode.
        Also handle the initial conditions of the robots.
        """

        self.steps_per_ep = steps_per_ep
        self.current_step = 0

        #Completely random intial configuration.
        # L = np.sqrt(self.n_robots - 1) * 5.0     #giving bots a reasonable amount of space
        # pos = self.rng.uniform(-L/2.0, L/2.0, (self.n_robots, 2))
        # vel = self.rng.uniform(-0.1, 0.1, (self.n_robots, 2))
        # omega = self.rng.uniform(-3.0, 3.0, self.n_robots)

        #random COM, and then a ball around it
        angles = np.linspace(0, 2*np.pi, self.n_robots + 1) + self.rng.uniform(0, 2*np.pi)
        angles = angles[:-1]  # Remove duplicate final angle
        init_radius = (self.n_robots * self.radius / np.pi) * self.rng.uniform(1, 1+self.init_randomness, self.n_robots)  #adds some randomness to initial config
        #offset_origin = np.ones((self.n_robots, 2)) * self.rng.uniform(-4.0, 4.0, 2)
        
        pos = (init_radius[:, np.newaxis] * np.column_stack([np.cos(angles), np.sin(angles)])) #+ offset_origin
        vel = np.zeros((self.n_robots, 2))
        omega = self.rng.uniform(-2.0, 5.0, self.n_robots)      # Robots start with random angular velocities

        
        self.reset_physics(pos, vel, omega)
        
        self.rot_pos = self.pos.copy()
        self.rot_vel = self.vel.copy()
        self.last_rewards = None
        self.group_labels = None

    def rotate_coords(self):
        """
        Rotate the coordinate system so the x-axis points towards the majority of bots.
        This makes any actions from the robots invariant to global rotation of coordinate system.
        Note, this gives bots some nonlocal information about the general shape of the swarm.
        """

        pos = self.pos.copy() 
        vel = self.vel.copy()
        self.rot_pos, Rmatrix = align_to_x_axis(pos, return_info=True)
        self.rot_vel = vel @ Rmatrix.T

    
    def real_step(self, n_robots, pos, vel, omega, fpow, theta):
        """
        Directly update physics environment using known robot state from the real system. This is the alternative to sim_step when running real experiments.
        Returns rewards and boolean done.
        """

        self.n_robots = n_robots
        self.reset_physics(pos, vel, omega, fpow, theta, reset_t=False)           
        done = self.check_done()
        
        global_reward = self.compute_global_reward()
        local_rewards = self.compute_local_rewards()
        rewards = (np.ones(n_robots) * global_reward) + local_rewards
        
        self.current_step += 1
        return rewards, done
        


    def sim_step(self, actions):
        """
        Moves the simulation to the next timestep, using the given actions and the simulation physics.
        The input actions should be on [-1, 1]. Returns rewards and boolean done.
        """
        self.fpow = 0.5 * (actions + 1.0)                        #mapping model output to fan powers between 0 and 1.
        
        # Advance physics
        self.step_physics()
        done = self.check_done()
        
        global_reward = self.compute_global_reward()
        local_rewards = self.compute_local_rewards()
        rewards = (np.ones(self.n_robots) * global_reward) + local_rewards

        self.current_step += 1
        return rewards, done
    

    # --------------------------------------------------
    # Rewards
    # --------------------------------------------------
    def compute_local_rewards(self):
        """
        Assign rewards to groups of robots. Give larger rewards to bigger groups and to groups that form chains.
        Also assign a punishment for moving towards the pool edge.
        """
        positions = (self.pos).copy()
        dists = squareform(pdist(positions))     # Pairwise distance matrix

        adjacency = (dists <= self.link_dist) & (dists > 0)      # Adjacency: 1 if within link_dist (excluding self-connections)
        graph = csr_matrix(adjacency)    # Convert to sparse graph
        n_components, labels = connected_components(csgraph=graph, directed=False)  # Find connected components
        self.group_labels = labels.copy()       #store this so we can use it for robot observations
        

        rewards = np.zeros(self.n_robots)
        # Iterate over unique groups
        for g in np.unique(labels):
            mask = (labels == g)
            g_pos = positions[mask].copy()      #group positions

            #max_r = self.pool_rad - 4.0     #do not get within 2 diameters of the edge
            #sq_distances = np.sum(g_pos**2, axis=1)
            # If distance > max_r^2, compute difference; else 0. Then sum them up.
            #g_penalty = np.sum(np.clip(sq_distances - max_r**2, 0, 16))      #Penalty increases as bot gets close to the edge. Clip ensures penalty is zero within safe region, but doesn't blow up forever when you're outside.

            COM = np.mean(g_pos, axis=0)
            g_pos = g_pos - COM         #put origin at COM, so align_to_x_axis finds the direction in which this group most extends

            rotpos = align_to_x_axis(g_pos)
            g_reward = np.sum(np.abs(rotpos)[:,0])      #reward long extension in this direction
            
            rewards[mask] = g_reward #- g_penalty

        
        # distances = np.linalg.norm(positions, axis=1)
        # deltd = (distances - 5*np.ones(self.n_robots)) * (distances - 5*np.ones(self.n_robots))     #reward being 5 units from center
        # rewards = np.ones(self.n_robots) * (-1.0 * np.sum(deltd))

        if(self.last_rewards is not None):
            r_diff = rewards - self.last_rewards        # Important: reward actions that improve the situation, instead of just rewarding good positions. Otherwise, bots learn from arbitrary intiial conditions.
        else:
            r_diff = np.zeros(self.n_robots)

        #r_diff -= punish_identical_fpow(self.fpow)      #punish overly uniform fan powers, encouraging diversity
        
        self.last_rewards = rewards
        return r_diff



    

    def compute_global_reward(self):        
        """
        No global rewards for this environment.
        """
        return 0.0

    

    def extract_local_observation(self, robot_id):
        """
        Extract local observation for a robot. Returns self_state (rx,ry, vx, vy, omega, dist from edge), state of each neighbor (rel_rx, rel_ry, vx, vy, omega), and a mask to handle fewer than max_neighbors being sensed.
        Uses numpy vectorization.
        """

        rx = self.rot_pos[robot_id, 0]
        ry = self.rot_pos[robot_id, 1]

        self_state = np.array([
            rx,
            ry,
            self.rot_vel[robot_id, 0],          #vx
            self.rot_vel[robot_id, 1],          #vy
            self.omega[robot_id],           #omega
            self.pool_rad - np.sqrt(rx**2 + ry**2)  #dist from edge
        ], dtype=np.float32)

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

        neighbor_states = np.zeros((self.max_neighbors, 5), dtype=np.float32)

        mask = np.zeros(self.max_neighbors, dtype=bool)
        n = len(indices)

        if n > 0:
            neighbor_states[:n, 0:2] = displacement[indices]
            neighbor_states[:n, 2:4] = self.rot_vel[indices]
            neighbor_states[:n, 4] = self.omega[indices]

            mask[:n] = True

        return self_state, neighbor_states, mask
    
    
    
    
    def check_done(self):
        """
        Episodes aren't terminated early for this environment.
        """ 
        return (self.current_step >= self.steps_per_ep)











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
