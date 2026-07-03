import numpy as np
import numpy as np
from scipy.spatial.distance import cdist

from threads.digital_twin.physics_environment import PhysicsEnvironment
from threads.digital_twin.reward_interface import RewardInterface


class XTravelEnvironment(PhysicsEnvironment, RewardInterface):
    def __init__(self, n_robots, seed=None):
        
        # Initialize physics
        PhysicsEnvironment.__init__(self, n_robots=n_robots)
        
        self.rng = np.random.default_rng(seed)   #training runs are reproducible if you use a seed

        
        self.pool_rad = 12.0
        self.link_dist = 4.0
        
        self.max_neighbors = 6          #these two parameters put limits on how many neighbors robots can perceive
        self.sensing_range = 10.0

        #initial condition
        self.init_randomness = 1.0  #add random displacements to initial condition

        #Episode tracking
        self.steps_per_ep = 0
        self.current_step = 0

        

    def reset(self, steps_per_ep):
        """
        Reset the environment, including the max number of steps in an episode.
        Also handle the initial conditions of the robots.
        """

        self.steps_per_ep = steps_per_ep
        self.current_step = 0

        #Completely random intial configuration. Don't need to worry about overlaps because physics will immediately separate them.
        L = np.sqrt(self.n_robots - 1) * 5.0     #giving bots a reasonable amount of space
        pos = self.rng.uniform(L/2.0, L/2.0, (self.n_robots, 2))
        vel = self.rng.uniform(-0.0, 0.0, (self.n_robots, 2))
        omega = self.rng.uniform(-3.0, 3.0, self.n_robots)
    
        # Place robots close together around the origin, ensures they start as a cohesive group
        # angles = np.linspace(0, 2*np.pi, self.n_robots + 1) + self.rng.uniform(0, 2*np.pi)
        # angles = angles[:-1]  # Remove duplicate final angle
        # init_radius = (self.n_robots * self.radius / np.pi) * self.rng.uniform(1, 1+self.init_randomness, self.n_robots)  #adds some randomness to initial config
        # pos = init_radius[:, np.newaxis] * np.column_stack([np.cos(angles), np.sin(angles)])
        # vel = np.zeros((self.n_robots, 2))
        # omega = self.rng.uniform(0, 3.0, self.n_robots)      # Robots start with random angular velocities

        
        self.reset_physics(pos, vel, omega, r_bound=5.0)
        

    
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
        rewards = (np.ones(self.n_robots) * global_reward) + local_rewards
        
        self.current_step += 1
        return rewards, done


    def sim_step(self, actions):
        """
        Moves the simulation to the next timestep, using the given actions and the simulation physics.
        Returns rewards and boolean done.
        """
        
        # Clip action and update fan powers
        actions = np.clip(actions, -1.0, 1.0)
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
    def compute_global_reward(self):
        """
        Reward movement in the x-direction. Global reward, given to all robots.
        """
        if(len(self.vel)>0):

            mean_velocity_x = np.mean(self.vel[:, 0])
            xreward = mean_velocity_x * self.dt * 5.0

            return xreward
        else:
            return 0.0
    

    

    def compute_local_rewards(self):        
        """
        Reward only applies to robots within your sensing range, 
        helps assign credit when groups separate.
        Returns a numpy array of rewards, one for each robot.
        """
        n_robots = len(self.vel)
        if n_robots == 0:
            return np.array([], dtype=float)

        dist_matrix = cdist(self.pos, self.pos, metric='euclidean')
        within_range = dist_matrix <= self.sensing_range        #boolean mask

        x_velocities = self.vel[:, 0]
        neighbor_counts = np.sum(within_range, axis=1)
        
        sum_neighbor_x_vel = np.dot(within_range, x_velocities)
        mean_local_velocity_x = sum_neighbor_x_vel / neighbor_counts        # Calculate the mean (neighbor_counts will always be >= 1 because a robot senses itself)

        local_rewards = mean_local_velocity_x * self.dt * 5.0

        return local_rewards

    

    def extract_local_observation(self, robot_id):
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
