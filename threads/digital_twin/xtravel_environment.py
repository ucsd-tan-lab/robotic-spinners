import numpy as np

from threads.digital_twin.physics_environment import PhysicsEnvironment
from threads.digital_twin.reward_interface import RewardInterface
from threads.digital_twin.utility_funcs import get_sector_counts
from scipy.spatial.distance import pdist, squareform
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


class XTravel_Environment(PhysicsEnvironment, RewardInterface):
    def __init__(self, n_robots, seed=None):
        
        # Initialize physics
        PhysicsEnvironment.__init__(self, n_robots=n_robots)
        
        self.rng = np.random.default_rng(seed)   #training runs are reproducible if you use a seed

        self.sensing_range = 10.0
        self.pool_rad = 12.0
        self.link_dist = 4.0

        
        num_angles = 8  #how fine is the angular resolution of robot's vision
        radii = np.array([2.5, 4.0]) 
        dtheta = 2 * np.pi / num_angles #dtheta shifts bins so that bin is centered on the target axis
        self.angle_bins = np.linspace(-np.pi + dtheta/2, np.pi + dtheta/2, num_angles + 1)
        self.r_bins = np.concatenate(([0], radii, [self.sensing_range])) 

        # Observation for each robot: Resolution of its vision, plus bot_omega
        self.obs_dim_per_robot = 2*(num_angles * (len(radii)+1)) + 1

        #initial condition
        self.init_randomness = 1.0  #add random displacements to initial condition

        

    def reset(self):
        """
        Put the environment back in its initial configuration.
        """
    
        # Place robots close together around the origin, ensures they start as a cohesive group
        angles = np.linspace(0, 2*np.pi, self.n_robots + 1) + self.rng.uniform(0, 2*np.pi)
        angles = angles[:-1]  # Remove duplicate final angle
        init_radius = (self.n_robots * self.radius / np.pi) * self.rng.uniform(1, 1+self.init_randomness, self.n_robots)  #adds some randomness to initial config

        pos = init_radius[:, np.newaxis] * np.column_stack([np.cos(angles), np.sin(angles)])
        vel = np.zeros((self.n_robots, 2))
        omega = self.rng.uniform(0, 3.0, self.n_robots)      # Robots start with random angular velocities
        
        self.reset_physics(pos, vel, omega)

    
    def real_step(self, n_robots, pos, vel, omega, fpow, theta, localr=False):
        """
        Directly update physics environment using known robot state from the real system. This is the alternative to sim_step when running real experiments.
        Returns rewards and boolean done.
        """

        self.n_robots = n_robots
        self.reset_physics(pos, vel, omega, fpow, theta, reset_t=False)           

        done = self.check_done()
        reward = self.compute_reward()
        
        if localr:
            local_rewards = self.compute_local_rewards()
            return reward, local_rewards, done
        else:
            return reward, done


    def sim_step(self, actions, localr = False):
        """
        Moves the simulation to the next timestep, using the given actions and the simulation physics.
        Returns rewards and boolean done.
        """
        
        # Clip action and update omega
        actions = np.clip(actions, -1.0, 1.0)
        self.fpow = 0.5 * (actions + 1.0)                        #mapping model output to fan powers between 0 and 1. Maybe more accurate would be non-instantaneous attraction
        
        # Advance physics
        self.step_physics()
        done = self.check_done()
        reward = self.compute_reward()
        
        if localr:
            local_rewards = self.compute_local_reward()
            return reward, local_rewards, done
        else:
            return reward, done
    

    # --------------------------------------------------
    # Rewards
    # --------------------------------------------------
    def compute_reward(self):
        """
        Reward movement in the x-direction. Global reward, given to all robots.
        """
        if(len(self.vel)>0):

            positions = (self.pos).copy()

            mean_velocity_x = np.mean(self.vel[:, 0])
            xreward = mean_velocity_x * self.dt * 5.0

            return xreward
        else:
            return 0.0
    

    def compute_local_rewards(self):
        """
        No local rewards for now.
        """
        return np.zeros(self.n_robots)

    


    def extract_local_observation(self, robot_id):
        """
        Extract local observation for a robot. Returns angular momentum distribution per sector, plus it's own angular velocity.
        """
        robot_pos = self.pos[robot_id]
        
        nearby_pos = []     #positions of nearby robots
        nearby_omega  = []   #omega of nearby robots
        #nearby_fpow = []

        for j in range(self.n_robots):
            if j == robot_id:
                continue
            displacement = self.pos[j] - robot_pos
            dist = np.linalg.norm(displacement)
            if dist <= (self.sensing_range+self.radius):
                nearby_pos.append(displacement)
                nearby_omega.append(self.omega[j])

        neighbor_wobs = get_sector_counts(nearby_pos, nearby_omega, self.radius, self.angle_bins, self.r_bins) #returns a vector representing the angular momentum in each sector

        neighbor_pobs = get_sector_counts(nearby_pos, np.ones_like(nearby_omega), self.radius, self.angle_bins, self.r_bins) #returns a vector representing the bot locations per sector
        
       
        return np.concatenate([neighbor_wobs, neighbor_pobs, [self.omega[robot_id]]])      # Bot is aware of its own omega

    def check_done(self):   
        return False        #just keep going as far as possible until times up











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
