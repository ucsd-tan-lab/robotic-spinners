import numpy as np

from threads.digital_twin.physics_environment import PhysicsEnvironment
from threads.digital_twin.reward_interface import RewardInterface
from threads.digital_twin.utility_funcs import get_sector_counts


class XTravel_Environment(PhysicsEnvironment, RewardInterface):
    def __init__(self, n_robots, seed=None):
        
        # Initialize physics
        PhysicsEnvironment.__init__(self, n_robots=n_robots)
        
        self.rng = np.random.default_rng(seed)   #training runs are now reproducible

        self.sensing_range = 10.0

        # Observation for each robot: 6 sectors
        self.obs_dim_per_robot = 10  

        num_angles = 10  #how fine is the angular resolution of robot's vision
        radii = np.array([])  #currently we don't care about distance
        dtheta = 2 * np.pi / num_angles #dtheta shifts bins so that bin is centered on the target axis
        self.angle_bins = np.linspace(-np.pi + dtheta/2, np.pi + dtheta/2, num_angles + 1)
        self.r_bins = np.concatenate(([0], radii, [self.sensing_range])) 

        #initial condition
        self.init_randomness = 0.5   #add random displacements to initial condition

        

    def reset(self):    #put the environment back in its initial state
        

        # Place robots close together around the origin, ensures they start as a cohesive group
        angles = np.linspace(0, 2*np.pi, self.n_robots + 1) + self.rng.uniform(0, 2*np.pi)
        angles = angles[:-1]  # Remove duplicate final angle
        init_radius = (self.n_robots * self.radius / np.pi) * self.rng.uniform(1, 1+self.init_randomness, self.n_robots)  #adds some randomness to initial config
        
        pos = init_radius[:, np.newaxis] * np.column_stack([np.cos(angles), np.sin(angles)])
        vel = np.zeros((self.n_robots, 2))
        omega = self.rng.uniform(0, self.omega_max, self.n_robots)      # Robots start with random angular velocities
        
        self.reset_physics(pos, vel, omega)

    
    def real_step(self, n_robots, pos, vel, omega, fpow, theta, smoothing=0.8, localr=False):      #directly update physics environment using known robot state from the real system

        if(self.n_robots == n_robots):
            smooth_pos = (smoothing * self.pos) + (1-smoothing) * pos
            smooth_vel = (smoothing * self.vel) + (1-smoothing) * vel
            smooth_omega = (smoothing * self.omega) + (1-smoothing) * omega

            self.reset_physics(smooth_pos, smooth_vel, smooth_omega, fpow, theta, reset_t=False)
        else:    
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
        if(len(self.vel)>0):
            mean_velocity_x = np.mean(self.vel[:, 0])
            reward = mean_velocity_x * self.dt
            return reward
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
        robot_omega = self.omega[robot_id]
        
        nearby_pos = []     #positions of nearby robots
        nearby_omega  = []   #omega of nearby robots

        for j in range(self.n_robots):
            if j == robot_id:
                continue
            displacement = self.pos[j] - robot_pos
            dist = np.linalg.norm(displacement)
            if dist <= (self.sensing_range+self.radius):
                nearby_pos.append(displacement)
                nearby_omega.append(self.omega[j])

        neighbor_obs = get_sector_counts(nearby_pos, nearby_omega, self.radius, self.angle_bins, self.r_bins) #returns a vector representing the angular momentum in each sector
        return neighbor_obs

    def check_done(self):   
        return False        #just keep going as far as possible until times up




