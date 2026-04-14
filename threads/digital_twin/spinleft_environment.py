import numpy as np
from gymnasium import spaces
import gymnasium as gym

from threads.digital_twin.physics_environment import PhysicsEnvironment
from threads.digital_twin.reward_interface import RewardInterface


class SpinLeft_Environment(PhysicsEnvironment, RewardInterface, gym.Env):     #gym helps define the action spaces
    def __init__(self, n_robots, seed=None):
        
        # Initialize physics
        PhysicsEnvironment.__init__(self, n_robots=n_robots)
        # Initialize Gym
        gym.Env.__init__(self)
        self.rng = np.random.default_rng(seed)   #training runs are now reproducible

        self.omega_max = 3.0
        self.responsivity = 0.2   #This is the maximum that omega can change at each step.

        # Observation for each robot: own x,y coordinates
        obs_dim_per_robot = 2   
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(n_robots, obs_dim_per_robot), dtype=np.float32)

        # Action: model outputs a value from -1 to 1
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(n_robots,), dtype=np.float32)

        #initial condition
        self.init_randomness = 1.0   #add random displacements to initial condition

        

    def reset(self):    #put the environment back in its initial state

        # Place robots close together around the origin, ensures they start as a cohesive group
        angles = np.linspace(0, 2*np.pi, self.n_robots + 1)
        angles = angles[:-1]  # Remove duplicate final angle
        init_radius = 2 * (self.n_robots * self.radius / np.pi) * self.rng.uniform(1, 1+self.init_randomness, self.n_robots)  #adds some randomness to initial config
        
        pos = init_radius[:, np.newaxis] * np.column_stack([np.cos(angles), np.sin(angles)])
        vel = np.zeros((self.n_robots, 2))
        omega = self.rng.uniform(0, self.omega_max, self.n_robots)      # Robots start with random angular velocities
        
        self.reset_physics(pos, vel, omega)


    def real_step(self, n_robots, pos, vel, omega, localr=False):      #directly update physics environment using known robot state from the real system
        self.n_robots = n_robots
        self.reset_physics(pos, vel, omega, reset_t=False)

        done = self.check_done()
        reward = self.compute_reward()
        
        if localr:
            local_rewards = self.compute_local_rewards()
            return reward, local_rewards, done
        else:
            return reward, done


    def sim_step(self, actions, localr = False):
        
        # Clip action and update omega
        actions = np.clip(actions, self.action_space.low, self.action_space.high)
        target_omega = 0.5 * (actions + 1.0) * self.omega_max                       #mapping model output to allowed omega values
        d_omega = np.clip(target_omega-self.omega,  -self.responsivity, self.responsivity)  #setting a maximum rate of change of omega

        self.omega = self.omega + d_omega # simple incremental update. Only allows omega values between 0 and the max

        # Advance physics
        self.step_physics()
        done = self.check_done()
        reward = self.compute_reward()
        
        if localr:
            local_rewards = self.compute_local_rewards()
            return reward, local_rewards, done
        else:
            return reward, done
    
    def compute_reward(self):
         return 0        #we aren't using global reward
    

    def compute_local_rewards(self):
        """
        Compute local reward for each robot. Reward robots for spinning faster on the right, and not spinning on the left.
        """
        local_rewards = np.zeros(self.n_robots)
        
        for i in range(self.n_robots):
            if(self.pos[i][0]>0):   #if x is greater than zero
                local_rewards[i] = self.omega[i]
            else:
                local_rewards[i] = -self.omega[i]
        
        return local_rewards

    

    def extract_local_observation(self, idx):
        """
        Extract local observation for a robot. Returns angular momentum distribution per sector, plus it's own angular velocity.
        """
        robot_pos = self.pos[idx]
        return np.array([robot_pos[0], robot_pos[1]])     #x,y coordinates

    
    def check_done(self):   
        return False        #just keep going as far as possible until times up




