from threads.digital_twin.physics_environment import PhysicsEnvironment
from abc import ABC, abstractmethod
import numpy as np


class RLEnvironment(PhysicsEnvironment, ABC):
    """
    Parent class that all environments with reinforcement learning must implement, in order to be successfully run by train_swarm.py.
    The typical order of operations during a step is:
        Prestep:
            1. Compute actions
            2. Estimate critic Q-values.
        Step:
            3. Sim_step or real_step
        Poststep:
            4. Calculate and store reward
            5. Extract next_observations
            6. Store transitions and update agent.
            7. Store next_observations --> current_observations before repeating.


    This class is a child of PhysicsEnvironment, which handles storing all positions, velocities, etc. and running simulation.
    """


    def __init__(self, n_robots, barrier_rad=None, experiment=False, seed=None):
        """
        Child classes must have these properties:
            current_step, actions
        """

        # Initialize physics
        super().__init__(n_robots=n_robots, barrier_rad=barrier_rad, experiment=experiment, seed=seed)

        self.done = False                   # Every environment will run until it sets done=True       
        self.current_step = 0               # Every environment tracks nunber of steps.


    def reset(self, n_robots, steps_per_ep):
        """
        Reset the environment, including n_robots and the max number of steps in an episode.
        If n_robots=None, just keep it the same.
        
        The subclass must also have a reset() function, which should call super().reset(),
        which should reset initial conditions of the robots if init_cond=True,
        and populate the first observation.
        """

        self.done = False
        
        if n_robots is not None:
            self.n_robots = n_robots
        
        assert self.n_robots <= self.max_n_robots, "Error: N_robots is larger than the max!"
        
        self.steps_per_ep = steps_per_ep
        self.current_step = 0


    @abstractmethod
    def run_prestep(self, action_biases):
        """
        Calculates the actions and critic Q-values before we step the environment.
        Each child class must store the actions each step into self.actions, so that sim_step and extract_pwm can access it.
        """
        pass


    def extract_pwm(self):
        """
        Returns the correct pwm values to the server can update the real robots.
        """
        actions = np.asarray(self.actions)
        scaled = (actions + 1.0) * 0.5
        pwm = np.clip(np.round(scaled * 255.0), 0, 255).astype(int)
        return pwm
        

    def sim_step(self):
        """
        Moves the simulation to the next timestep, using the given actions and the simulation physics.
        Return scalar reward for the entire swarm.
        """
        actions = self.actions
        assert (np.min(actions) >= -1.0 and np.max(actions) <= 1.0), "Actions weren't clipped properly!"

        self.fpow = 0.5 * (actions + 1.0)                        #mapping model output to fan powers between 0 and 1.
        
        # Advance physics
        self.step_physics()
        self.check_done()
        
        total_reward = self.compute_total_reward()      # This function is specific to child class, but will always return a scalar
        
        self.current_step += 1
        return total_reward


    def real_step(self, n_robots, pos, vel, omega, fpow, theta):
        """
        Directly update physics environment using known robot state from the real system. This is the alternative to sim_step when running real experiments.
        Return scalar reward for the entire swarm, and boolean done.
        """

        self.n_robots = n_robots
        self.reset_physics(pos, vel, omega, fpow, theta, reset_t=False)           
        self.check_done()
        
        total_reward = self.compute_total_reward()
        
        self.current_step += 1
        return total_reward

    @abstractmethod
    def run_poststep(self, action_biases):
        """
        Stores rewards, extracts next observations, stores transitions and updates agent, 
        and finally moves next observations to current observations before the cycle repeats.
        """
        pass

    

    @abstractmethod
    def compute_total_reward(self):
        """
        Must return the scalar total reward for the swarm at this timestep.
        In the child class, a rewards property should store the rewards (and handle if there are also local rewards).
        """
        pass


    @abstractmethod
    def check_done(self):
        """
        Return a boolean.
        """
        pass


    


###########################################################################

    @abstractmethod
    def extract_individual_obs(self):
        """
        This will be contained within the environment and isn't accessed by train_swarm.py, but we'll use this naming convention to keep things neat.
        """
        pass

    @abstractmethod
    def extract_global_obs(self):
        """
        This will be contained within the environment and isn't accessed by train_swarm.py, but we'll use this naming convention to keep things neat.
        """
        pass
