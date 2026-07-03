from abc import ABC, abstractmethod


class RewardInterface(ABC):
    """
    Minimal interface that all environments with rewards must implement.
    """


    @abstractmethod
    def sim_step(self):
        """
        Should return an array of shape (n_robots) with their rewards, and boolean done.
        """
        pass

    @abstractmethod
    def real_step(self):
        pass

    @abstractmethod
    def reset(self):
        """
        Ensure that reset() doesn't initialize the sim with overlapping robots.
        """
        pass

    @abstractmethod
    def check_done(self):
        """
        Return a boolean.
        """
        pass

    @abstractmethod                     
    def extract_local_observation(self):
        pass
