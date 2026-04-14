from abc import ABC, abstractmethod


class RewardInterface(ABC):
    """
    Minimal interface that all environments with rewards must implement.
    """

    #reset() and step() are inherited from Gym

    @abstractmethod
    def compute_reward(self):
        pass

    @abstractmethod
    def check_done(self):
        pass

    # @abstractmethod                      I should add a global and local version
    # def _get_observation(self):
    #     pass
