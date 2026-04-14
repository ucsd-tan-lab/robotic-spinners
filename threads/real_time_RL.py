import threading
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import logging

from threads.digital_twin.simplified_agent import SimplifiedAgent
from threads.digital_twin.spinleft_environment import SpinLeft_Environment

logger = logging.getLogger(__name__)

class Real_Time_RL_Thread(threading.Thread):
    def __init__(self, robot_states, command_queue, shutdown_event):
        super().__init__()
        self._stop_event = shutdown_event
        self.robot_states = robot_states
        self.command_queue = command_queue

    
        self.loop_sleep_s = 0.1
        self.train_every = 10
        self.log_every = 50
        self.device = "cpu"

        # Keep PyTorch from competing with app-level threads.
        torch.set_num_threads(1)


        self.env = SpinLeft_Environment(n_robots=0, seed=None)        #a digital twin of the simulation environment. Initialize with zero robots, we'll add to this over time
        
        #create simplified agent
        self.agent = SimplifiedAgent(obs_dim=2, hidden_dim=16, device=self.device, seed=None)
        
        # ---- LOAD TRAINED MODEL (if provided) ----
        load_path = None
        if load_path is not None:
            logger.info(f"Loading model from {load_path}")
            self.agent.load(load_path)
        else:
            logger.info("Training from scratch")   

        # Training parameters
        self.max_episodes = 50
        self.score_averaging_window = 5
        self.max_steps_per_episode = 100
        self.global_rweight = 0.0
        self.local_rweight = 1.0

        # Tracking
        self.episode_rewards = []
        self.avg_rewards = []
        self.best_avg_reward = float('-inf')
        self.best_episode = None

        self.robot_indices = []       #Translates server robot ids to the simulation data storage. E.g. if the ith entry in this list is 5, store robot#5's data in ith entry of simulation


        #filesaving
        self.save_dir = 'spinleft_realtest'
        os.makedirs(self.save_dir, exist_ok=True)

    
    def plot_training_progress(self, save_path='training_progress.png'):
        """
        Plot episode rewards over time
        """
        plt.figure(figsize=(10, 5))
        plt.plot(self.episode_rewards, alpha=0.3, label='Episode reward')
        plt.plot(self.avg_rewards, color='red', label='Average reward')
        plt.xlabel('Episode')
        plt.ylabel('Reward')
        plt.title('Training Progress')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.show()
        logger.info(f"Plot saved to {save_path}")

    
    @staticmethod
    def _action_to_pwm(action):
        scaled = (float(action) + 1.0) * 0.5
        return int(np.clip(round(scaled * 255.0), 0, 255))
    
    @staticmethod
    def remove_nones(list1, list2):
        filtered_pairs = [(x, y) for x, y in zip(list1, list2) if x is not None] 
        if not filtered_pairs:
            return [], []
        new_list1, new_list2 = zip(*filtered_pairs)
        return list(new_list1), list(new_list2)
    

    def run(self):
        for episode in range(self.max_episodes):  # iterate through training episodes
            if self._stop_event.is_set():
                break

            self.env.reset()   #reset the environment
            
            episode_reward = 0  # tracking, last_obs and last_actions let us see the rewards we get at the next step as a result of our actions
            last_obs = None
            last_actions = None

            for step in range(self.max_steps_per_episode):


                transfer_data = [None] * len(self.robot_indices)    #The next 30 or so lines are transferring swarm state for the digital twin, and we need to convert from storage by robot_id, to arrays of length n_robot. It handles the addition of new robots, or the removal of old ones
                                                    
                robot_data = self.robot_states.get_all_robots()         #gets data for all robots from the server
                if not robot_data:
                    time.sleep(self.loop_sleep_s)
                    continue
                for robot, state in robot_data.items():
                    if "position" not in state:
                        logger.info(f"\nWARNING: Robot {robot} missing position data, skipping\n")
                        continue
                    x, y = state.get("position")

                    omega = state.get("PWM", 0.0) / 255.0    #this is a crude approximation of omega, I'll fix this later. 0.0 handles case where PWM is not found

                    try:
                        index = self.robot_indices.index(robot)      #what is the index of this robot id?
                        transfer_data[index] = np.array([x+0.8,y,omega])
                    except ValueError:
                        transfer_data.append(np.array([x+0.8,y,omega]))            #if this robot id hasn't been indexed yet, append data and give it an idnex
                        self.robot_indices.append(robot)

                
                transfer_data, self.robot_indices = self.remove_nones(transfer_data, self.robot_indices)   #remove entries without any data, updating the lists appropriately
                if not transfer_data:
                    logger.info(f"\nWARNING: No transfer data found! \n")
                    time.sleep(self.loop_sleep_s)
                    continue

                transfer_data = np.array(transfer_data)     

                n_robots = len(self.robot_indices)    #current number of robots
                
                pos = transfer_data[:, 0:2]          #slice only the x,y coorindates
                vel = np.zeros((n_robots, 2))
                omegas = np.atleast_1d(np.squeeze(transfer_data[:, 2:3]))    #slice only omegas, and ensure the shape is a 1d array

                reward, local_rewards, done = self.env.real_step(n_robots, pos, vel, omegas, localr=True)     #updates the current states into the sim environment, and calculates reward
                episode_reward += float(np.sum(local_rewards))

                # Store transitions for each robot with global and local reward
                if((last_obs is not None) and (len(last_obs) == n_robots)):     #only store transitions if every robot has previous observations
                    for i in range(n_robots):
                        next_local_obs = self.env.extract_local_observation(i)
                        robot_reward = reward * self.global_rweight + local_rewards[i] * self.local_rweight

                        self.agent.store_transition(last_obs[i], last_actions[i], robot_reward, next_local_obs, done)

                
                # Update agent
                if len(self.agent.replay_buffer) >= self.agent.batch_size:
                    # Update multiple times per step for better sample efficiency
                    for _ in range(2):  # Update twice per step
                        self.agent.update()

                if done:
                    break


                #prep for next timestep
                #each bot selects it's own action using a decentralized actor
                actions = []
                observations = []
                for i in range(n_robots):
                    robot_obs = self.env.extract_local_observation(i)
                    action = self.agent.select_action(robot_obs)
                    pwm = self._action_to_pwm(action)
                    robot = self.robot_indices[i]
                    self.command_queue.put({"target": robot, "PWM": pwm})   
                    actions.append(action)
                    observations.append(robot_obs)
    
                last_obs = observations
                last_actions = actions

                metrics = None
                if step % self.train_every == 0:
                    metrics = self.agent.update()

                if step % self.log_every == 0:
                    for i, pos in enumerate(self.env.pos):   #iterate over position of each robot
                        logger.info(
                                f"[RL] robot={self.robot_indices[i]} x={pos[0]:.3f} y={pos[1]:.3f} pwm={self.env.omega[i]*255.0} "
                                f"action={last_actions[i]:.3f}  reward={local_rewards[i]:.2f} buffer={len(self.agent.replay_buffer)} "
                            )  
                    if metrics is not None:
                        pass

                time.sleep(self.loop_sleep_s)    #give cpu back to other threads until next timestep

            self.episode_rewards.append(episode_reward)
            avg_reward = float(np.mean(self.episode_rewards[-self.score_averaging_window:]))
            self.avg_rewards.append(avg_reward)

            if avg_reward > self.best_avg_reward:
                self.best_avg_reward = avg_reward
                self.best_episode = episode

            logger.info(
                f"episode: {episode} episode_reward: {episode_reward:.2f} "
                f"avg_reward({self.score_averaging_window}): {avg_reward:.2f}"
            )

        self._stop_event.set()