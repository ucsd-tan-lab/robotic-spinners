import threading
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import logging

from threads.digital_twin.simplified_agent import SimplifiedAgent
from threads.digital_twin.xtravel_environment import XTravel_Environment

logger = logging.getLogger(__name__)

class Real_Time_RL_Thread(threading.Thread):
    def __init__(self, robot_states, command_queue, shutdown_event, pool_cen_x, pool_cen_y, pool_scale):
        super().__init__()
        self._stop_event = shutdown_event
        self.robot_states = robot_states
        self.command_queue = command_queue

    
        self.dt = 0.1               #how long is each timestep. This should match the digital twin for best results
        self.log_every = 50
        self.device = "cpu"

        # Keep PyTorch from competing with app-level threads. Might not be necessary, haven't tested it
        torch.set_num_threads(1)


        self.env = XTravel_Environment(n_robots=0, seed=None)        #a digital twin of the simulation environment. Initialize with zero robots, we'll add to this over time
        
        #create simplified agent
        self.agent = SimplifiedAgent(obs_dim=self.env.obs_dim_per_robot, device=self.device, seed=None)
        
        # Load trained model (if provided)
        load_path = None #"threads/digital_twin/pth_files_twomeffbot_best.pth"
        if load_path is not None:
            logger.info(f"Loading model from {load_path}")
            self.agent.load(load_path)
        else:
            logger.info("Training from scratch")   

        # Training parameters
        self.max_episodes = 5
        self.score_averaging_window = 3
        self.steps_per_ep = 50
        self.global_rweight = 1.0
        self.local_rweight = 0.0            
        self.reward_cap = 1.0              #prevent extremely large rewards when we move robots by hand

        # Tracking
        self.episode_rewards = []
        self.avg_rewards = []
        self.best_avg_reward = 0.0

        self.robot_indices = []       #Translates server robot ids to the simulation data storage. E.g. if the ith entry in this list is 5, store robot#5's data in ith entry of simulation

        self.pool_xcenter = pool_cen_x  #camera calibration, robot radius=1, and pool center is origin. Do this for every experimentin main.py!
        self.pool_ycenter = pool_cen_y      #maybe should add a rotation factor here
        self.scale = pool_scale
        self.smoothing = 0.8


        #filesaving
        self.save_dir = 'xtravel_testing_csv'
        os.makedirs(self.save_dir, exist_ok=True)

    ###################################################################################
    
    
    
    
    def experiment_to_sim(self):
        """
        Transfers state data from the camera / server to the digital twin simulation.
        This requires converting from storage by robot_id to arrays of length n_robot. It handles the addition of new robots, or the removal of old ones
        Returns reward, n_robots, done, success. If success=False, something failed and everything is returned None.
        """        
        transfer_data = [None] * len(self.robot_indices)
                                                    
        robot_data = self.robot_states.get_all_robots()         #gets data for all robots from the server
        if not robot_data:
            time.sleep(self.dt)
            return None, None, None, False
        for robot, state in robot_data.items():
            if "position" not in state:
                logger.info(f"/nWARNING: Robot {robot} missing position data, skipping/n")
                return None, None, None, False
            
            bot_x, bot_y = state.get("position")
            bot_x = (bot_x-self.pool_xcenter) * self.scale
            bot_y = (bot_y-self.pool_ycenter) * self.scale
            bot_fpow = state.get("PWM", 0.0) / 255.0    #fan power is set between 0 and 1 in simulation
            bot_theta = state.get("angle", 0.0)         #current orientation of the robot

            try:
                index = self.robot_indices.index(robot)      #what is the index of this robot id?
                transfer_data[index] = np.array([bot_x, bot_y, bot_fpow, bot_theta])
            except ValueError:
                transfer_data.append(np.array([bot_x, bot_y, bot_fpow, bot_theta]))            #if this robot id hasn't been indexed yet, append data and give it an index
                self.robot_indices.append(robot)

        
        transfer_data, self.robot_indices = self.remove_nones(transfer_data, self.robot_indices)   #remove entries without any data, updating the lists appropriately
        if not transfer_data:
            logger.info(f"\nWARNING: No transfer data found! \n")
            time.sleep(self.dt)
            return None, None, None, False

        transfer_data = np.array(transfer_data)     
        n_robots = len(self.robot_indices)    #current number of robots
        pos = transfer_data[:, 0:2]          #slice only the x,y coorindates
        fpow = np.atleast_1d(np.squeeze(transfer_data[:, 2:3]))    #slice only fpow, and ensure the shape is a 1d array
        theta = np.atleast_1d(np.squeeze(transfer_data[:, 3:4]))    #slice only theta, and ensure the shape is a 1d array
        
        n_same = (n_robots == self.env.n_robots)    #did we add or remove a bot?
        if(n_same):
            last_pos = self.env.pos.copy()
            last_vel = self.env.vel.copy()
            last_omega = self.env.omega.copy()
            last_theta = self.env.theta.copy()
        else:
            last_pos = last_vel = last_omega = last_theta = None
        
        #appropriately smoothing the current state vectors
        pos, vel, omega, fpow, theta = self.calc_and_smooth(n_same, n_robots, pos, fpow, theta, last_pos, last_vel, last_omega, last_theta, self.smoothing, self.dt)
        
        reward, done = self.env.real_step(n_robots, pos, vel, omega, fpow, theta)
        return reward, n_robots, done, True
    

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
        plt.close()
        logger.info(f"Plot saved to {save_path}")


    

    @staticmethod
    def calc_and_smooth(n_same, n_robots, pos, fpow, theta, last_pos, last_vel, last_omega, last_theta, smoothing, dt):
        """
        Given data from the camera, calculate rates like velocity and omega, and appropriately smooth out camera noise.
        """
        
        if(n_same):
            vel = (pos - last_pos) / dt   #calculate parameters that aren't directly measured. Pos is current, last_pos was previous
            dtheta = (theta - last_theta + np.pi) % (2 * np.pi) - np.pi           #necessary for wrapping around circle.
            omega = dtheta / dt

            smooth_pos = (smoothing * last_pos) + (1-smoothing) * pos
            smooth_vel = (smoothing * last_vel) + (1-smoothing) * vel
            smooth_omega = (smoothing * last_omega) + (1-smoothing) * omega         #not smoothing theta because of issues with wrapping around circle
            return smooth_pos, smooth_vel, smooth_omega, fpow, theta
        else:
            vel = np.zeros((n_robots,2))        #fallback if n_robots changed during the last step.
            omegas = np.zeros(n_robots)
            return pos, vel, omegas, fpow, theta

    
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
    
   
    



####################################################################################################################################

    def run(self):
        """
        Training loop that is run when this thread is activated.
        """
        for episode in range(self.max_episodes):  # iterate through training episodes
            if self._stop_event.is_set():
                break
            
            episode_reward = 0  # tracking, last_observations of all the robots and last_actions of all the bots let us see the rewards we get at the next step as a result of our actions
            ep_actor_losses = 0.0
            ep_actor_updates = 0
            ep_critic_losses = 0.0
            ep_critic_updates = 0
            last_self_state_list = None     
            last_neighbors_list = None
            last_mask_list = None
            last_actions = None

            for step in range(self.steps_per_ep):

                reward, n_robots, done, store = self.experiment_to_sim()     #updates the current states into the sim environment, and calculates reward. Smoothing reduces noisy camera measurements
                if(store==False):
                    time.sleep(self.dt) 
                    continue

                reward = reward
                reward = np.clip(reward, -self.reward_cap, self.reward_cap)
                episode_reward += reward

                #Store transitions for each robot with global and local reward
                if((last_self_state_list is not None) and (len(last_self_state_list) == n_robots)):     #only store transitions if every robot has previous observations
                    for i in range(n_robots):
                        next_self_state, next_neighbors, next_mask = self.env.extract_local_observation(i)
                        robot_reward = reward
                        self.agent.store_transition(
                            last_self_state_list[i],
                            last_neighbors_list[i],
                            last_mask_list[i],
                            actions[i],
                            robot_reward, 
                            next_self_state,
                            next_neighbors,
                            next_mask,
                            done
                        )

                
                # Update agent
                if len(self.agent.replay_buffer) >= (self.agent.batch_size*100):
                    update_actor = (step%3==0)  #helps instabilities of actor exploiting critic
                    
                    # Option to update multiple times per step for better sample efficiency
                    for _ in range(1):
                        a_loss, c_loss = self.agent.update(update_actor)
                        if a_loss is not None:
                            ep_actor_losses += a_loss      # Just tracking actor and critic losses over the episode
                            ep_actor_updates += 1
                        ep_critic_losses += c_loss
                        ep_critic_updates += 1

                if done:
                    break


                #prep for next timestep
                actions = []                # each bot selects it's own action using a decentralized actor
                current_self_state_list = []     # these lists store info about each robot at this timestep.
                current_neighbors_list = []
                current_mask_list = []
                
                for i in range(n_robots):

                    self_state, neighbors, mask = self.env.extract_local_observation(i)
                    self_state, neighbors = self.add_sensing_noise(self_state, neighbors, mask)
    
                    current_self_state_list.append(self_state)
                    current_neighbors_list.append(neighbors)
                    current_mask_list.append(mask)
                    
                    action = self.agent.select_action(self_state, neighbors, mask, add_noise=False, noise_scale=0.1)
                    actions.append(action)
                    pwm = self._action_to_pwm(action)
                    robot = self.robot_indices[i]
                    self.command_queue.put({"target": robot, "PWM": pwm})

    
                last_self_state_list = current_self_state_list    
                last_neighbors_list = current_neighbors_list
                last_mask_list = current_mask_list
                last_actions = actions

                if step % self.log_every == 0:
                    for i, pos in enumerate(self.env.pos):   #iterate over position of each robot
                        logger.info(
                                f"\n[RL] robot={self.robot_indices[i]} x={pos[0]:.3f} y={pos[1]:.3f} pwm={self.env.fpow[i]*255.0} "
                                f"action={last_actions[i]:.3f} omega={self.env.omega[i]}  reward={reward:.2f} buffer={len(self.agent.replay_buffer)} \n"
                            )  

                time.sleep(self.dt)    #give cpu back to other threads until next timestep

            self.episode_rewards.append(episode_reward)
            avg_reward = float(np.mean(self.episode_rewards[-self.score_averaging_window:]))
            self.avg_rewards.append(avg_reward)

            if avg_reward > self.best_avg_reward:
                self.best_avg_reward = avg_reward
                save_path = f"./{self.save_dir}/_ep{episode}.pth"
                self.agent.save(save_path)

            avg_actor_loss = (ep_actor_losses / ep_actor_updates) if (ep_actor_updates > 0) else 0.0
            avg_critic_loss = (ep_critic_losses / ep_critic_updates) if (ep_critic_updates > 0) else 0.0

            logger.info(
                f"\n\n ######################################### Episode: {episode}\n episode_reward: {episode_reward:.2f}"
                f"avg_reward({self.score_averaging_window}): {avg_reward:.2f}"
                f"Avg Actor Loss: {avg_actor_loss:6.4f} | Avg Critic Loss: {avg_critic_loss:6.4f} \n\n"
            )

        
        self.plot_training_progress()               #if the code reaches here, all threads crash so just be aware. Must be an issue with the thread ending and not being resolved properly?
        self._stop_event.set()




    def generate_trajectories(self, save_path='training_trajs.npz'):
        """
        Tests the current model and saves trajectories as a npz file. Might crash if n_robots changes during the test. 
        Useful for debugging. If this gives the same looking videos as from csv_to_vids, the digital twin is getting the correct robot states as inputs.
        """
        
        init_nrobots = self.env.n_robots
        logger.info(f"Generating trajectories with {init_nrobots} robots!!!!!!!!!!")

        # Record history
        pos_history = []
        com_history = []
        omega_history = []
        fpow_history = []
        theta_history = []
        ep_rewards = []

        if self._stop_event.is_set():
            return
        
        self.env.reset()   #reset the environment 

        for step in range(self.steps_per_ep):

            reward, n_robots, done, store = self.experiment_to_sim()     #updates the current states into the sim environment, and calculates reward. Smoothing reduces noisy camera measurements
                                                                                            #done shouldn't ever be true in experiments
            if(store==False or self.env.n_robots != init_nrobots):
                logger.info("Something went wrong, or n_robots changed. Ending test!")                                                          
                return      #if anything went wrong, end test
        
            reward = reward * self.reward_scale
            if(reward > self.reward_cap):
                reward = self.reward_cap
            elif(reward < -self.reward_cap):
                reward = -self.reward_cap

            pos_history.append(self.env.pos.copy())
            com_history.append(np.mean(self.env.pos, axis=0))
            omega_history.append(self.env.omega.copy())
            fpow_history.append(self.env.fpow.copy())
            theta_history.append(self.env.thetas.copy())
            ep_rewards.append(reward)           

            #each bot selects it's own action using a decentralized actor

            for i in range(n_robots):
                self_state, neighbors, mask = self.env.extract_local_observation(i)
                action = self.agent.select_action(self_state, neighbors, mask, add_noise=False, noise_scale=0.1)
                pwm = self._action_to_pwm(action)                           #we don't need to store this in fpows right now, this will happen when experiment_to_sim is called
                robot = self.robot_indices[i]
                self.command_queue.put({"target": robot, "PWM": pwm})
                   

            if step % self.log_every == 0:
                for i, pos in enumerate(self.env.pos):   #iterate over position of each robot
                    logger.info(
                            f"\nTESTING:\n[RL] robot={self.robot_indices[i]} x={pos[0]:.3f} y={pos[1]:.3f} pwm={self.env.fpow[i]*255.0} "
                            f"reward={reward:.2f} \n"
                        )  

            time.sleep(self.dt)    #give cpu back to other threads until next timestep

        # Save history data for later analysis
        np.savez(save_path, pos_hist=pos_history, com_hist=com_history, omega_hist=omega_history, fpow_hist=fpow_history, theta_hist=theta_history, rewards_hist=ep_rewards, frame_dt=self.dt)
        print(f'Saved trajectories to {save_path}')
        return
    
    