import threading
import time
import numpy as np
import torch
import matplotlib.pyplot as plt
import os
import logging

#from threads.digital_twin.Environments.circulate_CTDE_environment import CirculateCTDEEnvironment
from threads.digital_twin.Environments.chains_CTDE_environment import ChainsCTDEEnvironment

logger = logging.getLogger(__name__)

class Real_Time_RL_Thread(threading.Thread):
    """
    Class to handle real time reinforcement learning in it's own thread. This mimics train_swarm, but enables collecting states from the actual experiments.
    For different tasks, we can easily swap out the environments this class instantiates.
    Before running, edit the run() function for savepaths, etc.
    """
    
    def __init__(self, robot_states, command_queue, shutdown_event, pool_cen_x, pool_cen_y, pool_scale):
        super().__init__()
        self._stop_event = shutdown_event
        self.robot_states = robot_states
        self.command_queue = command_queue


        self.log_every = 10
        self.device = "cpu"

        # Keep PyTorch from competing with app-level threads. Might not be necessary, haven't tested it
        torch.set_num_threads(1)

        # Environment
        #self.env = CirculateCTDEEnvironment(n_robots=0, pool_rad=8.0, experiment=True, seed=None)
        self.env = ChainsCTDEEnvironment(n_robots=0, pool_rad=8.0, experiment=True, seed=None)
        #a digital twin of the simulation environment. Initialize with zero robots, we'll add to this over time

        self.rng = np.random.default_rng(None)      #no seed for real experiments
        
           
        # Calibrations
        self.pool_xcenter = pool_cen_x  #camera calibration, robot radius=1, and pool center is origin. Do this for every experimentin main.py!
        self.pool_ycenter = pool_cen_y      #maybe should add a rotation factor here
        self.scale = pool_scale

        # Training parameters          
        self.noise_k = 0.5 #This is the spring constant, keeping the biases close to zero. The PDF of the biases will go to noise_scale**2 / (2 * noise_k)
        
        # Tracking
        self.episode_rewards = []
        self.avg_rewards = []
        self.score_averaging_window = 3
        self.best_avg_reward = 0.0

        self.robot_indices = []       #Translates server robot ids to the simulation data storage. E.g. if the ith entry in this list is 5, store robot#5's data in ith entry of simulation

    
    
    
    
    def experiment_to_sim(self, firststep=False):
        """
        Transfers state data from the camera / server to the digital twin simulation.
        This requires converting from storage by robot_id to arrays of length n_robot. It handles the addition of new robots, or the removal of old ones
        Returns reward, n_robots, done, success. If success=False, something failed and everything is returned None.
        """        
        transfer_data = [None] * len(self.robot_indices)
                                                    
        robot_data = self.robot_states.get_all_robots()         #gets data for all robots from the server
        if not robot_data:
            logger.info(f"No robot_data yet.")
            return None

        for robot, state in robot_data.items():
            if "position" not in state:
                logger.info(f"/nWARNING: Robot {robot} missing position data, skipping/n")
                return None
            
            bot_x, bot_y = state.get("position")
            bot_x = (bot_x-self.pool_xcenter) * self.scale
            bot_y = (bot_y-self.pool_ycenter) * self.scale * -1.0       #y-axis is flipped in the camera.

            bot_vx, bot_vy = state.get("velocity")
            bot_vx = bot_vx * self.scale
            bot_vy = bot_vy * self.scale * -1.0     #y-axis is flipped in the camera.

            bot_fpow = state.get("PWM", 0.0) / 255.0    #fan power is set between 0 and 1 in simulation

            bot_theta = state.get("angle", 0.0)         #current orientation of the robot
            bot_omega = state.get("omega", 0.0)

            try:
                index = self.robot_indices.index(robot)      #what is the index of this robot id?
                transfer_data[index] = np.array([bot_x, bot_y, bot_vx, bot_vy, bot_fpow, bot_theta, bot_omega])
            except ValueError:
                transfer_data.append(np.array([bot_x, bot_y, bot_vx, bot_vy, bot_fpow, bot_theta, bot_omega]))            #if this robot id hasn't been indexed yet, append data and give it an index
                self.robot_indices.append(robot)

        
        transfer_data, self.robot_indices = self.remove_nones(transfer_data, self.robot_indices)   #remove entries without any data, updating the lists appropriately
        if not transfer_data:
            logger.info(f"WARNING: No transfer data found!")       # Not sure when this would be called tbh.
            return None     #Terminate episode

        transfer_data = np.array(transfer_data)    
        n_robots = len(self.robot_indices)    #current number of robots
        pos = transfer_data[:, 0:2]          #slice only the x,y coorindates
        vel = transfer_data[:, 2:4]          #slice only the vx,vy
        fpow = np.atleast_1d(np.squeeze(transfer_data[:, 4:5]))    #slice only fpow, and ensure the shape is a 1d array
        theta = np.atleast_1d(np.squeeze(transfer_data[:, 5:6]))    #slice only theta
        omega = np.atleast_1d(np.squeeze(transfer_data[:, 6:7]))    #slice only omega


        if(not firststep):
            n_same = (n_robots == self.env.n_robots)    #did we add or remove a bot after episode started?
            if(not n_same):
                logger.info(f"Number of robots changed!")
                return None     #Terminate episode

            # It might be worth smoothing vel here, otherwise it is dominated by wobbles and isn't a good way to calculate rewards.
            

        total_reward = self.env.real_step(n_robots, pos, vel, omega, fpow, theta)

        return total_reward
    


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
    def remove_nones(list1, list2):
        filtered_pairs = [(x, y) for x, y in zip(list1, list2) if x is not None] 
        if not filtered_pairs:
            return [], []
        new_list1, new_list2 = zip(*filtered_pairs)
        return list(new_list1), list(new_list2)
    
   
    



####################################################################################################################################

    


    def run_episode(self, save_path, steps_per_ep, noise_scale, learning=True):
        """
        Run a training episode. An episode will immediately terminate if n_robots changes.
        If learning==True, replay experiences will be saved and the model will continuously update.
        Every episode will store trajectories.
        """

        if self._stop_event.is_set():
            return


    
        # Tracking
        step = 0                       
        episode_reward = 0.0
        ep_actor_losses = 0.0       # track if the RL actor model and critic models are converging
        ep_critic_losses = 0.0
        ep_critic_gnorms = []      # Tracking average gradient norms over each batch
        ep_actor_gnorms = []
        ep_updates = 0          # Number of updates we've done. (Each update samples one batch)

        
        # Record history
        pos_history = []
        vel_history = []
        com_history = []
        omega_history = []
        theta_history = []
        fpow_history = []
        rewards_history = []
        Qval_history = []
        critic_latents_history = []
        actor_latents_history = []

        break_time = 20.0
        logger.info(f"Starting episode in {break_time} seconds!")

        
        for i, robot in enumerate(self.robot_indices):
            self.command_queue.put({"target": robot, "PWM": 0.0})   #Turn off all robots before waiting for break_time
        
        ready2start = False
        while(not ready2start):
            time.sleep(break_time)
            first_reward = self.experiment_to_sim(firststep=True)       #initialize digital twin with the current state
            if(first_reward is not None):
                ready2start = True

        action_biases = np.random.normal(0.0, noise_scale, self.env.max_n_robots)   #initialize action biases

        self.env.reset(n_robots=None, steps_per_ep=steps_per_ep, init_cond=False)
        
        logger.info(f"Beginning episode!")




        next_step = time.monotonic() + self.env.dt     # Scheduling a timer so that steps are exactly self.env.dt apart (or at least close to but w/o accumulating drift)

        while(not self.env.done):           #Iterate steps until the episode is over

            action_biases += -self.noise_k * action_biases * self.env.dt + self.rng.normal(0.0, noise_scale, self.env.max_n_robots) * np.sqrt(self.env.dt)   #Update biases with a random walk
            if(not learning):
                action_biases = np.zeros_like(action_biases)

            Qval, critic_latent, actor_latent = self.env.run_prestep(None, None, action_biases)      # Compute actions in the environment, and estimate Qvalues + critic latent vector for the current step
               

            pwm = self.env.extract_pwm()           #Telling the server the pwms for robots
            for i in range(self.env.n_robots):
                robot = self.robot_indices[i]
                self.command_queue.put({"target": robot, "PWM": int(pwm[i])})           #Comment this out to still be able to control bots.


            now = time.monotonic()
            if now < next_step:
                time_diff = next_step - now
                #logger.info(time_diff)

                if(time_diff < 0.05):
                    logger.info('WARNING: Real_time_RL thread is leaving very little time for the other threads!')
                    time.sleep(0.05)
                else:
                    time.sleep(time_diff)     #give cpu back to other threads until next timestep, at least 0.1s.

            else:
                logger.info('WARNING: Compute took longer than the environment timestep!')
                time.sleep(0.05)
            next_step += self.env.dt


            # Step environment
            reward = self.experiment_to_sim()       #updates the robot states into the sim environment. 

            if(reward is None):
                logger.info("Something went wrong, or n_robots changed. Ending test!")                                                          
                return        
                        
            episode_reward += reward                    # Storing the total swarm reward for this step

            
            pos_history.append(self.env.pos.copy())
            vel_history.append(self.env.vel.copy())
            com_history.append(np.mean(self.env.pos, axis=0))
            omega_history.append(self.env.omega.copy())
            theta_history.append(self.env.theta.copy())
            fpow_history.append(self.env.fpow.copy())
            rewards_history.append(reward)
            Qval_history.append(Qval)
            critic_latents_history.append(critic_latent)     #latent space after critic encodes the neighborhood, before the specific environment flag is inputted
            actor_latents_history.append(actor_latent)
                            


            a_loss, c_loss, a_gnorm, c_gnorm, update_ct = self.env.run_poststep(learning, step)             # Extract observations, store transitions, update agent, and move next_observations to current observations for the next timestep
            ep_actor_losses += a_loss      # Tracking actor and critic losses per batch over the episode
            ep_critic_losses += c_loss

            ep_actor_gnorms.append(a_gnorm)
            ep_critic_gnorms.append(c_gnorm)        # Tracking average gradient norms over each batch

            ep_updates += update_ct
            

            if (step % self.log_every == 0 and step > 0):
                for i, pos in enumerate(self.env.pos):   #iterate over position of each robot
                    logger.info(
                            f"[RL] robot={self.robot_indices[i]} x={pos[0]:.2f} y={pos[1]:.2f} pwm={(self.env.fpow[i]*255.0):.2f} "
                            f"action={self.env.actions[i]:.3f} omega={self.env.omega[i]:.3f}  reward={reward:.2f} buffer={len(self.env.agent.replay_buffer)}"
                        )  

            step += 1

        
        
        # Some tracking when the episode is complete
        
        self.episode_rewards.append(episode_reward)
        avg_reward = np.mean(self.episode_rewards[-self.score_averaging_window:])
        self.avg_rewards.append(avg_reward)

        if(ep_updates>0):
            avg_critic_loss = (ep_critic_losses / ep_updates)       #Note that losses might be zero the first episode because we don't train until the buffer reaches a certain size
            avg_actor_loss = (ep_actor_losses / ep_updates) 

            ep_critic_gnorms = np.array(ep_critic_gnorms)       #calculate averages and standard deviations
            avg_critic_gnorm = np.mean(ep_critic_gnorms)
            std_critic_gnorm = np.std(ep_critic_gnorms)
            ep_actor_gnorms = np.array(ep_actor_gnorms)
            avg_actor_gnorm = np.mean(ep_actor_gnorms)
            std_actor_gnorm = np.std(ep_actor_gnorms)
        else:
            avg_critic_loss = avg_actor_loss = avg_critic_gnorm = std_critic_gnorm = avg_actor_gnorm = std_actor_gnorm = 0

        logger.info(
            f"Reward: {episode_reward:6.2f} | Running avg reward: {avg_reward:6.2f} | "
            f"Avg Critic Loss: {avg_critic_loss:6.4f} | Avg Actor Loss: {avg_actor_loss:6.4f} | "
            f"Critic grad norms: {avg_critic_gnorm:6.4f} +- {std_critic_gnorm:6.4f} | Actor grad norms: {avg_actor_gnorm:6.4f} +- {std_actor_gnorm:6.4f} "
        )

        # Save best model whenever the running average improves.
        if (avg_reward > self.best_avg_reward and learning):
            self.best_avg_reward = avg_reward

            no_ep_string = (save_path.split('ep_'))[0]
            best_save_path = f'{no_ep_string}_best.pth'       #remove ep_# from string
            self.env.agent.save(best_save_path)
            print(f"New best avg reward: {self.best_avg_reward:.2f}. Saved to {best_save_path}")

        # Save history data for later analysis
        data_path = f'{save_path}_data.npz'
        np.savez(data_path, pos_hist=pos_history, vel_hist=vel_history, com_hist=com_history, omega_hist=omega_history, fpow_hist=fpow_history, theta_hist=theta_history, rewards_hist=rewards_history, ep_Qvals=Qval_history, critic_latents_hist=critic_latents_history, actor_latents_hist=actor_latents_history, frame_dt=self.env.dt)
        logger.info(f'Saved trajectories to {data_path}')


   







    def run(self):
        """
        Training loop that is run when this thread is activated. 
        Edit the training parameters below before starting the experiment!
        """

        # TRAINING PARAMETERS, EDIT THESE    #################################################################################
        max_episodes = 10
        steps_per_ep = 600
        savename = '20260930_chains'

        savedir = f"threads/digital_twin/Outputs_and_Pths/real_training_outputs/{savename}"
        if(os.path.isdir(savedir)):
            if(os.listdir(savedir)):
                raise Exception('Error, this directory already has data. Change savedir to avoid overwriting data.')
        
        os.makedirs(savedir, exist_ok=True)
        device = 'cpu'
        print(f"Using device: {device}")
    
        # Load trained model (if provided)
        load_path = "threads/digital_twin/Outputs_and_Pths/pth_files/20260930_5chains_finalmodel.pth"
        if load_path is not None:
            logger.info(f"Loading model from {load_path}")
            self.env.agent.load(load_path)
        else:
            logger.info("Training from scratch")
        
        # Adding exploratory OU noise to the actions. The magnitude of these decays over time with noise_scale.
        noise_scale = 1.0   # start pretty exploratory
        total_decay = 20.0     # larger number = faster decay.
        noise_decay = total_decay**(1.0/max_episodes) # This just calculates what the decay each episode should be
        
        ##########################################################################################################
        

        time.sleep(20.0)    #give camera some time to start up
        print(f"Starting training: device={device}")

        for ep in range(max_episodes):
            
            print(f'\nStarting episode {ep}')
            self.run_episode(save_path=f'{savedir}/ep_{ep}', steps_per_ep=steps_per_ep, noise_scale=noise_scale, learning=False)
            noise_scale = noise_scale / noise_decay      #update noise_scale



        
        # Save final model
        self.env.agent.save(f'{savedir}/finalmodel.pth')
        print(f"Training completed. Model saved to finalmodel.pth")
        
        print("\nRunning final test video")
        self.run_episode(save_path=f'{savedir}/finaltest', steps_per_ep=steps_per_ep, noise_scale=0.0, learning=False)

        # Plot progress
        self.plot_training_progress(f'{savedir}/progress.png')
                 
        #This thread ends here, but camera and server will continue running as normal.
    