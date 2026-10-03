import torch
import numpy as np
import matplotlib.pyplot as plt
import random
import time
import os



#from threads.digital_twin.Environments.circulate_CTDE_environment import CirculateCTDEEnvironment
from threads.digital_twin.Environments.chains_CTDE_environment import ChainsCTDEEnvironment



#plt.rcParams['animation.ffmpeg_path'] = r'C:/ffmpeg/bin/ffmpeg.exe'     #allows the virtual environment to access ffmpeg and save videos



class SwarmTrainer:
    """
    Training class to run training episodes for an Environment, and track relevant info such as trajectories, rewards over time, and plots to assess learning convergence.
    Before running, edit the main function for savepaths, etc.
    """

    def __init__(self, n_robots, device='cpu', load_path=None, seed=None):
        
        self.device = device
        set_global_seed(seed)
        self.rng = np.random.default_rng(seed)

        # Environment
        #self.env = CirculateCTDEEnvironment(n_robots=n_robots, pool_rad=10.0, seed=seed)
        self.env = ChainsCTDEEnvironment(n_robots=n_robots, pool_rad=10.0, seed=seed)
        

        # Load trained model to the environment's agent (if provided)
        if load_path is not None:
            print(f"Loading model from {load_path}")
            self.env.agent.load(load_path)
        else:
            print("Training from scratch")   

        
        #Tracking
        self.episode_rewards = []
        self.avg_rewards = []
        self.score_averaging_window = 4
        self.best_avg_reward = 0.0
        self.feature_importance_history = []     # Tracking the first weights in the actor network over time. (Only for simpleCTDE_agents)


        # Persistent action biases to encourage exploration during training
        self.noise_k = 0.1 #This is the spring constant, keeping the biases close to zero. The PDF of the biases will go to noise_scale**2 / (2 * noise_k)
    
        #video generation
        self.render_freq = 1



    def run_episode(self, n_robots, save_path, steps_per_ep, noise_scale, learning=True, video=False, render_freq=1):
        """
        Run one episode for the swarm. If learning==True, replay experiences will be saved and the model will continuously update.
        If video==True, the trajectories will be saved and a video will be generated.
        """
        
        self.env.reset(n_robots, steps_per_ep)   #reset the environment. This will also store the first observation.
        
        bool_array = np.zeros(self.env.max_n_robots, dtype=bool)
        int_array = np.zeros(self.env.max_n_robots, dtype=int)
        action_biases = self.rng.normal(0.0, noise_scale, self.env.max_n_robots)   #initialize action biases
        

        
        # Tracking
        step = 0                       
        episode_reward = 0.0
        ep_actor_losses = 0.0       # track if the RL actor model and critic models are converging
        ep_critic_losses = 0.0
        ep_critic_gnorms = []      # Tracking average gradient norms over each batch
        ep_actor_gnorms = []
        ep_updates = 0          # Number of updates we've done. (Each update samples one batch)
        

        if(video):              # Record history
            pos_history = []
            com_history = []
            omega_history = []
            theta_history = []
            fpow_history = []
            rewards_history = []
            Qval_history = []
            critic_latents_history = []
            actor_latents_history = []

        while(not self.env.done):        #Iterate steps until the episode is over

            bool_array, int_array, action_biases = self.update_arrays(bool_array, int_array, action_biases, noise_scale)

            Qval, critic_latent, actor_latents = self.env.run_prestep(bool_array, int_array, action_biases)      # Compute actions in the environment, and estimate Qvalues + critic latent vector for the current step
            
            # Step environment
            reward = self.env.sim_step()           
            episode_reward += reward                    # Storing the total swarm reward for this step

            if(video):
                pos_history.append(self.env.pos.copy())
                com_history.append(np.mean(self.env.pos, axis=0))
                omega_history.append(self.env.omega.copy())
                theta_history.append(self.env.theta.copy())
                fpow_history.append(self.env.fpow.copy())
                rewards_history.append(reward)
                Qval_history.append(Qval)
                critic_latents_history.append(critic_latent)    # latent space after Zernike amplitudes are calculated
                actor_latents_history.append(actor_latents)     # latent space after Neighborhood attention encoder
                

            
            a_loss, c_loss, a_gnorm, c_gnorm, update_ct = self.env.run_poststep(learning, step)             # Extract observations, store transitions, update agent, and move next_observations to current observations for the next timestep
            

            ep_actor_losses += a_loss      # Tracking actor and critic losses per batch over the episode
            ep_critic_losses += c_loss

            ep_actor_gnorms.append(a_gnorm)
            ep_critic_gnorms.append(c_gnorm)        # Tracking average gradient norms over each batch

            ep_updates += update_ct

            step += 1
                


        # Some tracking when the episode is complete:
        
        self.episode_rewards.append(episode_reward)  #store episode statistics
        avg_reward = np.mean(self.episode_rewards[-self.score_averaging_window:])  # moving avg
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


        # weights = self.env.agent.actor.policy_head[0].weight.data           # That's a lotta dots lol
        # importance = torch.sum(torch.abs(weights), dim=0).cpu().numpy()     # sum absolute weights over all neurons receiving this feature
        # self.feature_importance_history.append(importance)


        print(
            f"Reward: {episode_reward:6.2f} | Running avg reward: {avg_reward:6.2f} | Bias Scale: {noise_scale:.3f} |  "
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

        # Generate videos
        if(video):
             # Save history data for later analysis
            data_path = f'{save_path}_data.npz'

            np.savez(data_path, pos_hist=pos_history, com_hist=com_history, omega_hist=omega_history, fpow_hist=fpow_history, theta_hist=theta_history, rewards_hist=rewards_history,
                ep_Qvals=Qval_history, critic_latents_hist=critic_latents_history, actor_latents_hist=actor_latents_history, frame_dt=self.env.dt
            )

            print(f'Saved trajectories to {data_path}')
            print('Finished simulating test run, now animating...')

            frame_dt = self.env.dt * render_freq
            cum_rewards = np.cumsum(rewards_history)     #cumulative sum so we can see rewards build up over time
            vid_path = f'{save_path}.mp4'

            self.env.generate_video(pos_history[::render_freq], com_history[::render_freq], theta_history[::render_freq], fpow_history[::render_freq], frame_dt, vid_path, ep_rewards=cum_rewards[::render_freq], ep_Qvals=Qval_history[::render_freq])

        return





    def update_arrays(self, bool_array, int_array, action_biases, noise_scale):
        """
        Update the persistent action biases and the Poisson like biases.
        """
        rng = self.rng

        activate_p = 0.05 * self.env.dt
        deactivate_p = 0.5 * self.env.dt
        switch_p = 0.05 * self.env.dt

        # Update the boolean array
        new_boolean = bool_array.copy()
        false_entries = ~bool_array
        true_entries = bool_array

        
        new_boolean[false_entries] = (
            rng.random(false_entries.sum()) < activate_p         #Likelihood Poisson noise activating each timestep
        )

        new_boolean[true_entries] = (
            rng.random(true_entries.sum()) >= deactivate_p          #Likelihood of deactiavting
        )

        # Update the integer array
        new_integer = int_array.copy()
        switch = rng.random(int_array.shape) < switch_p

        # Choose one of the other two allowed values
        choices = np.array([-1, 0, 1])
        for index in zip(*np.where(switch)):
            possible_values = choices[choices != int_array[index]]
            new_integer[index] = rng.choice(possible_values)


        # if(noise_scale>0.0):
        # else:
        #     new_boolean = np.zeros_like(bool_array)
        #     new_integer = np.zeros_like(int_array)


        #Update action biases with a spring like rule
        new_action_biases = action_biases - (self.noise_k * action_biases * self.env.dt) + (self.rng.normal(0.0, noise_scale, self.env.max_n_robots) * np.sqrt(self.env.dt))   #Update biases with a random walk

        return new_boolean, new_integer, new_action_biases


    
    
    
    
    def plot_training_progress(self, save_path):
        """
        Plot episode rewards over time.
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
        print(f"Plot saved to {save_path}")
        plt.close()



    def plot_feature_importance(self, save_path):
        """
        Plot feature importance over the episodes.
        Make sure to manually add the correct list of features below.
        """
        # Convert list of 1D arrays into a 2D array of shape [num_episodes, actor_obs_dim]
        # Transpose (.T) so shape becomes [actor_obs_dim, num_episodes] for plotting
        importance_array = np.array(self.feature_importance_history).T

        feature_names = ["P_x", "P_y", "D_wx", "D_wy", "r", "neigh_frac", "Env_0", "Env_1", "Env_2"]

        
        fig, ax = plt.subplots(figsize=(12, 4))
        # aspect='auto' stretches the pixels to fill the figure dimensions
        im = ax.imshow(importance_array, aspect="auto", cmap="viridis")

        # Add colorbar
        cbar = fig.colorbar(im, ax=ax)
        cbar.set_label("Importance Score", fontsize=11)

        plt.title(
            "Actor First-Layer Feature Importance Over Episodes",
            fontsize=14,
            pad=12,
        )
        plt.xlabel("Episode Number", fontsize=12)
        plt.ylabel("Input Features", fontsize=12)
        ax.set_yticks(range(len(feature_names)), labels=feature_names)

        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        print(f"Plot saved to {save_path}")
        plt.close()





def set_global_seed(seed):
    """
    Set global random seeds for reproducible runs.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False





def main():             # Og main method without testing different physics or doing feature importance
    
    # TRAINING PARAMETERS, EDIT THESE    #################################################################################
    max_episodes = 21
    steps_per_ep = 2000
    render_freq = 2
    savename = '20260930_5bot_chains'
    n_robot_order = [5]

    savedir = f"threads/digital_twin/Outputs_and_Pths/sim_training_outputs/{savename}"
    if(os.path.isdir(savedir)):
        if(os.listdir(savedir)):
            raise Exception('Error, this directory already has data. Change savedir to avoid overwriting data.')
    
    
    os.makedirs(savedir, exist_ok=True)
    device = 'cpu'
    print(f"Using device: {device}")
 
    trainer = SwarmTrainer(
        n_robots = n_robot_order[0],   
        device = device, 
        load_path = None, #"threads/digital_twin/Outputs_and_Pths/pth_files/20260930_23bot_finalmodel.pth",
        seed = 1333
        )
    
    # Adding exploratory OU noise to the actions. The magnitude of these decays over time with noise_scale.
    noise_scale = 0.3   # start pretty exploratory
    total_decay = 20.0     # larger number = faster decay.
    noise_decay = total_decay**(1.0/max_episodes) # This just calculates what the decay each episode should be
    
    ##########################################################################################################
    

    print(f"Starting training: , device={trainer.device}")
    start_time = time.time()

    for ep in range(max_episodes):
        
        video = (ep % 5 == 0)
        nidx = ep % len(n_robot_order)     #alternating between different numbers of robots

        
        print(f'\nStarting episode {ep} with {n_robot_order[nidx]} robots.')
        trainer.run_episode(n_robots=n_robot_order[nidx], save_path=f'{savedir}/ep_{ep}', steps_per_ep=steps_per_ep, noise_scale=noise_scale, learning=True, video=video, render_freq=render_freq)
        noise_scale = noise_scale / noise_decay      #update noise_scale


    for _ in range(2):      #Run some training episodes without any noise
        trainer.run_episode(n_robots=n_robot_order[nidx], save_path=f'{savedir}/ep_{ep}', steps_per_ep=steps_per_ep, noise_scale=0.0, learning=True, video=False, render_freq=render_freq)

        
    # Save final model
    trainer.env.agent.save(f'{savedir}/finalmodel.pth')
    print(f"Training completed in {time.time()-start_time:.2f}s. Model saved to finalmodel.pth")

    
    
    for i in range(2):
        for count, n in enumerate(n_robot_order):

            print(f"\nGenerating final test video with {n} robots!")
            trainer.run_episode(n_robots=n, save_path=f'{savedir}/finaltest_{n}bots_{i}', steps_per_ep=steps_per_ep, noise_scale=0.0, learning=False, video=True, render_freq=1)

    # Plot progress
    trainer.plot_training_progress(f'{savedir}/progress.png')















# def main():           # Fancier main method with different physics per episode and feature importance
    
#     # TRAINING PARAMETERS, EDIT THESE    #################################################################################
#     max_episodes = 21
#     steps_per_ep = 500
#     render_freq = 1
#     savename = '20260825_test_restructure_xtravel'
#     n_robot_order = [6,6,6]
#     num_envs = 3

#     savedir = f"threads/digital_twin/Outputs_and_Pths/sim_training_outputs/{savename}"
#     if(os.path.isdir(savedir)):
#         if(os.listdir(savedir)):
#             raise Exception('Error, this directory already has data. Change savedir to avoid overwriting data.')
    
    
#     os.makedirs(savedir, exist_ok=True)
#     device = 'cpu'
#     print(f"Using device: {device}")
 
#     trainer = SwarmTrainer(
#         n_robots = n_robot_order[0],   
#         device = device, 
#         load_path = None, #"threads/digital_twin/Outputs_and_Pths/sim_pth_files/20260821_beta024_6bots.pth",
#         seed = 133
#         )
    
#     # Adding exploratory OU noise to the actions. The magnitude of these decays over time with noise_scale.
#     noise_scale = 1.0   # start pretty exploratory
#     total_decay = 20.0     # larger number = faster decay.
#     noise_decay = total_decay**(1.0/max_episodes) # This just calculates what the decay each episode should be
    
#     ##########################################################################################################
    

#     print(f"Starting training: , device={trainer.device}")
#     start_time = time.time()

#     for ep in range(max_episodes):
        
#         video = (ep % 10 == 0)
#         nidx = ep % len(n_robot_order)     #alternating between different numbers of robots

#         env_idx = ep % num_envs             #alternating between different physics
#         if env_idx == 0:
#             trainer.env.beta = 0.0
#             print('Beta set to 0.0.')
#         elif env_idx == 1:
#             trainer.env.beta = 0.2
#             print('Beta set to 0.2.') 
#         else:
#             trainer.env.beta = 0.4
#             print('Beta set to 0.4.')


#         print(f'\nStarting episode {ep} with {n_robot_order[nidx]} robots.')
#         trainer.run_episode(n_robots=n_robot_order[nidx], save_path=f'{savedir}/ep_{ep}', steps_per_ep=steps_per_ep, noise_scale=noise_scale, learning=True, video=video, render_freq=render_freq, env_flag=env_idx)
#         noise_scale = noise_scale / noise_decay      #update noise_scale

        

    
#     # Save final model
#     trainer.env.agent.save(f'{savedir}/finalmodel.pth')
#     print(f"Training completed in {time.time()-start_time:.2f}s. Model saved to finalmodel.pth")

    
    
#     for i in range(1):
#         for count, n in enumerate(n_robot_order):

#             env_idx = count % num_envs             #alternating between different physics
#             if env_idx == 0:
#                 trainer.env.beta = 0.0
#                 print('Beta set to 0.0.') 
#             elif env_idx == 1:
#                 trainer.env.beta = 0.2 
#                 print('Beta set to 0.2.')
#             else:
#                 trainer.env.beta = 0.4 
#                 print('Beta set to 0.4.')
#             print(f"\nGenerating final test video with {n} robots in environment {env_idx}!")
#             trainer.run_episode(n_robots=n, save_path=f'{savedir}/finaltest_{n}bots_env{env_idx}_{i}', steps_per_ep=steps_per_ep, noise_scale=0.0, learning=False, video=True, render_freq=1, env_flag=env_idx)

#     # Plot progress
#     trainer.plot_training_progress(f'{savedir}/progress.png')
#     trainer.plot_feature_importance(f'{savedir}/feature_importance.png')




if __name__ == "__main__":
    main()
