import torch
import numpy as np
import matplotlib.pyplot as plt
import random
import time
import os

from threads.digital_twin.assembly_environment import AssemblyEnvironment
#from threads.digital_twin.xtravel_environment import XTravelEnvironment
from threads.digital_twin.attention_agent import AttentionAgent

#plt.rcParams['animation.ffmpeg_path'] = r'C:/ffmpeg/bin/ffmpeg.exe'     #allows the virtual environment to access ffmpeg and save videos



class Decentralized_SwarmTrainer:
    """
    Training class for a swarm of decentralized agents. For different tasks, we can easily swap out the environments and agents this class instantiates.
    Don't forget to modify observation dims for instantiating the agent, the add_sensing_noise() function, and whether to call rotate_coords or not.
    Before running, edit the main function for savepaths, etc.
    """

    def __init__(self, n_robots, save_dir, device='cpu', load_path=None, seed=None):
        self.n_robots = n_robots
        self.device = device
        self.seed = seed
        set_global_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)

        # Environment
        self.env = AssemblyEnvironment(n_robots=n_robots, seed=self.seed)
        # Create simplified agent
        self.agent = AttentionAgent(self_dim=6, neighbor_dim=5, device=device, seed=self.seed)

        # Load trained model (if provided)
        if load_path is not None:
            print(f"Loading model from {load_path}")
            self.agent.load(load_path)
        else:
            print("Training from scratch")   

        
        #Tracking
        self.episode_rewards = []
        self.avg_rewards = []
        self.score_averaging_window = 3
        self.best_avg_reward = 0.0


        # Persistent action biases to encourage exploration during training
        self.noise_k = 0.5 #This is the spring constant, keeping the biases close to zero. The PDF of the biases will go to noise_scale**2 / (2 * noise_k)
        
        #Sensing noise to improve transfer from simulation to experiment
        self.sensing_noise_w = 0.0 #0.5
        self.sensing_noise_v = 0.0 #0.03
        self.sensing_noise_r = 0.0 #0.3
        
        #filesaving and video generation
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        self.render_freq = 1



    def run_episode(self, save_path, steps_per_ep, noise_scale, learning=True, video=False, render_freq=1):
        """
        Run one episode for the swarm. If learning==True, replay experiences will be saved and the model will continuously update.
        If video==True, the trajectories will be saved and a video will be generated.
        """
        
        self.env.reset(steps_per_ep)   #reset the environment
        done = False                    #environment will run until it sets done=True
        
        action_biases = self.rng.normal(0.0, noise_scale, self.n_robots)   #initialize action biases
        
        current_self_state_list = None      #we store these since they get used twice, once for the current episode and once for the next episode
        current_neighbors_list = None
        current_mask_list = None      
        
        # Tracking
        step = 0                       
        episode_reward = 0.0
        ep_actor_losses = 0.0       # track if the RL actor model and critic models are converging
        ep_critic_losses = 0.0
        ep_critic_gnorms = []      # Tracking average gradient norms over each batch
        ep_actor_gnorms = []
        ep_updates = 0          # Number of updates we've done. (Each update samples one batch)

        if(video):
            # Record history
            pos_history = []
            com_history = []
            omega_history = []
            theta_history = []
            fpow_history = []
            rewards_history = []
            aveQval_history = []

        while(not done):

            action_biases += -self.noise_k * action_biases * self.env.dt + self.rng.normal(0.0, noise_scale, self.n_robots) * np.sqrt(self.env.dt)   #Update biases with a random walk
            
            if(current_self_state_list is not None):    # Only compute actions if we've made our first observation
                
                actions = []                # each bot selects it's own action using a decentralized actor
                Qvals = []

                for i in range(self.n_robots):
                    action = self.agent.select_action(
                        current_self_state_list[i], 
                        current_neighbors_list[i], 
                        current_mask_list[i],
                        add_noise=False,               #not adding gaussian noise to the actions anymore, one timestep isn't long enough to do anything
                        )     
                    
                    action += action_biases[i]
                    action = np.clip(action, -1.0, 1.0)

                    Qval = self.agent.estimate_Qvalue(              # Estimate Qvalue of the action we just computed
                        current_self_state_list[i], 
                        current_neighbors_list[i], 
                        current_mask_list[i],
                        action
                    )
                    
                    actions.append(action)
                    Qvals.append(Qval)
                
                actions = np.array(actions, dtype=np.float32)

    
            
                # Step environment
                rewards, done = self.env.sim_step(actions)
                step_reward = np.mean(rewards)
                episode_reward += step_reward      #average reward per robot 

                if(video):
                    pos_history.append(self.env.pos.copy())
                    com_history.append(np.mean(self.env.pos, axis=0))
                    omega_history.append(self.env.omega.copy())
                    theta_history.append(self.env.theta.copy())
                    fpow_history.append(self.env.fpow.copy())
                    rewards_history.append(step_reward)
                    aveQval_history.append(np.mean(Qvals))
                
        
            next_self_state_list = []     # these lists store info about each robot for the next timestep.
            next_neighbors_list = []
            next_mask_list = []
            
            #Before allowing the agents to make observations, rotate their observed coordinate system. This helps learning process in the chain formation task.
            #This does not make sense for the x_translation task, because the bots must be able to tell the difference between x and y.
            self.env.rotate_coords()
            
            for i in range(self.n_robots):
                next_self_state, next_neighbors, next_mask = self.env.extract_local_observation(i)
                #next_self_state, next_neighbors = self.add_sensing_noise(next_self_state, next_neighbors, next_mask)
                next_self_state_list.append(next_self_state)
                next_neighbors_list.append(next_neighbors)
                next_mask_list.append(next_mask)

            
            
            if (learning and current_self_state_list is not None):
                
                for i in range(self.n_robots):
                    robot_reward = rewards[i]       #For decentralized, we store the experience of each individual
                    self.agent.store_transition(        #Store transitions for each robot
                        current_self_state_list[i],
                        current_neighbors_list[i],
                        current_mask_list[i],
                        actions[i],
                        robot_reward, 
                        next_self_state_list[i],
                        next_neighbors_list[i],
                        next_mask_list[i],
                        done
                    )

                # Update agent
                steps_per_update = 5    #update twice per second
                steps_per_critic_update = 1     #We add some chances for the critic to update by itself, so when the actor updates the value function is more accurate
                
                if len(self.agent.replay_buffer) >= (self.agent.batch_size):
                    if(step%steps_per_update==0 and len(self.agent.replay_buffer) >= (self.agent.batch_size*200)): #give the critic a head start
                        c_loss, a_loss, c_gnorm, a_gnorm  = self.agent.update()
                        
                        ep_actor_losses += a_loss      # Tracking actor and critic losses per batch over the episode
                        ep_critic_losses += c_loss

                        ep_critic_gnorms.append(c_gnorm)        # Tracking average gradient norms over each batch
                        ep_actor_gnorms.append(a_gnorm)

                        ep_updates += 1

                    elif(step%steps_per_critic_update==0):
                        self.agent.update(only_critic=True)

                    

            current_self_state_list = next_self_state_list      #copying observations over for the next episode
            current_neighbors_list = next_neighbors_list
            current_mask_list = next_mask_list

            step += 1
                


        # Some tracking when the episode is complete
        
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



        print(
            f"Reward: {episode_reward:6.2f} | Running avg reward: {avg_reward:6.2f} | Bias Scale: {noise_scale:.3f} |  "
            f"Avg Critic Loss: {avg_critic_loss:6.4f} | Avg Actor Loss: {avg_actor_loss:6.4f} | "
            f"Critic grad norms: {avg_critic_gnorm:6.4f} +- {std_critic_gnorm:6.4f} | Actor grad norms: {avg_actor_gnorm:6.4f} +- {std_actor_gnorm:6.4f} "    
        )


        # Save best model whenever the running average improves.
        if avg_reward > self.best_avg_reward:
            self.best_avg_reward = avg_reward

            no_ep_string = (save_path.split('ep_'))[0]
            best_save_path = f'{no_ep_string}_best.pth'       #remove ep_# from string
            self.agent.save(best_save_path)
            print(f"New best avg reward: {self.best_avg_reward:.2f}. Saved to {best_save_path}")

        # Generate videos
        if(video):
             # Save history data for later analysis
            data_path = f'{save_path}_data.npz'
            np.savez(data_path, pos_hist=pos_history, com_hist=com_history, omega_hist=omega_history, fpow_hist=fpow_history, theta_hist=theta_history, rewards_hist=rewards_history, frame_dt=self.env.dt)
            print(f'Saved trajectories to {data_path}')
            print('Finished simulating test run, now animating...')

            frame_dt = self.env.dt * render_freq
            cum_rewards = np.cumsum(rewards_history)     #cumulative sum so we can see rewards build up over time
            vid_path = f'{save_path}.mp4'

            self.env.generate_video(pos_history[::render_freq], com_history[::render_freq], theta_history[::render_freq], fpow_history[::render_freq], frame_dt, vid_path, ep_rewards=cum_rewards[::render_freq], ep_Qvals=aveQval_history[::render_freq])

        return

    
    
    


    
    # def add_sensing_noise(self, self_state, neighbors, mask):

    #     self_state = self_state.copy()
    #     neighbors = neighbors.copy()
                    
    #     self_state[0:2] += np.random.normal(0.0, self.sensing_noise_v, size=2)
    #     self_state[2] += np.random.normal(0.0,self.sensing_noise_w)
        
    #     valid = mask
    #     neighbors[valid, 0:2] += np.random.normal(0.0, self.sensing_noise_r,size=(valid.sum(), 2))
    #     neighbors[valid, 2:4] += np.random.normal(0.0, self.sensing_noise_v, size=(valid.sum(), 2))
    #     neighbors[valid, 4] += np.random.normal(0.0, self.sensing_noise_w, size=valid.sum())

    #     return self_state, neighbors
    
    
    def plot_training_progress(self, save_path='training_progress.png'):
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





def main():

    
    
    # TRAINING PARAMETERS, EDIT THESE    #################################################################################
    max_episodes = 26
    steps_per_ep = 2000
    render_freq = 4
    savename = '20260702_10bots_chain_weakmagnets_simpreward_plz'

    savedir = f"threads/digital_twin/sim_training_outputs/{savename}"
    if(os.path.isdir(savedir)):
        if(os.listdir(savedir)):
            raise Exception('Error, this directory already has data. Change savedir to avoid overwriting data.')
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
 
    trainer = Decentralized_SwarmTrainer(
        n_robots = 5,  
        save_dir = savedir, 
        device = device, 
        load_path = None, #"threads/digital_twin/pth_files/20260629_chains.pth",
        seed = 6969
        )
    
    # Adding exploratory OU noise to the actions. The magnitude of these decays over time with noise_scale.
    noise_scale = 1.0   # start pretty exploratory
    total_decay = 20.0     # larger number = faster decay.
    noise_decay = total_decay**(1.0/max_episodes) # This just calculates what the decay each episode should be
    
    ##########################################################################################################
    

    print(f"Starting training: {trainer.n_robots} robots, device={trainer.device}")
    start_time = time.time()

    for ep in range(max_episodes):
        print(f'\nStarting episode {ep}')
        video = (ep % 5 == 0)

        trainer.run_episode(save_path=f'{savedir}/ep_{ep}', steps_per_ep=steps_per_ep, noise_scale=noise_scale, learning=True, video=video, render_freq=render_freq)
        noise_scale = noise_scale / noise_decay      #update noise_scale

    
    # Save final model
    trainer.agent.save(f'{savedir}/finalmodel.pth')
    print(f"Training completed in {time.time()-start_time:.2f}s. Model saved to finalmodel.pth")
    
    print("\nGenerating final test video")
    trainer.run_episode(save_path=f'{savedir}/finaltest', steps_per_ep=steps_per_ep, noise_scale=0.0, learning=False, video=True, render_freq=1)

    # Plot progress
    trainer.plot_training_progress(f'{savedir}/progress.png')


if __name__ == "__main__":
    main()