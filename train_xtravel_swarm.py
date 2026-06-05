import torch
import numpy as np
import matplotlib.pyplot as plt
import random
import time
import os

from threads.digital_twin.xtravel_environment import XTravel_Environment
from threads.digital_twin.simplified_agent import SimplifiedAgent
plt.rcParams['animation.ffmpeg_path'] = r'C:/ffmpeg/bin/ffmpeg.exe'     #allows the virtual environment to access ffmpeg and save videos



class XTravel_SwarmTrainer:
    """
    Training class for a decentralized agent controlling a swarm to move in the x-direction.
    """

    def __init__(self, n_robots, max_episodes, save_dir, steps_per_ep=500, device='cpu', load_path=None, seed=None):
        self.n_robots = n_robots
        self.device = device
        self.seed = seed
        set_global_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)

        # Environment
        self.env = XTravel_Environment(n_robots=n_robots, seed=self.seed)

        # Create simplified agent
        self.agent = SimplifiedAgent(obs_dim=self.env.obs_dim_per_robot, device=device, seed=self.seed)
        # Load trained model (if provided)
        if load_path is not None:
            print(f"Loading model from {load_path}")
            self.agent.load(load_path)
        else:
            print("Training from scratch")   

        # Training parameters
        self.max_episodes = max_episodes
        self.score_averaging_window = 3
        self.steps_per_ep = steps_per_ep
        self.global_rweight = 1.0
        self.local_rweight = 0.0

        # Adding exploratory biases to the actions. The magnitude of these decays over time.
        self.bias_start = 0.5   # very exploratory
        self.bias_end = 0.0
        self.decay_rate = 5.0  # larger = faster decay
        self.bias_scale = self.bias_start
        self.action_biases = self.rng.uniform(-self.bias_scale, self.bias_scale, self.n_robots)
        
        # Tracking
        self.episode_rewards = []
        self.avg_rewards = []
        self.best_avg_reward = 0.0

        #filesaving
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

    def train(self, save_path):
        """
        Run training loop for the swarm.
        """
        print(f"Starting training: {self.n_robots} robots, device={self.device}")
        start_time = time.time()

        for episode in range(self.max_episodes): #iterate through training episodes

            self.env.reset()   #reset the environment
            episode_reward = 0.0

            for step in range(self.steps_per_ep):
                #each bot selects it's own action using a decentralized actor
                actions = []
                current_observations = []

                for i in range(self.n_robots):
                    robot_obs = self.env.extract_local_observation(i)
                    action = self.agent.select_action(robot_obs)
                    actions.append(action)
                    current_observations.append(robot_obs)
                
                actions = np.array(actions, dtype=np.float32) + self.action_biases
                actions = np.clip(actions, -1.0, 1.0)
                


                # Step environment
                reward, done = self.env.sim_step(actions)
                episode_reward += reward
            
                
                #Store transitions for each robot with global and local reward
                for i in range(self.n_robots):
                    next_observation = self.env.extract_local_observation(i)
                    
                    robot_reward = reward * self.global_rweight
                    self.agent.store_transition(
                        current_observations[i],
                        actions[i],
                        robot_reward, 
                        next_observation,
                        done
                    )

                # Update agent
                if len(self.agent.replay_buffer) >= self.agent.batch_size:
                    # Update multiple times per step for better sample efficiency
                    for _ in range(2):  # Update twice per step
                        self.agent.update()

                if(step%20 ==0):
                    self.action_biases = self.rng.uniform(-self.bias_scale, self.bias_scale, self.n_robots)  #periodically reset biases

                if done:
                    break

            
            
            self.episode_rewards.append(episode_reward)  #store episode statistics
            avg_reward = np.mean(self.episode_rewards[-self.score_averaging_window:])  # moving avg
            self.avg_rewards.append(avg_reward)

            # Save best model whenever the running average improves.
            already_savedvid = False
            if avg_reward > self.best_avg_reward:
                self.best_avg_reward = avg_reward
                best_save_path = save_path.replace('.pth', '_best.pth')
                self.agent.save(best_save_path)
                print(f"New best avg reward: {self.best_avg_reward:.2f}. Saved to {best_save_path}")
                #self.generate_test_video(save_path=f'{self.save_dir}/Episode_{episode}.mp4', n_steps=self.steps_per_ep, render_freq=5)
                #already_savedvid = True

            print(f"Episode {episode:3d} | Reward: {episode_reward:6.2f} | Avg over past 100 episdoes: {avg_reward:6.2f} | Bias Scale: {self.bias_scale:.3f}")


            #update noise
            progress = episode / self.max_episodes
            self.bias_scale = self.bias_end + (self.bias_start - self.bias_end) * np.exp(-self.decay_rate * progress)

            # Generate videos
            if(episode % 2 == 0 and episode > 0 and not already_savedvid):  #save a video every 5 episodes
                self.generate_test_video(save_path=f'{self.save_dir}/Episode_{episode}.mp4', n_steps=self.steps_per_ep, render_freq=2)

        # Save final model
        self.agent.save(save_path)
        print(f"Training completed in {time.time()-start_time:.2f}s. Model saved to {save_path}")

        print("Generating final test video")
        self.generate_test_video(save_path=f'{self.save_dir}/FinalTest.mp4', n_steps=self.steps_per_ep, render_freq=1)

        return self.episode_rewards, self.avg_rewards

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

    def generate_test_video(self, save_path='training_result_video.mp4', n_steps=1000, render_freq=10):
        """
        Generate a test video of the current model. Saves an mp4 video.
        """
        # Record history
        pos_history = []
        com_history = []
        omega_history = []
        theta_history = []
        fpow_history = []
        rewards_history = []

        self.env.reset()
        for step in range(n_steps):
            pos_history.append(self.env.pos.copy())
            com_history.append(np.mean(self.env.pos, axis=0))
            omega_history.append(self.env.omega.copy())
            theta_history.append(self.env.theta.copy())
            fpow_history.append(self.env.fpow.copy())
        
            #each bot selects it's own action using a decentralized actor
            actions = []

            for i in range(self.n_robots):
                observation = self.env.extract_local_observation(i)
                action = self.agent.select_action(observation)
                actions.append(action)
            
            actions = np.array(actions, dtype=np.float32) + self.action_biases
            actions = np.clip(actions, -1.0, 1.0)

            # Step environment
            reward, done = self.env.sim_step(actions)  
            rewards_history.append(reward)

            if(step%20 ==0):
                self.action_biases = self.rng.uniform(-self.bias_scale, self.bias_scale, self.n_robots)  #periodically reset biases

            if done:
                break
        
        # Save history data for later analysis
        data_path = os.path.splitext(save_path)[0] + "_data.npz"
        np.savez(data_path, pos_hist=pos_history, com_hist=com_history, omega_hist=omega_history, fpow_hist=fpow_history, theta_hist=theta_history, rewards_hist=rewards_history, frame_dt=self.env.dt)
        print(f'Saved trajectories to {data_path}')
        print('Finished simulating test run, now animating...')

        frame_dt = self.env.dt * render_freq
        cum_rewards = np.cumsum(rewards_history)     #cumulative sum so we can see rewards build up over time

        self.env.generate_video(pos_history[::render_freq], com_history[::render_freq], theta_history[::render_freq], fpow_history[::render_freq], frame_dt, save_path, ep_rewards=cum_rewards[::render_freq])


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
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Training parameters
    n_robots = 2
    max_episodes = 1
    steps_per_ep = 100
    save_dir = "threads/digital_twin/sim_training_outputs/20260605_test"
    load_path= None #"threads/digital_twin/pth_files/meffbot_best.pth"
    seed = 13

    #  Trainer
    trainer = XTravel_SwarmTrainer(n_robots=n_robots, max_episodes=max_episodes, steps_per_ep=steps_per_ep, save_dir=save_dir, device=device, load_path=load_path, seed=seed)

    # Train
    trainer.train(save_path=f'{save_dir}/meffbot.pth')

    # Plot progress
    trainer.plot_training_progress(f'{save_dir}/meffbot.png')



if __name__ == "__main__":
    main()
