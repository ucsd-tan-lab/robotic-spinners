import torch
import numpy as np
import matplotlib.pyplot as plt
import random
from spinleft_environment import SpinLeft_Environment
from simplified_agent import SimplifiedAgent

import time
import os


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



class SpinLeft_SwarmTrainer:
    """
    Training class for a decentralized agent controlling a swarm to spin on one half of the pool.
    """

    def __init__(self, n_robots, max_episodes, save_dir, device='cpu', load_path=None, seed=None):
        self.n_robots = n_robots
        self.device = device
        self.seed = seed
        set_global_seed(self.seed)
        self.rng = np.random.default_rng(self.seed)

        # Environment
        self.env = SpinLeft_Environment(n_robots=n_robots, seed=self.seed)

        #create simplified agent
        self.agent = SimplifiedAgent(obs_dim=2, device=device, seed=self.seed)
        # ---- LOAD TRAINED MODEL (if provided) ----
        if load_path is not None:
            print(f"Loading model from {load_path}")
            self.agent.load(load_path)
        else:
            print("Training from scratch")   

        # Training parameters
        self.max_episodes = max_episodes
        self.score_averaging_window = 3
        self.max_steps_per_episode = 500
        self.global_rweight = 0.0
        self.local_rweight = 1.0   #only local rewards for this basic task

        
        # Tracking
        self.episode_rewards = []
        self.avg_rewards = []
        self.best_avg_reward = float('-inf')
        self.best_episode = None

        #filesaving
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)

    def train(self, save_path):
        """
        Run training loop for the swarm
        """
        print(f"Starting training: {self.n_robots} robots, device={self.device}")
        start_time = time.time()

        for episode in range(self.max_episodes): #iterate through training episodes

            self.env.reset()   #reset the environment
            episode_reward = 0

            for step in range(self.max_steps_per_episode):
                #each bot selects it's own action using a decentralized actor
                actions = []
                current_observations = []

                for i in range(self.n_robots):
                    robot_obs = self.env.extract_local_observation(i)
                    action = self.agent.select_action(robot_obs)
                    actions.append(action)
                    current_observations.append(robot_obs)
                
                actions = np.array(actions, dtype=np.float32)
                actions = np.clip(actions, -1.0, 1.0)


                # Step environment
                reward, local_rewards, done = self.env.sim_step(actions, localr=True)
                episode_reward += np.sum(local_rewards)
            
                
                # Store transitions for each robot with global and local reward
                for i in range(self.n_robots):
                    next_observation = self.env.extract_local_observation(i)
                    
                    robot_reward = reward * self.global_rweight + local_rewards[i] * self.local_rweight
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

                if done:
                    break

            
            
            self.episode_rewards.append(episode_reward)  #store episode statistics
            avg_reward = np.mean(self.episode_rewards[-self.score_averaging_window:])  # moving avg
            self.avg_rewards.append(avg_reward)

            # Track and save the best model by running average reward.
            if avg_reward > self.best_avg_reward:
                self.best_avg_reward = avg_reward
                self.best_episode = episode
                best_save_path = save_path.replace('.pth', '_best.pth')
                self.agent.save(best_save_path)
                print(
                    f"New best model at episode {episode}: avg_reward={avg_reward:6.2f}. "
                    f"Saved to {best_save_path}"
                )

            print(f"Episode {episode:3d} | Reward: {episode_reward:6.2f} | Avg over past 100 episdoes: {avg_reward:6.2f} | ")

            # Periodically generate test videos
            if(episode % 2 == 0 and episode > 0):
                self.generate_test_video(save_path=f'{self.save_dir}/Episode_{episode}.mp4', n_steps=500, render_freq=5)

        
        #generate final test
        print("Generating final test video")
        self.generate_test_video(save_path=f'{self.save_dir}/FinalTest.mp4', n_steps=1000, render_freq=10)

        return self.episode_rewards, self.avg_rewards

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
        print(f"Plot saved to {save_path}")

    def generate_test_video(self, save_path='training_result_video.mp4', n_steps=1000, render_freq=10):
        """
        Generate a test video of the current model. Saves an mp4 video.
        """
        # Record history
        positions_history = []
        com_history = []
        omegas_history = []
        thetas_history = []
        episode_reward = 0.0

        self.env.reset()
        for step in range(n_steps):
                if(step % render_freq == 0):
                    positions_history.append(self.env.pos.copy())
                    com_history.append(np.mean(self.env.pos, axis=0))
                    omegas_history.append(self.env.omega.copy())
                    thetas_history.append(self.env.thetas.copy())
                
                #each bot selects it's own action using a decentralized actor
                actions = []

                for i in range(self.n_robots):
                    observation = self.env.extract_local_observation(i)
                    action = self.agent.select_action(observation)
                    actions.append(action)
                
                actions = np.array(actions, dtype=np.float32)
                actions = np.clip(actions, -1.0, 1.0)

                # Step environment
                reward, done = self.env.sim_step(actions)  

                if done:
                    break
        
        # Save history data for later analysis
        data_path = os.path.splitext(save_path)[0] + "_data.npz"
        np.savez(data_path, positions=positions_history, com=com_history, omegas=omegas_history)
        print(f'Saved trajectories to {data_path}')

        print('Finished simulating test run, now animating...')

        frame_dt = self.env.dt * render_freq
    
        self.env.generate_video(positions_history, com_history, omegas_history, thetas_history, frame_dt, save_path)




def main():
    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Training parameters
    n_robots = 6
    max_episodes = 10
    save_dir = "spin_left_test"
    #load_path="x_travel_localrewards/trained_swarm_simple_pt2.pth"
    seed = 15

    #  Trainer
    trainer = SpinLeft_SwarmTrainer(n_robots=n_robots, max_episodes=max_episodes, save_dir=save_dir, device=device, seed=seed)


    # Train
    trainer.train(save_path=f'{trainer.save_dir}/test1.pth')

    # Plot progress
    trainer.plot_training_progress(f'{trainer.save_dir}/test1.png')



if __name__ == "__main__":
    main()
