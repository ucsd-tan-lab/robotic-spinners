import numpy as np
import os
import matplotlib.pyplot as plt
from threads.digital_twin.physics_environment import PhysicsEnvironment


#Converts saved npz trajectories into videos
#Npz files are in this format: 
    #np.savez(data_path, pos_hist=pos_history, vel_hist=vel_history, com_hist=com_history, omega_hist=omega_history, fpow_hist=fpow_history, theta_hist=theta_history, rewards_hist=rewards_history, frame_dt=self.dt)


if __name__ == "__main__":
    
    filelist = ['threads/digital_twin/npz_outputs/digital_twin_traj_ep0.npz']

    for file in filelist:
        data = np.load(file)
        pos_hist = data['pos_hist']
        vel_hist = data['vel_hist']
        com_hist = data['com_hist']
        omega_hist = data['omega_hist']
        fpow_hist = data['fpow_hist']
        theta_hist = data['theta_hist']
        frame_dt = data['frame_dt']
        
        rewards_hist = data['rewards_hist']
        cum_rewards = np.cumsum(rewards_hist)     #cumulative sum so we can see rewards build up over time
        
        root, ext = os.path.splitext(file)
        save_path = f"{root}.mp4"

        n_robots = (omega_hist.shape)[1]
        time_steps = (omega_hist.shape)[0]
        time_axis = np.arange(time_steps) * frame_dt
        
        # Make videos
        phys_env = PhysicsEnvironment(n_robots)
        phys_env.generate_video(pos_hist, com_hist, theta_hist, fpow_hist, frame_dt, save_path)     #frame_dt is in seconds
        print(f'Vid generated for {root}')


        # Also plot omega and velocity in the ditigal twin for debugging the smoothing calculationss
        save_path = f"{root}_telemetry.png"
        phys_env.generate_omega_vel_plots(vel_hist, omega_hist, frame_dt, root, save_path)