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


        # Also plot omega and velocity in the ditigal twin for debugging the smoothing calculations
        speed_hist = np.linalg.norm(vel_hist, axis=1)       # Calculate speed -> Shape: (time_steps, n_robots)
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f'Telemetry for {root}', fontsize=14, fontweight='bold')
        colors = plt.cm.plasma(np.linspace(0, 0.85, n_robots))

        # Plot data for each robot
        for robot_idx in range(n_robots):
            # Left Panel: Omega
            ax1.plot(time_axis, omega_hist[:, robot_idx], 
                     color=colors[robot_idx], label=f'Robot {robot_idx}')
            
            # Right Panel: Speed
            ax2.plot(time_axis, speed_hist[:, robot_idx], 
                     color=colors[robot_idx], label=f'Robot {robot_idx}')

        # Formatting Left Panel (Omega)
        ax1.set_title('Angular Velocity over Time')
        ax1.set_xlabel('Time (s)')
        ax1.set_ylabel('Omega (rad/s)')
        ax1.grid(True, linestyle='--', alpha=0.6)
        if n_robots <= 10:  # Only show legend if it doesn't crowd the plot too much
            ax1.legend()

        # Formatting Right Panel (Speed)
        ax2.set_title('Speed over Time')
        ax2.set_xlabel('Time (s)')
        ax2.set_ylabel('Speed (m/s)') # Adjusted unit assuming metric, change if needed
        ax2.grid(True, linestyle='--', alpha=0.6)
        if n_robots <= 10:
            ax2.legend()

        plt.tight_layout()
        
        # Save the plot alongside the video
        plot_save_path = f"{root}_telemetry.png"
        plt.savefig(plot_save_path, dpi=300)
        plt.close()
        print(f'Telemetry plot generated for {root} at {plot_save_path}')


