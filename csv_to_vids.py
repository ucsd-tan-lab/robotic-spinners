import numpy as np
import os
from threads.digital_twin.physics_environment import PhysicsEnvironment
from threads.real_time_RL import Real_Time_RL_Thread
import pandas as pd
import matplotlib.pyplot as plt


#Converts saved csv trajectories into videos. Uses forward fill (does not interpolate between timesteps) because the robot_states saved with forward fill.
#Csv files are in this format: timestamp,tag_id,x_position,y_position,angle,PWM


def extract_raw_robot_trajectories(file_path: str, time_start: str, duration_sec: float, valid_robot_ids: list, sampling_dt: float = 0.1):
    """Extracts asynchronous robot trajectory data into uniform numpy arrays using forward fill.

    Parameters:
    -----------
    file_path : str
        Path to the CSV trajectory file.
    time_start : str
        Start timestamp matching the format 'YYYY-MM-DD HH:MM:SS.fff'.
    duration_sec : float
        The time window duration to extract in seconds.
    sampling_rate_hz : float
        The target frequency for the uniform output grid (default 10Hz -> 100ms steps).
    """
    # 1. Load data and parse timestamps
    df = pd.read_csv(file_path, parse_dates=["timestamp"])

    df = df[df["tag_id"].isin(valid_robot_ids)] #Keep only valid robot IDs to eliminate phantom camera detections

    # 2. Filter data by the requested time window (dt is datetime here)
    start_dt = pd.to_datetime(time_start)
    end_dt = start_dt + pd.to_timedelta(duration_sec, unit="s")
    df_window = df[(df["timestamp"] >= start_dt) & (df["timestamp"] <= end_dt)].copy()

    if df_window.empty:
        print(f"No data found within the range {start_dt} to {end_dt}.")
        return None

    # 3. Guardrail: Validate that the number of unique robots is constant
    # We group by timestamp to see how many unique tags exist at any given recorded instant
    unique_robots = df_window["tag_id"].unique()
    n_robots = len(unique_robots)

    # To ensure no robot appears/disappears, we check if every raw timestamp
    # has exactly the total number of unique robots present.
    counts_per_ts = df_window.groupby("timestamp")["tag_id"].nunique()
    if not (counts_per_ts == n_robots).all():
        raise ValueError(
            f"Execution halted: The number of active robots fluctuates within this time window. "
            f"Detected robot IDs across window: {sorted(unique_robots.tolist())}"
        )

    # Sort unique robot IDs so the matrix columns are deterministically ordered
    unique_robots.sort()

    # 4. Create the uniform target time grid
    freq_ms = int(1000 * sampling_dt)
    uniform_grid = pd.date_range(
        start=start_dt, end=end_dt, freq=f"{freq_ms}ms", name="timestamp"
    )


    # 5. Combine your uniform grid and the robot timestamps together, and then forward fill interpolate
    pivot_df = df_window.pivot(index="timestamp", columns="tag_id")
    combined_index = pivot_df.index.union(uniform_grid)

    # Reindex to the combined timeline, forward fill the actual data, 
    #    and then slice out ONLY the uniform grid slots you want.
    resampled_df = pivot_df.reindex(combined_index).ffill().bfill().loc[uniform_grid]

    # 6. Extract into NumPy shapes
    n_steps = len(uniform_grid)

    # positions shape: (# steps, N_robots, 2)
    x_pos = resampled_df["x_position"].to_numpy()
    y_pos = resampled_df["y_position"].to_numpy()
    positions = np.stack([x_pos, y_pos], axis=-1)

    # angles shape: (# steps, N_robots)
    angles = resampled_df["angle"].to_numpy()

    # pwms shape: (# steps, N_robots)
    pwms = resampled_df["PWM"].to_numpy()

    print(f"Successfully extracted window data starting at {time_start} going for {duration_sec}:")
    print(f" -> Steps: {n_steps} | Robots: {n_robots}")

    return positions, angles, pwms, n_robots


def generate_video(positions, angles, fpows, n_robots, dt, pool_rad, file, render_freq=1):
    

    com = np.mean(positions, axis=1)     #calculate center of mass

    root, ext = os.path.splitext(file)
    save_path = f"{root}.mp4"

    phys_env = PhysicsEnvironment(n_robots, barrier_rad=pool_rad)
    frame_dt = dt * render_freq
  
    phys_env.generate_video(positions[::render_freq], com[::render_freq], angles[::render_freq], fpows[::render_freq], frame_dt, save_path)     #frame_dt is in seconds
    print(f'Vid generated for {root}')



def generate_sim_prediction(init_pos, init_angle, fpows, dt, pool_rad, n_robots):
    
    root, ext = os.path.splitext(file)
    save_path = f"{root}_simpredict.mp4"

    phys_env = PhysicsEnvironment(n_robots, dt)    
    init_vel = np.zeros((n_robots,2))           #these predictions will assume the system started at rest. If I don't want this, I could let generate_smoothed_video run for 10 frames, then start from there.
    init_omega = np.zeros(n_robots)

    phys_env.reset_physics(init_pos, init_vel, init_omega, fpow=None, theta=init_angle, reset_t=True)
    phys_env.test_physics(n_steps=len(fpows), exp_fpows = fpows, render_freq=2, save_path=save_path, pool_rad=pool_rad)
    print(f'Sim prediction vid generated for {root}')



def generate_omega_vel_plots(vel_hist, omega_hist, frame_dt, fname, save_path):
        """
        Given generated trajectories, output plots of omega and velocity over time. Root of original file is fname, save the plot to save_path.
        """
        speed_hist = np.linalg.norm(vel_hist, axis=1)       # Calculate speed -> Shape: (time_steps, n_robots)
        time_steps = (omega_hist.shape)[0]
        n_robots = (omega_hist.shape)[1]
        time_axis = np.arange(time_steps) * frame_dt
         
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f'Telemetry for {fname}', fontsize=14, fontweight='bold')
        colors = plt.cm.plasma(np.linspace(0, 0.85, n_robots))

        # Plot data for each robot
        for robot_idx in range(n_robots):
            # Left Panel: Omega
            ax1.plot(time_axis, omega_hist[:, robot_idx], linestyle='', marker='o', markersize=0.5,
                     color=colors[robot_idx], label=f'Robot {robot_idx}')
            
            # Right Panel: Speed
            ax2.plot(time_axis, speed_hist[:, robot_idx], linestyle='', marker='o', markersize=0.5,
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
      
        # Save the plot alongside the video
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f'Telemetry plot generated for {fname} at {save_path}')





if __name__ == "__main__":

    file_list = ["tag_logs/trajectories_20260617_141441.csv", "tag_logs/trajectories_20260617_141441.csv"]
    # start_list = ['2026-06-17 14:17:00.000', '2026-06-17 14:26:50.000']
    # duration_list = [470.0, 1380.0]

    start_list = ['2026-06-17 14:22:00.000', '2026-06-17 14:30:05.000']
    duration_list = [150.0, 105.0]
    valid_ids = [0,1,2,3,4,5,6]     #only track these robots to avoid phantom detections
    assert len(file_list) == len(start_list) == len(duration_list), "Lists are not the same length!"

    dt = 0.1            #this should match simulations
    pool_xcenter = -0.84  #camera calibration to make the pool center the origin
    pool_ycenter = -0.54     #maybe should add a rotation factor here
    pool_raw_rad = 0.53
    scale = 22.0



    for j, file in enumerate(file_list):

        positions, angles, pwms, n_robots = extract_raw_robot_trajectories(file, start_list[j], duration_list[j], valid_ids, dt)
        
        #Now we'll use our calibration to set the origin at the center of the pool.
        positions = (positions + np.array([-pool_xcenter,-pool_ycenter])) * scale
        positions = np.multiply(positions, np.array([1,-1]))            #flip the y-axis since camera axis are backwards
        fpows = pwms / 255.0
        pool_rad = pool_raw_rad * scale
        
        generate_video(positions, angles, fpows, n_robots, dt, pool_rad, file, render_freq=1)
        generate_sim_prediction(positions[0], angles[0], fpows, dt, pool_rad, n_robots)





    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    # filelist = files = [f for f in os.listdir(directory_path) 
    #          if os.path.isfile(os.path.join(directory_path, f)) 
    #          and f.endswith('.npz')]

    # for file in filelist:
    #     data = np.load(f"{directory_path}/{file}")
    #     positions = data['positions']
    #     com = data['com']
    #     omegas = data['omegas']
    #     fpows = data['fpows']
    #     thetas = data['thetas']
    #     frame_dt = data['frame_dt']
        
    #     root, ext = os.path.splitext(file)
    #     save_path = f"{directory_path}/{root}.mp4"

    #     n_robots = (omegas.shape)[1]
    #     phys_env = PhysicsEnvironment(n_robots)
    #     phys_env.generate_video(positions, com, thetas, fpows, frame_dt, save_path)     #frame_dt is in seconds
    #     print(f'Vid generated for {root}')