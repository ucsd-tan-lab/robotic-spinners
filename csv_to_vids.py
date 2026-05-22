import numpy as np
import os
from threads.digital_twin.physics_environment import PhysicsEnvironment
from threads.real_time_RL import Real_Time_RL_Thread
import pandas as pd


#Converts saved csv trajectories into videos. Uses forward fill (does not interpolate between timesteps) because the robot_states saved with forward fill.
#Csv files are in this format: timestamp,tag_id,x_position,y_position,angle,PWM


def extract_raw_robot_trajectories(file_path: str, time_start: str, duration_sec: float, sampling_dt: float = 0.1):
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

    # 2. Filter data by the requested time window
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
    # e.g., 10Hz sampling rate = '100ms' intervals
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

    # 6. Extract into the requested NumPy shapes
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


if __name__ == "__main__":

    file_list = ["tag_logs/trajectories_20260522_132807.csv"]
    start_list = ['2026-05-22 13:28:45.000']
    duration_list = [35.0]
    assert len(file_list) == len(start_list) == len(duration_list), "Lists are not the same length!"

    dt = 0.1
    smoothing = 0.8
    pool_xcenter = -0.72  #camera calibration, robot radius=1, and pool center is origin
    pool_ycenter = -0.51     #maybe should add a rotation factor here
    scale = 22.0

    for j, file in enumerate(file_list):

        positions, angles, pwms, n_robots = extract_raw_robot_trajectories(file, start_list[j], duration_list[j], dt)
        
        #Now we'll use our calibration to set the origin at the center of the pool. We'll also perform smoothing to correct jittery camera data.
        
        positions = (positions + np.array([-pool_xcenter,-pool_ycenter])) * scale
        fpows = pwms / 255.0

        smooth_positions = np.zeros_like(positions)
        smooth_vels = np.zeros_like(positions)
        smooth_omegas = np.zeros_like(angles)

        smooth_positions[0] = positions[0]      #we can't smooth out positions if there is no previous timestep

        for i in range(1, len(positions)):

            s_pos, s_vel, s_omega, _, _ = Real_Time_RL_Thread.calc_and_smooth(True, n_robots, positions[i], fpows[i], angles[i], smooth_positions[i-1], smooth_vels[i-1], smooth_omegas[i-1], angles[i-1], smoothing, dt)
            smooth_positions[i] = s_pos
            smooth_vels[i] = s_vel
            smooth_omegas[i] = s_omega


        smooth_com = np.mean(smooth_positions, axis=1)     #calculate center of mass


        root, ext = os.path.splitext(file)
        save_path = f"{root}_{j}.mp4"

        phys_env = PhysicsEnvironment(n_robots)
        phys_env.generate_video(smooth_positions, smooth_com, angles, fpows, dt, save_path)     #frame_dt is in seconds
        print(f'Vid generated for {root}_{j}')
    
    
    
    
    
    #i could also generate plots over time here of omegas velocities to debug


    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
    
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