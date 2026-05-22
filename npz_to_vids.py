import numpy as np
import os
from threads.digital_twin.physics_environment import PhysicsEnvironment


#Converts saved npz trajectories into videos
#Npz files are in this format: np.savez(save_path, positions=positions_history, com=com_history, omegas=omegas_history, thetas=thetas_history, frame_dt = self.dt)


if __name__ == "__main__":
    
    filelist = ['training_trajs_csvtest.npz']

    for file in filelist:
        data = np.load(file)
        positions = data['positions']
        com = data['com']
        omegas = data['omegas']
        fpows = data['fpows']
        thetas = data['thetas']
        frame_dt = data['frame_dt']
        
        root, ext = os.path.splitext(file)
        save_path = f"{root}.mp4"

        n_robots = (omegas.shape)[1]
        phys_env = PhysicsEnvironment(n_robots)
        phys_env.generate_video(positions, com, thetas, fpows, frame_dt, save_path)     #frame_dt is in seconds
        print(f'Vid generated for {root}')


