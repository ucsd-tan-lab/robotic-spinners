import numpy as np
#from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import matplotlib.animation as animation
from collections import deque


class PhysicsEnvironment():
    """
    Base class that handles only the physics simulation.
    Other environments should inherit from this class and add task-specific reward functions.

    Naming note: Throughout this project, state variables pos, vel, omega, fpow, and theta refer to the swarm state vector (states of all n_robots at one timepoint).
    If I use bot_omega, that is only referring to one bot. If I use plurals like omegas or omega_history, that refers to the statevectors for all timepoints.
    Everything in expressed in meters, kilograms, seconds. For the simulation units we use 1 meter = bot radius, 1 kg = bot mass, and time is in regular seconds. 
    To convert, use in real life that bot radius is roughly 0.05 meters, and bot mass is roughly 0.2 kg.

    """

    def __init__(self, n_robots, barrier_rad=None, experiment=False, seed=None):
        # Environment parameters.
        self.n_robots = n_robots
        self.dt = 0.2   #(s) Typically 0.1.

        self.simsteps_per_dt = 20      # How many integration steps per dt? I've been doing a simstep every 0.01s.

        self.rng = np.random.default_rng(seed)


        #Physical parameters.

        self.radius = 1.0      # Bot radius (m)
        self.R_mag = 0.6         # Radius at which magnets are placed (m). Ensure that the softcore repulsion never allows magnets to contact, or sim might diverge.
        self.mass = 1.0         # Bot mass (kg)
        self.I_rot = 0.5       # Rotational inertia (kg m^2)

        self.alpha = 0.25    # Inward flow rate when bots are one diameter apart and fpow=1 (m/s)
        self.beta = 0.0  # magnetic repulsion strength when bots are one diameter apart (N)
        self.cutoff = 6*self.radius  # No long-distance interactions beyond this point (m)
        
        self.L_soft = 0.1  # length scale at which softcore repulsion happens (m)
        self.sigma = 10   # strength of softcore repulsion when overlap is L_soft (N)
        self.max_soft = 10  # the normal force cannot exceed max_soft * sigma
        
       
        self.mu_k = 0.8   # coefficient of contact kinetic friction (unitless).
        self.q_damp = 1.25   # Quadratic drag coefficient   (kg/m)
        self.q_fan_drag = 2.0   #Captures the fact that linear drag increases with fpow (kg/s)
        self.fan_torque = 2.5     # Ability of the fan to create angular acceleration (N*m)
        self.torque_drag = 0.1        # Frictional torque from fluid (kg * m^2)      
        self.magnus_coeff = 0.25      #Magnus effect. (kg)


        # State variables
        self.pos = None      #shape is [n_robots, 2] (m)
        self.vel = None      # [n_robots, 2] (m/s)
        self.omega = None    # [n_robots]. Positive value is clockwise rotation (1/s)
        self.fpow = None     # [n_robots]. Power input to each robot, between 0 and 1. Robots have control over this. (unitless)

        #Noise simulating persistent flows in the pool:
        self.pers_k = 0.4   #This is the spring constant, keeping the persistent flows close to zero. The PDF std of the biases will go to pers_scale**2 / (2 * pers_k)
        self.pers_scale = 0.05
        self.pers_flow = self.rng.normal(0.0, self.pers_scale, (self.n_robots, 2))      # This is added to the effective flow field at each timestep


        #Boundary on the pool
        self.barrier_rad = barrier_rad

        self.experiment = experiment    #True if we're running an experiment, False if it's a simulation
        

        #Bookkeeping
        self.t = 0.0    # (s)
        self.theta = np.zeros(self.n_robots)  #for visualization, doesn't impact physics




    def reset_physics(self, pos, vel, omega, fpow=None, theta=None, reset_bound = 12.0, reset_t=True):
        """
        Initialize physics state with prescribed values. If the initial positions are overlapping or outside the bounds, then randomly place robots within the bounds until its valid.
        Do not check positions for experiment=True, because we don't want to randomly rearrange the real experiments.
        """
        
        self.n_robots = (pos.shape)[0]
        
        self.vel = np.array(vel, dtype=float)
        self.omega = np.array(omega, dtype=float)
        if(fpow is not None):
             self.fpow = np.array(fpow, dtype=float)
        else:
            self.fpow = np.zeros(self.n_robots, dtype=float)
        if(theta is not None):
            self.theta = np.array(theta, dtype=float)
        else:
            self.theta = np.zeros(self.n_robots)
        if(reset_t):
            self.t = 0.0

        self.pers_flow = self.rng.normal(0.0, self.pers_scale, (self.n_robots, 2))

        pos = np.array(pos, dtype=float)

        if(not self.experiment):
            diam = 2 * self.radius  # minimum distance to prevent overlap
            max_tries = 1000
            
            for i in range(self.n_robots):
                j = 0
                tries = 0
                while(j < self.n_robots):
                    if (tries > max_tries):
                        raise Exception('Error: It is too difficult to initialize the simulation properly')
                    if (i==j):
                        j += 1
                        continue
                    
                    rij = pos[i] - pos[j]     #check for overlaps
                    dist = np.linalg.norm(rij)
                    r_coord = np.linalg.norm(pos[i]) #check that we're inside the bounds
                    
                    if (dist < diam) or (r_coord > reset_bound):
                        length = np.sqrt(self.rng.uniform(0, 1)) * reset_bound                    
                        angle = np.pi * self.rng.uniform(0, 2)
                        x = length * np.cos(angle)
                        y = length * np.sin(angle)     #this code uniformly samples points on the bounded disk

                        pos[i] = np.array([x, y])
                        j = 0       # we have to recheck again for any overlaps after moving.
                        tries += 1
                    else:
                        j += 1       

        self.pos = pos



    def forces_n_torques(self):
        """
        Compute forces and torques between every pair of robots (radial attraction, magnetic repulsion, etc). Also compute individual forces and torques (drag, angular acceleration from fan, etc)
        """

        pos = self.pos
        vel = self.vel
        w = self.omega
        fpow = self.fpow
        
        forces = np.zeros_like(pos)
        torques = np.zeros_like(w)
        radial_flows = np.zeros_like(vel)

        for i in range(self.n_robots-1):
            for j in range(i+1, self.n_robots):         # iterate over every pair of robots only once
                if i == j:
                    continue
                rij = pos[j] - pos[i]
                dist = np.linalg.norm(rij)

                
                
                if(dist>self.cutoff):
                    pass
                elif(dist < self.radius):
                    raise Exception('error: Robots overlapped!')
                else:
                    rhat = rij / dist
                    diam = self.radius * 2.0
                    
                    Bforce = self.beta * ((diam - 2*self.R_mag) / (dist - 2*self.R_mag))**4         # magnetic repulsion force between the pair. This is reciprocal and obeys Newtons third law
                    forces[i] -= Bforce * rhat
                    forces[j] += Bforce * rhat
                    
                    # Radial force from robot j on robot i 
                    flow_i = (self.alpha * fpow[j]) * (diam / dist)**2   
                    # Radial force from robot i on robot j. Attraction depends on fan power, so it is nonreciprocal
                    flow_j = (self.alpha * fpow[i]) * (diam / dist)**2
                    radial_flows[i] += flow_i * rhat
                    radial_flows[j] -= flow_j * rhat


                    # Contact forces and torques
                    
                    if(dist < diam):
                        F_elastic = self.sigma * ((diam - dist) / self.L_soft)**6        # Soft-core repulsion that rapidly increases

                        rel_vel = vel[j] - vel[i]
                        v_normal = np.dot(rel_vel, rhat) # Positive if moving away, negative if colliding
                        
                        if (F_elastic > self.max_soft * self.sigma):
                            (f'Warning: Normal force was very large ({F_elastic}) during a collision at {self.t} seconds.')       # otherwise collisions are explosive
                            F_elastic = self.max_soft * self.sigma

                        if(v_normal > 0):
                            F_normal = F_elastic / 1.5
                        else:
                            F_normal = F_elastic * 1.5      #this makes the collision not a conservative force, dissipating some energy.
                        


                        rperp = np.array([-rhat[1], rhat[0]])

                        v_i_tangent = np.dot(vel[i], rperp)     # Linear velocity component along the tangent
                        v_j_tangent = np.dot(vel[j], rperp)
                        v_i_surf = (w[i] * self.radius) - v_i_tangent       #velocities of contact surfaces
                        v_j_surf = -(w[j] * self.radius) - v_j_tangent

                        # Relative sliding velocity of bot j relative to bot i
                        v_slip = v_j_surf - v_i_surf
                        if v_slip != 0:
                            f_sign = np.sign(v_slip)
                        else:
                            f_sign = 0.0

                        #randomly inject an impulse normal force (10 * self simstepdt), with it being more likely at faster rel sliding velocity

                        
                        forces[i] -= F_normal * rhat    
                        forces[j] += F_normal * rhat        #reciprocal normal forces for now
                        
                        F_perp = self.mu_k * F_normal * f_sign  # magnitude and direction of kinetic friction force
                        
                        forces[i] -= F_perp * rperp 
                        forces[j] += F_perp * rperp

                        torques[i] += F_perp * self.radius       #friction force also torques the bots
                        torques[j] += F_perp * self.radius



        #Now for the individual forces and torques

        # TEMP: Include a global circulation or inward flow
        # global_flows = np.zeros_like(vel)
        # global_omega = 0.1      #(rad/s)
        # global_vr = -0.05
        # for i in range(self.n_robots):
        #     vtheta = np.array([pos[i,1], -pos[i,0]]) * global_omega
        #     vr = np.array([pos[i,0], pos[i,1]]) * global_vr
        #     global_flows[i] = vtheta + vr
        # radial_flows = radial_flows + global_flows

        
        rel_vel = vel - (radial_flows) + self.pers_flow                                #relative motion of bots through the water
        speed = np.linalg.norm(rel_vel, axis=1, keepdims=True)     

        forces -= self.q_damp * speed * rel_vel   #quadratic drag
        forces -= self.q_fan_drag * np.abs(fpow[:, None]) * rel_vel        #quadratic drag on rotation (fpow multiplied by velocity)

        forces += self.magnus_coeff * np.column_stack((vel[:, 1], -vel[:, 0])) * w[:, np.newaxis]     #the magnus force is omega*velocity, in a direction perpendicular to the velocity. Should I use omega or fpow?
                                                                                                        #previously I was using rel_vel, but this prevents orbiting.
        if self.barrier_rad is not None:
            r_dist = np.linalg.norm(pos, axis=1)
    
            # Mask for agents that are strictly outside the pool radius
            outside = r_dist > self.barrier_rad
            if np.any(outside):
                forces[outside] -= (pos[outside] / r_dist[outside, np.newaxis])     #inward force of magnitude 1
        

        torques += self.fan_torque * fpow      #fan causing rotation
        torques -= self.torque_drag * w * np.abs(w)      #quadratic drag on spinning
        
        return forces, torques

    
    
    def step_physics(self):
        """
        Advance physics by one timestep of self.dt. May integrate multiple times per self.dt interval to increase accuracy.
        """
        
        self.pers_flow += (-self.pers_k * self.pers_flow * self.dt) + (self.rng.normal(0.0, self.pers_scale, (self.n_robots,2)) * np.sqrt(self.dt))     #update persistent random flows
        
        dt = (self.dt / self.simsteps_per_dt)       #dt per each physics update. This allows us to calculate interbot forces more often, especially helpful for softcore repulsion forces to converge
        
        for _ in range(self.simsteps_per_dt):
            forces, torques = self.forces_n_torques()
            self.vel += (forces / self.mass) * dt
            self.omega += (torques / self.I_rot) * dt
            
            self.pos += self.vel * dt      # position update using new velocity (semi-implicit Euler)
            self.theta += self.omega * dt
        
            self.t += dt



    
    
    
    
    
    
    
    
    
    
    ###########################################################################
    # Test utility
    ###########################################################################

    def test_physics(self, n_steps=500, exp_fpows = None, render_freq=5, save_path='physics_test.mp4'):
        """
        Run a physics simulation to visually inspect dynamics.
        No learning, no rewards. Saves an mp4 video. If exp_fpows are given, we test the physics using a predetermined set of actions
        """
        # Record history
        pos_history = []
        vel_history = []
        com_history = []
        omega_history = []
        thetas_history = []
        fpow_history = []


        for step in range(n_steps):
            if(step % render_freq == 0):
                pos_history.append(self.pos.copy())
                vel_history.append(self.vel.copy())
                com_history.append(np.mean(self.pos, axis=0))
                omega_history.append(self.omega.copy())
                thetas_history.append(self.theta.copy())
                fpow_history.append(self.fpow.copy())

            if(exp_fpows is not None):
                self.fpow = exp_fpows[step]

            self.step_physics()
            


        print('Test physics simulation finished. Now animating...')
        frame_dt = self.dt * render_freq
        self.generate_video(pos_history, com_history, thetas_history, fpow_history, frame_dt, save_path)



    def generate_video(self, pos_history, com_history, thetas_history, fpow_history, frame_dt, save_path, ep_rewards=None, ep_Qvals=None, target_location=None, team_colors=None, speedup=3.0, pdf_frames=None):      
        """
        Given generated trajectories, output an mp4 video. 
        Optionally, it can also display rewards over time, the target location, and separately color teams. 
        If self.barrier_rad is not None, it will draw the boundary.
        """
        
        pos_history = np.array(pos_history)
        com_history = np.array(com_history)
        thetas_history = np.array(thetas_history)
        fpow_history = np.array(fpow_history)
        
        ep_rewards = np.zeros(len(pos_history)) if ep_rewards is None else np.array(ep_rewards)
        ep_Qvals = np.zeros(len(pos_history)) if ep_Qvals is None else np.array(ep_Qvals)


        # Create animation
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_aspect('equal')
        ax.grid(False)

        all_pos = pos_history.reshape(-1, 2)
        pad = 1.0

        # Draw pool circle and set camera bounds appropriately
        b_r = self.barrier_rad
        if b_r is not None:
            pool_circle = Circle((0, 0), b_r, facecolor='none', edgecolor='black', linewidth=2, zorder=1)
            ax.add_patch(pool_circle)
            
            # Center the camera on the pool and ensure we see all of it plus the padding
            ax.set_xlim(-b_r - pad, b_r + pad)
            ax.set_ylim(-b_r - pad, b_r + pad)
        else:
            # Fallback to original framing based on history positions
            if(target_location is not None):
                xs = np.concatenate([all_pos[:, 0], [target_location[0]]])
                ys = np.concatenate([all_pos[:, 1], [target_location[1]]])
            else:
                xs = all_pos[:, 0]
                ys = all_pos[:, 1]
            ax.set_xlim(xs.min() - pad, xs.max() + pad)
            ax.set_ylim(ys.min() - pad, ys.max() + pad) #set axis limits so we can see everything

        if(target_location is not None):
            target_pin = ax.plot([target_location[0]],[target_location[1]], linestyle = 'None', marker='*', markersize=18, color='gold', markeredgecolor='k',zorder=10)

        if team_colors is None:
            team_colors = ['black'] * self.n_robots

        robot_circles = []
        robot_rotations = []
        robot_trails = []
        
        # Calculate trailing frame history length equivalent to 60s of true time
        trail_len_frames = int(round(100.0 / frame_dt))
        # Keep track of recent positions for each robot
        robot_histories = [deque(maxlen=trail_len_frames) for _ in range(self.n_robots)]
        com_history_deque = deque(maxlen=trail_len_frames)

        for i in range(self.n_robots):
            circle = Circle((0, 0), self.radius, alpha=0.8, edgecolor=team_colors[i], linewidth=2)
            ax.add_patch(circle)
            robot_circles.append(circle)
            rotation_line, = ax.plot([], [], 'k-', linewidth=3, alpha=0.7)          #k- is a solid black line
            robot_rotations.append(rotation_line)               #Line displaying current angular position
            
            # Faint trails that fade over time
            trail_line, = ax.plot([], [], color=team_colors[i], linestyle='-', linewidth=1.5, alpha=0.2, zorder=2)
            robot_trails.append(trail_line)

        com_trail, = ax.plot([], [], 'r--', linewidth=2, alpha=0.4, zorder=2)
        com_marker, = ax.plot([], [], 'r*', markersize=12)

        info_text = ax.text(0.02, 0.98, '', transform=ax.transAxes,
                            verticalalignment='top', fontsize=11,
                            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))

        def animate(frame):
            for i in range(self.n_robots):
                pos = pos_history[frame, i]
                robot_circles[i].center = pos

                # Color by fpow
                w = fpow_history[frame, i]
                w_norm = np.clip(w, 0.0, 1.0)
                robot_circles[i].set_facecolor(tuple(plt.cm.Blues(w_norm)))
                robot_circles[i].set_edgecolor(team_colors[i])   #in case matplotlib overrides
                
                # Rotation line
                theta = thetas_history[frame, i]
                line_length = self.radius * 0.8
                end_x = line_length * np.cos(theta)
                end_y = line_length * np.sin(theta)
                robot_rotations[i].set_data([pos[0]+end_x, pos[0]-end_x], [pos[1]-end_y, pos[1]+end_y])
                
                # Update trail data
                robot_histories[i].append(pos)
                trail_pts = np.array(robot_histories[i])
                robot_trails[i].set_data(trail_pts[:, 0], trail_pts[:, 1])

            com = com_history[frame]
            com_history_deque.append(com)
            com_trail_pts = np.array(com_history_deque)
            com_trail.set_data(com_trail_pts[:, 0], com_trail_pts[:, 1])
            com_marker.set_data([com[0]], [com[1]])

            info_text.set_text(
                f'Frame: {frame}/{len(pos_history)-1}'
                f' T(s): {frame*frame_dt:.2f}'
                f' Cum_reward: {ep_rewards[frame]:.2f}'
                f' AveQ: {ep_Qvals[frame]:.2f}'                                     
            )                                                                                 

            return robot_circles + robot_rotations + robot_trails + [com_trail, com_marker, info_text]


        #savepdf of first frame  
        # animate(0)
        # fig.savefig(
        #     f"firstframe.pdf",
        #     bbox_inches="tight"
        # )

        
        # Incorporate the speedup factor into the live playback interval
        anim = animation.FuncAnimation(fig, animate, frames=len(pos_history), interval=(1000 * frame_dt) / speedup, blit=True)

        # Save mp4
        try:
            Writer = animation.writers['ffmpeg']
            # Incorporate speedup factor into the saved video frame rate
            writer = Writer(fps=(speedup // frame_dt), bitrate=1800)
            anim.save(save_path, writer=writer)
            print(f'{save_path} saved successfully.')
        except Exception as e:
            print(f'Failed to save mp4: {e}')

        
  
        plt.close(fig)

    
    

############################################################################# main method 
def main():

    n_robots = 2
    phys_env_1 = PhysicsEnvironment(n_robots=n_robots, barrier_rad=7.0, experiment=True)

    # L = np.sqrt(phys_env_1.n_robots - 1) * 2.5    #giving bots a reasonable amount of space
    # init_pos = np.random.uniform(-L/2.0, L/2.0, (phys_env_1.n_robots, 2))
    # init_vel = -0.0*init_pos
    # init_w = np.zeros(phys_env_1.n_robots)
    
    # init_fpow = np.ones(phys_env_1.n_robots)


    init_pos = np.array([[-2.0,0], [2.0,0]])
    init_vel = np.zeros((n_robots, 2))
    init_w = np.ones(n_robots)*0.0
    init_fpow = np.array([1.0, 1.0])

    phys_env_1.reset_physics(init_pos, init_vel, init_w, init_fpow)
    phys_env_1.test_physics(n_steps=500, render_freq=1, save_path='control.mp4')



if __name__ == "__main__":
    main()