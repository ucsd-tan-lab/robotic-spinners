import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import matplotlib.animation as animation
from collections import deque


class PhysicsEnvironment():
    """
    Base class that handles only the physics simulation.
    Other environments should inherit from this class and add task-specific reward functions.
    """

    def __init__(self, n_robots):
        # Environment parameters
        self.n_robots = n_robots
        self.dt = 0.1

        #Physical parameters
        self.alpha = 0.1    #attraction ~0.7
        self.beta = 0.0     #magnetic repulsion
        self.cutoff = 10.0
        self.R0 = 0.25      #location of magnets
        self.f0 = 0.0 #1.0      #transverse force ~0.15
        self.omega_max = 3.0
        self.domega = 1.0 * self.dt    #max step omega can take is dw/dt * simulation step

        #Collision handling parameters. These two should be related by rotational inertia of robot.
        self.roll_factor = 0.05            
        self.counter_omega_factor = 0.2

        # Robot parameters
        self.radius = 1.0
        self.mass = 1.0
        self.damping = 0.1   # quadratic drag coefficient

        # State variables
        self.pos = None      # [n_robots, 2]
        self.vel = None      # [n_robots, 2]
        self.omega = None    # [n_robots]. Positive value is clockwise rotation
        self.fpow = None     # [n_robots]. Power input to each robot, between 0 and 1. Robots have control over this.

        #Bookkeeping
        self.t = 0.0
        self.thetas = np.zeros(self.n_robots)  #for visualization, doesn't impact physics


    def reset_physics(self, pos, vel, omega, fpow=None, theta=None, reset_t=True):
        """
        Initialize physics state with prescribed values.
        """
        self.pos = np.array(pos, dtype=float)
        self.vel = np.array(vel, dtype=float)
        self.omega = np.array(omega, dtype=float)
        if(fpow is not None):
             self.fpow = np.array(fpow, dtype=float)
        else:
            self.fpow = np.zeros(self.n_robots, dtype=float)
        if(theta is not None):
            self.thetas = np.array(theta, dtype=float)
        else:
            self.thetas = np.zeros(self.n_robots)
        if(reset_t):
            self.t = 0.0

    def compute_forces(self, pos, vel):
        """
        Compute forces between robots based on provided physics.
        """

        forces = np.zeros_like(pos)
        w = self.omega
        fpow = self.fpow

        for i in range(self.n_robots-1):
            for j in range(i+1, self.n_robots):         #iterate over every pair of robots only once
                if i == j:
                    continue
                rij = pos[j] - pos[i]
                dist = np.linalg.norm(rij)

                if(dist>self.cutoff):
                    pass
                else:
                    rhat = rij / dist
                    if dist < self.radius / 2.0:
                        pass
                        #raise Exception('error: Robots overlapped!')
                    
                    Bforce = self.beta / ((dist - 2*self.R0) ** 4)          #magnetic repulsion force between the pair
                    
                    # Radial force from robot j on robot i
                    Fr_i = (self.alpha * fpow[j]) / (dist**2)  - Bforce  #attraction depends on fan power
                    # Radial force from robot i on robot j
                    Fr_j = (self.alpha * fpow[i]) / (dist**2)  - Bforce

                    # Tangential force from robot j on robot i. This depends on the robots omega, which drags the water with it.
                    perp = np.array([-rhat[1], rhat[0]])
                    Ft_i = self.f0 * w[j] / (dist**2)
                    # Tangential force from robot i on robot j.
                    Ft_j = self.f0 * w[i] / (dist**2)

                    forces[i] += Fr_i * rhat + Ft_i * perp
                    forces[j] -= Fr_j * rhat + Ft_j * perp  #subtract since rhat and perp are reversed
        
        #Quadratic drag
        forces -= self.damping * np.linalg.norm(vel) * vel

        return forces

    def _ode_rhs(self, t, y):
        """
        ODE RHS for inertial dynamics.
        State y = [x0,y0,vx0,vy0, x1,y1,vx1,vy1, ...]
        """
        y = y.reshape(self.n_robots, 4)
        pos = y[:, 0:2]
        vel = y[:, 2:4]

        forces = self.compute_forces(pos, vel)
        dpos = vel
        dvel = forces / self.mass

        dydt = np.zeros_like(y)
        dydt[:, 0:2] = dpos
        dydt[:, 2:4] = dvel

        return dydt.reshape(-1)
    
    def _handle_collisions(self):
        """Handle robot collisions with rolling dynamics"""
        collision_count = 0

        dpos = np.zeros((self.n_robots, 2))  #fixed bug by applying changes after all forces are calculated. otherwise order of loop matters
        dvel = np.zeros((self.n_robots, 2))
        domega = np.zeros(self.n_robots)

        for i in range(self.n_robots - 1):
            for j in range(i + 1, self.n_robots):
                d_vec = self.pos[j] - self.pos[i]
                dist = np.linalg.norm(d_vec)
                
                if dist < 2 * self.radius:
                    collision_count += 1
                    n_vec = d_vec / dist
                    
                    # Prevent overlap
                    overlap = 2 * self.radius - dist
                    dpos[i] += -(0.5 * overlap + self.radius/100.0) * n_vec       #extra value for a slight bounce back
                    dpos[j] += (0.5 * overlap + self.radius/100.0) * n_vec

                    # Standard collision response
                    vi = self.vel[i].copy()
                    vj = self.vel[j].copy()
                    vi_n = np.dot(vi, n_vec)
                    vj_n = np.dot(vj, n_vec)
                    v_avg = 0.5 * (vi_n + vj_n) #conservation of momentum
                    dvel[i] += - vi_n * n_vec + v_avg * n_vec
                    dvel[j] += - vj_n * n_vec + v_avg * n_vec
                    
                    # Rolling (tangential) dynamics, conserves momentum
                    T_vec = np.array([-n_vec[1], n_vec[0]])
                    tang_v = self.roll_factor * (self.omega[i] + self.omega[j]) * self.radius * T_vec       #next level approx would take velocities into account
                    dvel[i] += tang_v
                    dvel[j] -= tang_v
                    
                    #reciprocal Torque exchange
                    torque_factor = self.counter_omega_factor * (self.omega[i] + self.omega[j])
                    domega[i] += -torque_factor
                    domega[j] += -torque_factor
        
        self.pos = self.pos + dpos
        self.vel = self.vel + dvel
        self.omega = self.omega + domega        #update

        return collision_count
    

    def step_physics(self):
        """
        Advance physics by one timestep using solve_ivp.
        """
        y0 = np.zeros((self.n_robots, 4))
        y0[:, 0:2] = self.pos
        y0[:, 2:4] = self.vel
        y0 = y0.reshape(-1)

        sol = solve_ivp(
            fun=lambda t, y: self._ode_rhs(t, y),
            t_span=(0.0, self.dt),
            y0=y0,
            method="RK45",
            max_step=self.dt,
        )

        y_final = sol.y[:, -1].reshape(self.n_robots, 4)
        self.pos = y_final[:, 0:2]
        self.vel = y_final[:, 2:4]

        target_omega = self.fpow * self.omega_max                       #allowing omega to smoothly adjust to fan power
        d_omega = np.clip(target_omega-self.omega,  -self.domega, self.domega)  #setting a maximum rate of change of omega
        self.omega = self.omega + d_omega # simple incremental update.
        self._handle_collisions()
        self.thetas += self.omega * self.dt
        
        self.t += self.dt


    ###########################################################################
    # Test utility
    ###########################################################################

    def test_physics(self, n_steps=500, exp_fpows = None, pool_rad=None, render_freq=5, save_path='physics_test.mp4'):
        """
        Run a pure physics simulation to visually inspect dynamics.
        No learning, no rewards. Saves an mp4 video.
        """
        # Record history
        positions_history = []
        com_history = []
        omegas_history = []
        thetas_history = []
        fpows_history = []

        for step in range(n_steps):
            if(step % render_freq == 0):
                positions_history.append(self.pos.copy())
                com_history.append(np.mean(self.pos, axis=0))
                omegas_history.append(self.omega.copy())
                thetas_history.append(self.thetas.copy())
                fpows_history.append(self.fpow.copy())

            if(exp_fpows is not None):
                self.fpow = exp_fpows[step]

            self.step_physics()
        print('Test physics simulation finished. Now animating...')
        frame_dt = self.dt * render_freq
        self.generate_video(positions_history, com_history, thetas_history, fpows_history, frame_dt, save_path, pool_rad=pool_rad)



    def generate_video(self, positions_history, com_history, thetas_history, fpows_history, frame_dt, save_path, ep_rewards=None, target_location=None, team_colors=None, pool_rad=None, speedup=3.0):      #frame_dt is in seconds
            positions_history = np.array(positions_history)
            com_history = np.array(com_history)
            thetas_history = np.array(thetas_history)
            fpows_history = np.array(fpows_history)
            if ep_rewards is None:
                ep_rewards = np.zeros(len(positions_history))
            else:
                ep_rewards = np.array(ep_rewards)
            

            # Create animation
            fig, ax = plt.subplots(figsize=(8, 8))
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)

            all_pos = positions_history.reshape(-1, 2)
            pad = 2.0

            # Draw pool circle and set camera bounds appropriately
            if pool_rad is not None:
                pool_circle = Circle((0, 0), pool_rad, facecolor='none', edgecolor='black', linewidth=2, zorder=1)
                ax.add_patch(pool_circle)
                
                # Center the camera on the pool and ensure we see all of it plus the padding
                ax.set_xlim(-pool_rad - pad, pool_rad + pad)
                ax.set_ylim(-pool_rad - pad, pool_rad + pad)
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
            trail_len_frames = int(round(30.0 / frame_dt))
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
                    pos = positions_history[frame, i]
                    robot_circles[i].center = pos

                    # Color by fpow
                    w = fpows_history[frame, i]
                    w_norm = np.clip(w, 0.0, 1.0)
                    robot_circles[i].set_facecolor(tuple(plt.cm.plasma(w_norm)))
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
                    f'Step: {frame}/{len(positions_history)-1}'
                    f' T(s): {frame*frame_dt:.2f}'
                    f' Cum_reward: {ep_rewards[frame]:.2f}'                                     
                )                                                                                 

                return robot_circles + robot_rotations + robot_trails + [com_trail, com_marker, info_text]

            #skip frames to save time
            # Incorporate the speedup factor into the live playback interval
            anim = animation.FuncAnimation(fig, animate, frames=len(positions_history), interval=(1000 * frame_dt) / speedup, blit=True)

            # Save mp4
            try:
                Writer = animation.writers['ffmpeg']
                # Incorporate speedup factor into the saved video frame rate
                writer = Writer(fps=(1.0 // frame_dt) * speedup, bitrate=1800)
                anim.save(save_path, writer=writer)
                print(f'{save_path} saved successfully.')
            except Exception as e:
                print(f'Failed to save mp4: {e}')

            plt.close(fig)
    

############################################################################# main method 
def main():
    phys_env_1 = PhysicsEnvironment(n_robots=8)

    init_pos = np.array([[0,0], [2,0], [5,10], [7,0], [12,0], [13,2], [15,-8], [17,0]])
    init_vel = np.zeros((phys_env_1.n_robots,2))
    init_w = np.zeros(phys_env_1.n_robots)
    
    init_fpow = np.ones(phys_env_1.n_robots)
    init_fpow [-1] = 0.0
    init_fpow [0] = 0.0

    # init_pos = np.array([[0,0], [3,0]])
    # init_vel = np.array([[2.0, 0], [-2.0, 0]])
    # init_w = np.array([3.0, 1.0])
    # init_fpow = np.array([1.0, 1.0])

    phys_env_1.reset_physics(init_pos, init_vel, init_w, init_fpow)
    phys_env_1.test_physics(n_steps=2000, render_freq=1, save_path='low_drag.mp4')



if __name__ == "__main__":
    main()