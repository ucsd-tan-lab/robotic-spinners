import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import matplotlib.animation as animation


class PhysicsEnvironment():
    """
    Base class that handles only the physics simulation.
    Other environments should inherit from this class and add task-specific reward functions.
    """

    def __init__(self, n_robots):
        # Environment parameters
        self.n_robots = n_robots
        self.dt = 0.02

        #Physical parameters
        self.alpha = 0.7
        self.beta = 0.5
        self.R0 = 0.25
        self.f0 = 0.15
        self.gamma = 1.0

        #Collision handling parameters
        self.roll_factor = 0.05
        self.counter_omega_factor = 0.01

        # Robot parameters
        self.radius = 0.75
        self.mass = 1.0
        self.damping = 0.9   # linear drag coefficient

        # State variables
        self.pos = None      # [n_robots, 2]
        self.vel = None      # [n_robots, 2]
        self.omega = None    # [n_robots]. Positive value is clockwise rotation

        #Bookkeeping
        self.t = 0.0
        self.thetas = np.zeros(self.n_robots)  #for visualization, doesn't impact physics

    def reset_physics(self, pos, vel, omega, reset_t = True):
        """
        Initialize physics state with prescribed values.
        """
        self.pos = np.array(pos, dtype=float)
        self.vel = np.array(vel, dtype=float)
        self.omega = np.array(omega, dtype=float)
        if(reset_t):
            self.t = 0.0

    def compute_forces(self, pos, vel, w):
        """
        Compute forces between robots based on provided physics.
        w is numpy array of omega values.
        """
        forces = np.zeros_like(pos)

        for i in range(self.n_robots):
            for j in range(self.n_robots):
                if i == j:
                    continue
                rij = pos[j] - pos[i]
                dist = np.linalg.norm(rij)
                if dist < self.radius / 2.0:
                    raise Exception('error: Robots overlapped!')

                rhat = rij / dist

                # Radial force from robot j on robot i
                Fr = (self.alpha * np.abs(w[j]) / dist ) - self.beta / ((dist - 2*self.R0) ** 4) #np.abs if bots can spin both ways

                # Tangential force from robot j on robot i
                perp = np.array([-rhat[1], rhat[0]])
                Ft = self.f0 * w[j] / dist #check this

                forces[i] += Fr * rhat + Ft * perp
        # Linear drag
        forces -= self.damping * vel

        return forces

    def _ode_rhs(self, t, y, omega):
        """
        ODE RHS for inertial dynamics.
        State y = [x0,y0,vx0,vy0, x1,y1,vx1,vy1, ...]
        """
        y = y.reshape(self.n_robots, 4)
        pos = y[:, 0:2]
        vel = y[:, 2:4]

        forces = self.compute_forces(pos, vel, omega)

        dpos = vel
        dvel = forces / self.mass

        dydt = np.zeros_like(y)
        dydt[:, 0:2] = dpos
        dydt[:, 2:4] = dvel

        return dydt.reshape(-1)
    
    def _handle_collisions(self):
        """Handle robot collisions with rolling dynamics"""
        collision_count = 0
        old_omega = self.omega  #fixed bug by putting this outside for loop, order matters here
        old_omega = self.omega
        for i in range(self.n_robots - 1):
            for j in range(i + 1, self.n_robots):
                d_vec = self.pos[j] - self.pos[i]
                dist = np.linalg.norm(d_vec)
                
                if dist < 2 * self.radius:
                    collision_count += 1
                    n_vec = d_vec / dist
                    
                    # Prevent overlap
                    overlap = 2 * self.radius - dist
                    self.pos[i] -= 0.5 * overlap * n_vec
                    self.pos[j] += 0.5 * overlap * n_vec
                    
                    # Standard collision response
                    vi = self.vel[i].copy()
                    vj = self.vel[j].copy()
                    vi_n = np.dot(vi, n_vec)
                    vj_n = np.dot(vj, n_vec)
                    v_avg = 0.5 * (vi_n + vj_n) #conservation of momentum
                    self.vel[i] = vi - vi_n * n_vec + v_avg * n_vec
                    self.vel[j] = vj - vj_n * n_vec + v_avg * n_vec
                    
                    # Rolling (tangential) dynamics
                    T_vec = np.array([-n_vec[1], n_vec[0]])
                    self.vel[i] += self.roll_factor * (self.omega[j] * self.radius) * T_vec
                    self.vel[j] -= self.roll_factor * (self.omega[i] * self.radius) * T_vec
                    
                    # Torque exchange
                    torque_factor = self.counter_omega_factor * (old_omega[i] + old_omega[j])
                    self.omega[i] -= torque_factor
                    self.omega[j] -= torque_factor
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
            fun=lambda t, y: self._ode_rhs(t, y, self.omega),
            t_span=(0.0, self.dt),
            y0=y0,
            method="RK45",
            max_step=self.dt,
        )

        y_final = sol.y[:, -1].reshape(self.n_robots, 4)
        self.pos = y_final[:, 0:2]
        self.vel = y_final[:, 2:4]
        self.t += self.dt

        self.thetas += self.omega * self.dt
        collisions = self._handle_collisions() # Handle collisions

    ###########################################################################
    # Test utility
    ###########################################################################

    def test_physics(self, n_steps=500, render_freq=5, save_path='physics_test.mp4'):
        """
        Run a pure physics simulation to visually inspect dynamics.
        No learning, no rewards. Saves an mp4 video.
        """
        # Record history
        positions_history = []
        com_history = []
        omegas_history = []
        thetas_history = []

        for step in range(n_steps):
            if(step % render_freq == 0):
                positions_history.append(self.pos.copy())
                com_history.append(np.mean(self.pos, axis=0))
                omegas_history.append(self.omega.copy())
                thetas_history.append(self.thetas.copy())
            self.step_physics()
        print('Test physics simulation finished. Now animating...')
        frame_dt = self.dt * render_freq
        self.generate_video(positions_history, com_history, omegas_history, thetas_history, frame_dt, save_path)




    def generate_video(self, positions_history, com_history, omegas_history, thetas_history, frame_dt, save_path, target_location=None, team_colors = None):      #frame_dt is in seconds
        positions_history = np.array(positions_history)
        com_history = np.array(com_history)
        omegas_history = np.array(omegas_history)
        thetas_history = np.array(thetas_history)

        # Create animation
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)

        all_pos = positions_history.reshape(-1, 2)
        pad = 2.0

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
        robot_trails = []
        robot_rotations = []

        for i in range(self.n_robots):
            circle = Circle((0, 0), self.radius, alpha=0.8, edgecolor=team_colors[i], linewidth=2)
            ax.add_patch(circle)
            robot_circles.append(circle)
            trail, = ax.plot([], [], '-', linewidth=2, alpha=0.4)
            robot_trails.append(trail)
            rotation_line, = ax.plot([], [], 'b-', linewidth=2, alpha=0.7)
            robot_rotations.append(rotation_line)               #Line displaying current angular position

        com_trail, = ax.plot([], [], 'r--', linewidth=2, alpha=0.6)
        com_marker, = ax.plot([], [], 'r*', markersize=12)

        info_text = ax.text(0.02, 0.98, '', transform=ax.transAxes,
                            verticalalignment='top', fontsize=11,
                            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))

        def animate(frame):
            for i in range(self.n_robots):
                pos = positions_history[frame, i]
                robot_circles[i].center = pos

                # Color by angular velocity
                w = omegas_history[frame, i]
                w_norm = np.clip(0.5 + 0.5 * np.tanh(w / 2.0), 0.0, 1.0)
                robot_circles[i].set_facecolor(tuple(plt.cm.plasma(w_norm)))
                robot_circles[i].set_edgecolor(team_colors[i])   #in case matplotlib overrides
                # Trail
                start = max(0, frame - 50)
                robot_trails[i].set_data(
                    positions_history[start:frame+1, i, 0],
                    positions_history[start:frame+1, i, 1]
                )
                
                #Rotation line
                theta = thetas_history[frame, i]
                line_length = self.radius * 0.8
                end_x = line_length * np.cos(theta)
                end_y = line_length * np.sin(theta)
                robot_rotations[i].set_data([pos[0]+end_x, pos[0]-end_x], [pos[1]-end_y, pos[1]+end_y])

            com = com_history[frame]
            com_trail.set_data(com_history[:frame+1, 0], com_history[:frame+1, 1])
            com_marker.set_data([com[0]], [com[1]])

            info_text.set_text(
                f'Step: {frame}/{len(positions_history)-1}'
                f' Time (s): {frame*frame_dt:.2f}'                   
            )                                                                           

            return robot_circles + robot_trails + robot_rotations + [com_trail, com_marker, info_text]

        #skip frames to save time
        anim = animation.FuncAnimation(fig, animate, frames=len(positions_history), interval= 1000*frame_dt, blit=True)

        # Save mp4
        try:
            Writer = animation.writers['ffmpeg']
            writer = Writer(fps= 1.0 // frame_dt, bitrate=1800)
            anim.save(save_path, writer=writer)
            print(f'{save_path} saved successfully.')
        except Exception as e:
            print(f'Failed to save mp4: {e}')

        plt.close(fig)

        return {
            'positions': positions_history,
            'com': com_history,
            'omegas': omegas_history,
            'video_path': save_path
        }
    

############################################################################# main method 
def main():
    phys_env_1 = PhysicsEnvironment(n_robots=2)

    # init_pos = np.array([[0,0], [2,2], [4,5], [-2,0], [-4,-4], [-4,2]])
    # init_vel = np.zeros((phys_env_1.n_robots,2))
    # init_w = np.ones(phys_env_1.n_robots)*3.0

    init_pos = np.array([[0,0], [5,0]])
    init_vel = np.array([[0,0], [0,0]])
    init_w = np.array([2.0, -2.0])

    phys_env_1.reset_physics(init_pos, init_vel, init_w)
    phys_env_1.test_physics(n_steps=2000, render_freq=5,  save_path='physics_test_updates2.mp4')



if __name__ == "__main__":
    main()
