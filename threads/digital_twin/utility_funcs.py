import numpy as np

def align_to_x_axis(points, return_info=False):
    """
    Rotate 2D points so the best-fit axis THROUGH THE ORIGIN
    aligns with the x-axis. Helper function for making observations rotationally invariant.
    """
    
    points = np.asarray(points)
    if len(points) == 0:  #handle empty case to avoid thrown error, return empty list
        return []
    
    # Compute principal direction through origin
    _, _, Vt = np.linalg.svd(points, full_matrices=False)
    direction = Vt[0]  # dominant direction

    # Angle between this direction and x-axis
    theta = np.arctan2(direction[1], direction[0])

    # Rotation matrix
    R = np.array([
        [ np.cos(-theta), -np.sin(-theta)],
        [ np.sin(-theta),  np.cos(-theta)]
    ])
    rotated_points = points @ R.T

    if(return_info):
        return rotated_points, R
    else:
        return rotated_points



def get_sector_counts(points, omega, cloud_r, angle_bins, r_bins):
    """
    Utility function for robot observation. Generates a feature vector, adding up how much angular momentum is in each sector surrounding a robot.
    Points: (n_neighbors, 2)   Omega: (n_neighbors)
    """
    
    if len(points) == 0:  #handle empty case to avoid thrown error
        shape = (len(angle_bins) - 1) * (len(r_bins) - 1)
        return np.zeros(shape)
    
    #blur out the points, so we smoothly transition between states during crossovers
    cloud_num = 6
    all_points = []
    all_omega = []
    for i, pos in enumerate(points):
        cloud = generate_symmetric_cloud(pos, cloud_num, cloud_r)
        all_points.append(cloud)
        #keep track of omega
        all_omega.append(np.full(cloud_num, omega[i]))

    full_cloud = np.vstack(all_points)          # (cloud_num*N, 2)
    full_omega = np.concatenate(all_omega)   # (cloud_num*N,)

    #Convert points to polar coordinates
    x = full_cloud[:, 0]
    y = full_cloud[:, 1]
    r = np.hypot(x, y)
    theta = np.arctan2(y, x) # Returns values between -pi and pi   
    theta[theta < angle_bins[0]] += 2 * np.pi #if our angle_bins don't start at -pi, we shift the thetas appropriately so everything is binned
    

    # ---- Sum of omega per sector, represents angular momentum distribution ----
    omega_sums, _, _ = np.histogram2d(theta, r, bins=[angle_bins, r_bins], weights=full_omega)
    features = omega_sums.flatten() / cloud_num   #flatten and normalize

    return features

    

def generate_symmetric_cloud(center_point, cloud_num, r):
    """
    Utility function for robot observation. Generates a consistent point cloud: 1 center + cloud_num perimeter points.
    """
    x, y = center_point
    cloud = [[x, y]]
    
    angles = np.linspace(0, 2 * np.pi, cloud_num-1, endpoint=False)   #Generate points symmetrically around the circle
    
    for theta in angles:
        px = x + r * np.cos(theta)
        py = y + r * np.sin(theta)
        cloud.append([px, py])
        
    return np.array(cloud)


def punish_identical_fpow(fpow):
    mean_fpow = np.mean(fpow)
    if(mean_fpow <= 0.5):
        return (0.5-mean_fpow) * np.maximum(0.0, 0.05 - fpow)      #smoothly penalize actions saturated below 0.05
    else:
        return (mean_fpow-0.5) * np.maximum(0.0, fpow-0.95)      #smoothly penalize actions saturated above 0.95 



def main():

    fpow_test = np.array([0,0,0,0,0, 0.02, 0.5, 0.01])

    pen = punish_identical_fpow(fpow_test)
    print(pen)
    

if __name__ == "__main__":
    main()