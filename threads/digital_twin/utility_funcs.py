import numpy as np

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