import numpy as np
from math import factorial

def align_to_x_axis(points, return_info=False):
    """
    Rotate 2D points so the best-fit axis THROUGH THE ORIGIN
    aligns with the x-axis. Helper function for making observations rotationally invariant.
    """
    
    points = np.asarray(points)
    if len(points) == 0:  #handle empty case to avoid thrown error, return empty list
        return []
    
    try:
        _, _, Vt = np.linalg.svd(points, full_matrices=False)       # Compute principal direction through origin
        direction = Vt[0]  # dominant direction
    
    except np.linalg.LinAlgError:
        print("Warning: SVD did not converge. Using a random direction instead.")
        random_vec = np.random.randn(2)
        direction = random_vec / np.linalg.norm(random_vec)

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



def build_grid(N):
    """
    Creates the coordinate system on the unit disk, higher N is higher resolution.
    """

    L = 1.0
    x = np.linspace(-L, L, N)
    y = np.linspace(-L, L, N)
    X, Y = np.meshgrid(x, y)

    theta, r = np.arctan2(Y, X), np.sqrt(X**2 + Y**2)
    mask = r <= 1.0     #which values are within the original disk we asked for

    return r, theta, mask



def radial_zernike(n, m, r):
    m = abs(m)
    R = np.zeros_like(r)

    for k in range((n - m) // 2 + 1):
        coeff = ((-1)**k *
                 factorial(n - k) /
                 (factorial(k) *
                  factorial((n+m)//2 - k) *
                  factorial((n-m)//2 - k)))
        R += coeff * r**(n - 2*k)

    return R

def precompute_zernike_basis(r, theta, mask, Ntruncate):
    """
    Precompute all real Zernike basis functions on the grid.

    Returns
    -------
    basis : list of 2D arrays
        One array per Zernike mode.
    """

    basis = []

    for n in range(Ntruncate + 1):
        for m in range(-n, n + 1, 2):

            Rnm = radial_zernike(n, abs(m), r)

            if m > 0:
                Znm = Rnm * np.cos(m * theta)
            elif m < 0:
                Znm = Rnm * np.sin(abs(m) * theta)
            else:
                Znm = Rnm

            Znm[~mask] = np.nan

            el = 2 if m == 0 else 1
            Znm = Znm * np.sqrt((2*n + 2) / (el*np.pi))        #Neumann factor See wikipedia for normalization. We take the square root so now our basis is orthonormal on the unit disk.
                                                            # Note that it's not perfect, by discretizing the grid we introduce some errors. An alternative would be to calculate the normalization by 
                                                            # squaring all pixel values of a basis mode but that still isn't perfect since the original Znm assume the unit disk is continuous.

            basis.append(Znm)
    
    basis = np.array(basis)
    return basis

def find_closest_Zernike(position, N, basis):
    """
    Find the closest grid point on the unit circle to (x, y), with grid size N.
    Then return the precomputed value of all Zernike modes at that point, or zeros if we are outside the disk.

    """
    x = position[0]
    y = position[1]
    h = 2.0 / (N - 1)       # grid spacing
    
    # Reject points outside the disk
    if x*x + y*y > 1.0:
        return np.zeros_like(basis[:, 0, 0])

    
    # Convert coordinates to nearest grid indices
    j = int(round((x + 1.0) / h))   # column
    i = int(round((y + 1.0) / h))   # row

    b = basis[:, i, j]

    if np.any(np.isnan(b)):                     #fallback if we somehow round outside the mask region, only happens when crossing the border
        return np.zeros_like(b)    
    else:
        return b       #returns a 1D array of the magnitude of each Zernike mode at the grid point

    




def main():

    points = np.array([[1.0,2.0], [np.nan, 2.0], [5.0, 1.0]])

    rot_points = align_to_x_axis(points)
    print(rot_points)

    isNan = np.any(np.isnan(rot_points))
    print(isNan)

if __name__ == "__main__":
    main()