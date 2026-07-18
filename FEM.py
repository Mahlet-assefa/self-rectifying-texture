import numpy as np
import scipy . sparse as sp
import scipy . sparse . linalg as spla

from autocorelation import compute_autocorrelation, extract_peaks

def estimate_inverse_deformation ( vertices , triangles , B_eval ) :
    """
    Estimates phi ^{ -1} from inverse Jacobian observations .
      Parameters : vertices : (N, 2) array of mesh node coordinates in deformed domain Omega .
                triangles : (M, 3) array of mesh element connectivities .
                B_eval : (M, 2 , 2) array of target gradient matrices G(y),
    assumed to be piecewise constant per triangle .
    Returns :
        phi_inv : (N, 2) array of estimated rest coordinates for each vertex .
    """
    N = vertices . shape [0]

    # 1. Assemble the global stiffness matrix K
    # Equation : K_ij = \int \ nabla \ phi_j \ cdot \ nabla \ phi_i
    # Note : K depends only on the mesh geometry , so we only build it once .
    K = assemble_stiffness_matrix ( vertices , triangles )

    # 2. Assemble the load vectors b
    # Equation : b_i = \int G \ cdot \ nabla \ phi_i
    # Since phi ^{ -1} has two components (x and y), we extract two load vectors
    # corresponding to the two rows of the B_eval matrices .
    b_x , b_y = assemble_load_vectors ( vertices , triangles , B_eval )

    # 3. Regularize the system ( Handle the "+C" translation ambiguity )
    # We pin vertex 0 to the origin (0 , 0) to make the Poisson system wellposed
    # We must apply this modification to both systems independently .
    K_pinned , b_x_pinned = pin_vertex ( K . copy () , b_x , vertex_index =0 ,pinned_value =0.0) 
    _, b_y_pinned = pin_vertex ( K . copy () , b_y , vertex_index =0 ,
    pinned_value =0.0)

    # 4. Solve the linear systems ( Equation : Kc = b)
    c_x = spla . spsolve ( K_pinned , b_x_pinned )
    c_y = spla . spsolve ( K_pinned , b_y_pinned )

    # Combine into the final 2D inverse deformation field
    phi_inv = np . column_stack (( c_x , c_y ) )
    return phi_inv

def assemble_stiffness_matrix ( vertices , triangles ) :
    N = vertices.shape[0]
    row_indices = []
    col_indices = []
    data_values = []
    # 1. Loop over each triangle to compute its area and the gradients of its 3 linear shape functions ( constant vectors over the triangle ).
    for tri in triangles:
        coords = vertices[tri]
        grads, area = get_triangle_gradients_and_area(coords)
        K_local = area * (grads.T @ grads)
    # 3. Compute the 3x3 local stiffness matrix K_local .
        for i in range(3):
            for j in range(3):
                row_indices.append(tri[i])
                col_indices.append(tri[j])
                data_values.append(K_local[i, j])
    # 4. Scatter K_local into a global sparse matrix (e.g. , using sp. coo_matrix with row , col , data arrays for efficiency ).
    K_global = sp.coo_matrix((data_values, (row_indices, col_indices)), shape=(N, N))
    return K_global.tocsr()

def get_triangle_gradients_and_area(coords):
    # Create the 3x3 coordinate matrix
    X = np.ones((3, 3))
    X[:2, :] = coords.T  # Top two rows are x and y coordinates
    
    # Area of the triangle
    area = 0.5 * np.abs(np.linalg.det(X))
    
    # Inverse of coordinate matrix gives basis coefficients in its rows
    X_inv = np.linalg.inv(X)
    
    # The gradient components [dPhi/dx, dPhi/dy] are in the first two columns!
    # Column 0 has dPhi_i / dx for i = 1, 2, 3
    # Column 1 has dPhi_i / dy for i = 1, 2, 3
    # grads shape should be (2, 3) where grads[0, i] is dPhi_i/dx and grads[1, i] is dPhi_i/dy
    grads = X_inv[:, :2].T  # Take first two columns and transpose
    
    return grads, area

def assemble_load_vectors ( vertices , triangles , B_eval ) :
    #  Guide :
    #  1. Initialize b_x and b_y as zero - arrays of size N.
    b_x = np.zeros( vertices.shape[0] )
    b_y = np.zeros( vertices.shape[0] )
    #  2. Loop over each triangle

    for k, tri in enumerate(triangles):
        coords = vertices[tri]
        # 3. For each of the 3 local shape functions \phi_i , compute its gradient .
        grads, area = get_triangle_gradients_and_area(coords)
        G = B_eval[k]
        G_row_x = G[0, :]  # Shape: (2,)
        G_row_y = G[1, :]  # Shape: (2,)

        #  4. Multiply the area of the triangle by the dot product of the corresponding row of B_eval with \ nabla \ phi_i .
        # grads has shape (2, 3), so grads.T @ G_row_x has shape (3,)
        local_b_x = area * (grads.T @ G_row_x)
        local_b_y = area * (grads.T @ G_row_y)

        #  5. Add the results to the global vectors b_x and b_y at the correct indices
        for i in range(3):
            b_x[tri[i]] += local_b_x[i]
            b_y[tri[i]] += local_b_y[i]
            
            
    return b_x, b_y

def pin_vertex(K, b, vertex_index, pinned_value=0.0):
    # 1. Ensure K is a CSR matrix and copy it
    K_mod = K.tocsr().copy()
    b_mod = b.copy()
    
    # 2. Get the range of entries in the sparse data array for our target row
    r_start = K_mod.indptr[vertex_index]
    r_end = K_mod.indptr[vertex_index + 1]
    
    # 3. If pinned_value is not 0, adjust the load vector using the row values
    # (Since we are not zeroing the column, we use the row values to maintain consistency)
    for idx in range(r_start, r_end):
        neighbor_col = K_mod.indices[idx]
        b_mod[neighbor_col] -= K_mod.data[idx] * pinned_value

    # 4. Zero out all entries in that row
    K_mod.data[r_start:r_end] = 0.0
    
    # 5. Insert 1.0 directly onto the diagonal entry for this row
    # We find where the diagonal entry is located in this row
    diag_idx = np.where(K_mod.indices[r_start:r_end] == vertex_index)[0]
    if len(diag_idx) > 0:
        K_mod.data[r_start + diag_idx[0]] = 1.0
    
    # 6. Set the pinned target value in the load vector
    b_mod[vertex_index] = pinned_value
    
    return K_mod, b_mod

