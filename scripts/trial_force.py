"""
Compare the NumPy force calculation with labels on four benzene frames
"""

from ase import Atoms
import numpy as np

from dscribe.descriptors import SOAP


####################################################################
################# Predefined parameters ############################

soap = SOAP(
    species=["C", "H"],
    n_max=12,
    l_max=8,
    r_cut=6.0,
    sigma=0.75,
    periodic=False)

log_length = -1.09
length = np.exp(log_length)
log_sigma_v = 3.0
sigma_v = np.exp(log_sigma_v)
log_noise = -6.0

####################################################################

train_rows = [1, 2]
test_rows = [0, 3]
symbols = ["C"] * 6 + ["H"] * 6

with np.load("data/rmd17_benzene.npz") as dataset:
    coordinates = dataset["coords"]
    if len(coordinates) <= max(train_rows + test_rows):
        raise ValueError("the force trial requires at least four structures")
    y_ref = np.asarray(dataset["energies"][train_rows]).reshape(-1)
    force_targets = dataset["forces"][test_rows]

train_structures = [Atoms(symbols=symbols, positions=coordinates[row]) for row in train_rows]
test_structures = [Atoms(symbols=symbols, positions=coordinates[row]) for row in test_rows]
X_train = soap.create(train_structures)
derivatives, X_test = soap.derivatives(test_structures, 
                                       centers=[list(range(len(symbols))) for _ in test_rows], 
                                       return_descriptor=True, attach=True)

####################################################################
# Built up the vectorized ops over several commits. Started with the naive loop solutions.
# First, use None/np.newaxis to broadcast one operand across another as needed. 
# Remember that np.newaxis expands dims as (M, N, None, P) => (M, N, 1, P) which allows broadcasting.
# Second, match dims properly after every op. All ops mainly occur over the last two dims, rest all dims just carry all matrices
# See first few commits for more
#################################################################### 

def get_kernel(X_test:np.ndarray, X_train:np.ndarray):
    """
    Vectorized kernel for P test structs: (P, N_atoms_test, D), M train structs: (M, N_atoms_train, D)
    Returns unsummed kernel: (P, M, N_atoms_test, N_atoms_train)
    """

    distances = X_test[:, None, :, None, :] - X_train[None, :, None, :, :]
    exponent = -0.5 * np.sum(distances**2, axis=-1)/length**2
    K = np.exp(exponent) * sigma_v**2 #(P, M, N_atoms_test, N_atoms_train)
    return K

def get_kernel_derivative(X_test:np.ndarray, X_train:np.ndarray, K:np.ndarray):
    """
    Vectorized kernel derivative for all test atoms where X_test: (P, N_atoms_test, D) and X_train: (M, N_atoms_train, D)
    Returns feature gradients: (P, M, N_atoms_test, D)
    """

    feature_differences = X_test[:, None, :, None, :] - X_train[None, :, None, :, :] #(P, M, N_atoms_test, N_atoms_train, D)
    features_grad = (-K[..., None, :] @ (feature_differences)).squeeze(axis=-2) / length**2 #K shape now -> (P, M, N_atoms_test, 1, N_atoms_train)
    return features_grad

K_ref_ref = get_kernel(X_train, X_train).sum(axis=(-2,-1))
regularizer = np.exp(log_noise) + 1e-6
L = np.linalg.cholesky(K_ref_ref + regularizer * np.eye(len(train_rows)))
x = np.linalg.solve(L, y_ref)
alpha = np.linalg.solve(L.T, x).reshape(1,-1,1,1)

K_test_ref = get_kernel(X_test, X_train)
dk_dx = get_kernel_derivative(X_test, X_train, K_test_ref)
dE_dx = (dk_dx * alpha).sum(axis=1)

contributions = dE_dx[:, :, None, None, :] * derivatives
forces = -contributions.sum(axis=(1, 4))

errors = forces - force_targets
print(f"Predicted forces for rows {test_rows}: {forces.shape}")
print("First test atom: predicted", forces[0, 0], "reference", force_targets[0, 0])
print(f"Force component MAE: {np.abs(errors).mean():.8g} kcal/mol/angstrom")
print(f"Force component RMSE: {np.sqrt(np.mean(errors**2)):.8g} kcal/mol/angstrom")
