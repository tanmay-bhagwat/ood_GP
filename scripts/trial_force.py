from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
import numpy as np

from dscribe.descriptors import SOAP


####################################################################
################# Predefined parameters ############################

soap = SOAP(
    species=["C"]*6+["H"]*6,
    n_max=12,
    l_max=8,
    r_cut=6.0,
    sigma=0.75,
    periodic=False
)
log_length = -1.09
length = np.exp(log_length)
log_sigma_v = 3.0
sigma_v = np.exp(log_sigma_v)
log_noise = -6.0

####################################################################

with np.load("data/rmd17_benzene.npz") as dataset:
    coordinates = dataset["coords"]
    energies = dataset["energies"]
    forces = dataset["forces"]
    symbols = ["C"]*6 +["H"]*6
    structures = [Atoms(symbols=symbols, positions=coordinates[i, ...]) for i in range(coordinates.shape[0]) if i<4]
    for i in range(len(structures)):
        calc = SinglePointCalculator(structures[i], forces=forces[i,...], energy=energies[i])
        structures[i].calc = calc


derivatives, descriptors = soap.derivatives(list(structures), return_descriptor=True, attach=True)
print(derivatives.shape, descriptors.shape)

X_1 = descriptors[0,...]
X_2 = descriptors[1,...]
X_3 = descriptors[2,...]

print(derivatives[0,0,0,:,:])

N_at, D = X_1.shape
# print(X_1[0,48])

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

    if X_test.ndim == 2:
        X_test = X_test[None, ...]
    if X_train.ndim == 2:
        X_train = X_train[None, ...]

    K = get_kernel(X_test, X_train)

    #X_test[:, None, :, None, :] = (P, M, N_atoms_test, N_atoms_train, D) so we need X_train[None, :, None, :, :] to match dims
    feature_differences = X_test[:, None, :, None, :] - X_train[None, :, None, :, :] #(P, M, N_atoms_test, N_atoms_train, D)
    features_grad = (-K[..., None, :] @ (feature_differences)).squeeze(axis=-2) / length**2 #K shape now -> (P, M, N_atoms_test, 1, N_atoms_train)
    return features_grad

X_train = np.stack([X_2, X_3], axis=0)
X_test = X_1
K_ref_ref = get_kernel(X_train, X_train).sum(axis=(-2,-1))
K_ref_ref = K_ref_ref + (np.exp(log_noise)**2 + 1e-6) * np.eye(K_ref_ref.shape)
y_ref = np.asarray(energies)

L = np.linalg.cholesky(K_ref_ref)
x = np.linalg.solve(L, y_ref)
alpha = np.linalg.solve(L.T, x).reshape(1,-1,1,1)

force_0 = np.zeros(3)
K_test_ref = get_kernel(X_test, X_train)

dk_dx = get_kernel_derivative(X_test, X_train)
dE_dx = (dk_dx * alpha).sum(axis=1)

contributions = dE_dx[:, :, None, None, :] * derivatives
forces = -contributions.sum(axis=(1, 4))

# print(force_0, structures[0].get_forces()[0,:])

# X_1hpos = X_1.copy()
# X_1hpos[0,48] += 0.01

# X_1hneg = X_1.copy()
# X_1hneg[0,48] -= 0.01

# pred_Ehpos = get_kernel(X_1hpos, X_2).sum() * alpha
# pred_Ehneg = get_kernel(X_1hneg, X_2).sum() * alpha

# print((pred_Ehpos - pred_Ehneg)/0.02, get_kernel_derivative(X_1, X_2, 0)[48] *alpha)