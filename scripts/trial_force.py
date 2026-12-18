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

####################################################################

with np.load("data/rmd17_benzene.npz") as dataset:
    coordinates = dataset["coords"]
    energies = dataset["energies"]
    forces = dataset["forces"]
    symbols = ["C"]*6 +["H"]*6
    structures = [Atoms(symbols=symbols, positions=coordinates[i, ...]) for i in range(coordinates.shape[0]) if i<2]
    for i in range(len(structures)):
        calc = SinglePointCalculator(structures[i], forces=forces[i,...], energy=energies[i])
        structures[i].calc = calc



derivatives, descriptors = soap.derivatives(list(structures), return_descriptor=True, attach=True)
print(derivatives.shape, descriptors.shape)


X_1 = descriptors[0,...]
X_2 = descriptors[1,...]

print(derivatives[0,0,0,:,:])

N_at, D = X_1.shape
print(X_1[0,48])

def get_kernel(X_1, X_2):
    distances = X_1[:, None, :] - X_2[None, :, :]
    exponent = -0.5*np.sum((distances)**2, axis=-1)/length**2
    K = np.exp(exponent) * sigma_v**2
    return K

def get_kernel_derivative(X_1, X_2, test_atom_idx):
    vec = np.zeros((X_1.shape[-1],))
    K = get_kernel(X_1, X_2)
    vec = np.sum(-K[test_atom_idx,:,None]*(X_1[test_atom_idx,:] - X_2), axis=0)/length**2

    return vec


k_ref_ref = get_kernel(X_2, X_2).sum()
y_ref = np.asarray(energies[1]).item()
regularizer = 1e-6  # Example diagonal noise + jitter
alpha = y_ref / (k_ref_ref + regularizer)

force_0 = np.zeros(3)
for center in range(X_1.shape[0]):
    dk_dx = get_kernel_derivative(X_1, X_2, center)
    dx_dr0 = derivatives[0, center, 0, : ,:]
    force_0 -= alpha * (dx_dr0 @ dk_dx)

print(force_0, structures[0].get_forces()[0,:])

X_1hpos = X_1.copy()
X_1hpos[0,48] += 0.01

X_1hneg = X_1.copy()
X_1hneg[0,48] -= 0.01

pred_Ehpos = get_kernel(X_1hpos, X_2).sum() * alpha
pred_Ehneg = get_kernel(X_1hneg, X_2).sum() * alpha

print((pred_Ehpos - pred_Ehneg)/0.02, get_kernel_derivative(X_1, X_2, 0)[48] *alpha)