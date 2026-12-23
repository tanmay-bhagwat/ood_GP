from dataclasses import asdict
from pathlib import Path

from ase import Atoms
import json
import numpy as np
import torch

from ood_gp.baseline import run_baseline
from ood_gp.features import SOAPConfig, SOAPFeatureExtractor
from ood_gp.gp import ExactGPRegressor
from ood_gp.interfaces import NormalizationState


def test_force_evaluation_matches_position_finite_difference(tmp_path: Path) -> None:
    # Nonconsecutive frame IDs expose any accidental use of IDs as dataset rows.
    frame_ids = np.array([42, 5, 55, 13, 24, 11, 63, 8])
    distances = np.linspace(0.7, 1.3, len(frame_ids))
    coordinates = np.zeros((len(frame_ids), 2, 3))
    coordinates[:, 1, 0] = distances
    energies = 3.0 * (distances - 1.0)**2
    labels = np.zeros_like(coordinates)
    labels[:, 0, 0] = 6.0 * (distances - 1.0)
    labels[:, 1, 0] = -labels[:, 0, 0]

    dataset_path = tmp_path / "molecule.npz"
    np.savez(dataset_path, coords=coordinates, energies=energies,
             forces=labels, old_indices=frame_ids)
    output_path = tmp_path / "run"
    config = {
        "experiment": {
            "seed": 4, "device": "cpu", "dtype": "float64",
            "output_directory": str(output_path),
        },
        "dataset": {
            "path": str(dataset_path), "coordinates_key": "coords",
            "energies_key": "energies", "forces_key": "forces", "symbols": ["H", "H"],
            "units": {"energy": "eV", "length": "angstrom", "force": "eV/angstrom"},
        },
        "split": {"strategy": "random", "train_size": 4, "validation_size": 2, "test_size": 2},
        "features": {"species": ["H"], "r_cut": 3.0, "sigma": 0.5, "n_max": 3, "l_max": 2},
        "gp": {
            "log_noise": -4.0, "log_signal_std": 0.0, "log_lengthscale": 0.4,
            "hidden_dimension": 5, "learnable_embedding": True, "block_size": 2,
        },
        "training": {"epochs": 2, "embedding_burn_in_epochs": -1},
    }
    metrics = run_baseline(config)

    with np.load(output_path / "predictions.npz") as predictions:
        row_by_frame = {frame: row for row, frame in enumerate(frame_ids)}
        rows = [row_by_frame[frame] for frame in predictions["frame_indices"]]
        predicted_forces = predictions["forces"]
        assert predicted_forces.shape == (2, 2, 3)
        np.testing.assert_array_equal(predictions["force_target"], labels[rows])
    error = predicted_forces - labels[rows]
    np.testing.assert_allclose(metrics.force_component_mae, np.abs(error).mean())
    np.testing.assert_allclose(metrics.force_component_rmse, np.sqrt(np.mean(error**2)))
    manifest = json.loads((output_path / "run_manifest.json").read_text())
    assert manifest["metrics"] == asdict(metrics)

    extractor = SOAPFeatureExtractor(
        SOAPConfig(species=("H",), r_cut=3.0, sigma=0.5, n_max=3, l_max=2)
    )
    # Use the saved GP and saved normalizations, then change only query positions.
    step = 1e-5
    shifted_structures = []
    for row in rows:
        for offset in (-step, step):
            positions = coordinates[row].copy()
            positions[1, 0] += offset
            shifted_structures.append(Atoms("H2", positions=positions))
    batch = extractor.extract(shifted_structures)
    model = ExactGPRegressor.load(output_path / "gp_bundle", batch.manifest)
    with np.load(output_path / "normalization.npz") as stats:
        feature_norm = NormalizationState(
            torch.from_numpy(stats["feature_mean"]), torch.from_numpy(stats["feature_std"]))
        target_norm = NormalizationState(
            torch.from_numpy(stats["target_mean"]), torch.from_numpy(stats["target_std"]))
    with torch.no_grad():
        mean = model.predict(feature_norm.transform(batch.values)).mean
        energy = target_norm.inverse_transform(mean).numpy()
    finite_difference = -(energy[1::2] - energy[::2]) / (2 * step)

    assert np.max(np.abs(finite_difference)) > 1e-3
    np.testing.assert_allclose(predicted_forces[:, 1, 0], finite_difference, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(predicted_forces.sum(axis=1), 0, atol=1e-7)
