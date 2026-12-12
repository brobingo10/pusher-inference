"""Run the native representation tests with TACE-OAM-L.pt in models/ or TACE_CHECKPOINT."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from ase import Atoms
from ase.io import read
import numpy as np
import torch

from pusher_model.flow_matching import FlowMatchingGenerator, generate_flow
from pusher_model.inference import load_flow
from pusher_model.instability import ParentInstability, SoftMode
from pusher_model.saddle_experiment import _file_hash
from pusher_model.saddle_modes import ModeCatalog, prepare_mode_cell
from pusher_model.tace_encoder import TACEEncoder


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = Path(os.environ.get("TACE_CHECKPOINT", ROOT / "models/TACE-OAM-L.pt"))


def geometry(atoms):
    return dict(species=atoms.get_chemical_symbols(), lattice_columns_angstrom=atoms.cell.array.T.tolist(),
                fractional_coordinates=atoms.get_scaled_positions().tolist())


def mode_cell(expand=False):
    """Two sites in a skew cell with a synthetic internal mode at Gamma or the zone boundary."""
    atoms = Atoms("NaCl", cell=[[3.8, 0, 0], [.7, 4.2, 0], [.3, .6, 4.7]],
                  scaled_positions=[[.1, .2, .3], [.55, .65, .75]], pbc=True)
    masses = atoms.get_masses()
    frac = atoms.get_scaled_positions()
    q = np.array([.5 if expand else 0., 0., 0.])
    v = np.zeros((2, 3), complex)
    v[:, 0] = np.sqrt(masses[::-1] / masses.sum()) * [1, -1] * np.exp(-2j*np.pi*(frac @ q))
    mode = SoftMode(q, -1., v.reshape(6, 1), masses)
    spectrum = ParentInstability(np.zeros(13, np.float32), np.zeros((2, 6), np.float32))
    catalog = ModeCatalog((mode,), ((0,),), spectrum, {}, tuple(atoms.get_chemical_symbols()),
                          atoms.cell.array.T, frac, ((tuple(q),),))
    raw = dict(geometry=geometry(atoms), q=None, generation_matrix=np.eye(3),
               site_forces_eV_per_angstrom=np.zeros((2, 3)),
               ifc_graph=dict(center=[0, 1], neighbor=[1, 0], image=[[0, 0, 0], [0, 0, 0]],
                              phi_eV_per_angstrom2=[np.eye(3), np.eye(3)]))
    return prepare_mode_cell(raw, catalog)


class CheckpointTests(unittest.TestCase):
    def test_wrong_checkpoint_rejected(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            TACEEncoder(ROOT / "models/flow.pt")

    def test_released_flow(self):
        model = load_flow(ROOT / "models/flow.pt", _file_hash(ROOT / "pusher_model/settings.json"), "cpu")
        sample = generate_flow(model, mode_cell(True), np.random.default_rng(13))
        self.assertEqual(sample["parent_encoder_evaluations"], 1)
        self.assertEqual(sample["network_evaluations"], 8)
        # Seeded CPU draw from the original 5f02e11 inference code.
        np.testing.assert_allclose(sample["geometry"]["fractional_coordinates"], [
            [.020648655, .206485316, .289467692],
            [.300264925, .642503142, .771198213],
            [.589525461, .197124496, .292635143],
            [.743137062, .655155838, .740408361],
        ], rtol=0, atol=2e-6)


@unittest.skipUnless(CHECKPOINT.is_file(), "Set TACE_CHECKPOINT to run TACE-OAM-L integration tests")
class TACEEncoderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(2)
        cls.model = FlowMatchingGenerator.from_tace(CHECKPOINT)
        cls.encoder = cls.model.backbone

    def test_native_pre_readout_descriptors(self):
        from tace.dataset.graph import from_atoms
        from tace.dataset.quantity import KeySpecification
        from tace.lightning import load_tace
        from torch_geometric.data import Batch

        reference = load_tace(CHECKPOINT, device="cpu", dtype="float32").eval().requires_grad_(False)
        atoms = read(ROOT / "examples/ZrIr.cif")
        data = from_atoms(reference.get_torch_element(), atoms, reference.get_cutoff(),
                          reference.get_max_neighbors(), KeySpecification.from_defaults(),
                          reference.get_target_property(), reference.get_embedding_property(), training=False)
        expected = reference(Batch.from_data_list([data]))["descriptors"][-1].detach()
        with torch.inference_mode():
            actual = self.encoder(self.encoder.prepare([geometry(atoms)]))
        self.assertEqual(actual.shape, (2, 64))
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_periodic_geometry_and_site_order(self):
        # U comes after a gap in the checkpoint's atomic-number table.
        atoms = Atoms("NaClU", cell=[[4.7, .1, .3], [1.4, 5.6, .8], [.1, .8, 5.9]],
                      scaled_positions=[[0., .12, .9], [.44, .71, .85], [.96, .76, .39]], pbc=True)
        original = self.encoder(self.encoder.prepare([geometry(atoms)]))
        atoms.rotate(43, "x", rotate_cell=True)
        atoms.translate([1.7, 3.4, -.6])
        order = [1, 2, 0]
        moved = self.encoder(self.encoder.prepare([geometry(atoms[order])]))
        torch.testing.assert_close(moved, original[order], atol=3e-4, rtol=2e-5)
        atoms[0].symbol = "Po"
        with self.assertRaisesRegex(ValueError, "84"):
            self.encoder.prepare([geometry(atoms)])

    def test_mapped_batch_and_gradients(self):
        model = self.model.train()
        self.assertFalse(self.encoder.representation.training)
        cells = [mode_cell(), mode_cell(True)]
        batch = model.prepare_batch(cells).to("cpu")
        self.assertEqual(self.encoder.cutoff, 6.)
        self.assertEqual(model.velocity.cutoff, 5.)
        torch.testing.assert_close(batch.tace_graph.atomic_numbers, batch.parent.species)
        torch.testing.assert_close(batch.tace_graph.batch, batch.parent.node_batch)
        ctx = model.encode(batch, cells)
        self.assertEqual(ctx.nodes.shape, (6, 96))
        self.assertEqual(ctx.pooled.shape, (2, 96))
        for i, cell in enumerate(cells):
            single = model.encode(model.prepare_batch([cell]), [cell])
            torch.testing.assert_close(ctx.nodes[batch.parent.node_batch == i], single.nodes,
                                       atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(ctx.pooled[i], single.pooled[0])
        start, _ = model.sample_source(ctx, cells, torch.Generator().manual_seed(13), np.random.default_rng(13))
        velocity = model.velocity(ctx, start, torch.tensor([.2, .7]))
        velocity.square().mean().backward()
        for layer in (model.adapter.chemical[1], model.adapter.ifc[0], model.velocity.output[-1]):
            self.assertGreater(layer.weight.grad.norm().item(), 0.)
        self.assertFalse(any(p.requires_grad or p.grad is not None for p in self.encoder.parameters()))
        rep = self.encoder.representation
        with patch.object(rep, "forward", wraps=rep.forward) as encode, \
                patch.object(self.encoder.model.readout_fn, "readout_fn") as readout:
            sample = generate_flow(model.eval(), cells[1], np.random.default_rng(13))
        encode.assert_called_once()
        readout.assert_not_called()
        self.assertEqual(sample["parent_encoder_evaluations"], 1)
        self.assertEqual(sample["network_evaluations"], 8)
        self.assertTrue(np.isfinite(sample["geometry"]["fractional_coordinates"]).all())

    def test_fine_tuning(self):
        encoder = TACEEncoder(CHECKPOINT, trainable=True)
        output = encoder(encoder.prepare([mode_cell().conditioning["geometry"]]))
        output.square().mean().backward()
        grad = encoder.representation.node_embedding.elem_emb1.weight.grad
        self.assertGreater(grad.norm().item(), 0.)
        self.assertFalse(any(p.requires_grad for p in encoder.model.readout_fn.energy_readouts.parameters()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    @torch.inference_mode()
    def test_cuda_batch(self):
        model = self.model.eval()
        cells = [mode_cell(), mode_cell(True)]
        batch = model.prepare_batch(cells)
        expected = model.encode(batch, cells)
        self.addCleanup(model.cpu)
        actual = model.cuda().encode(batch.to("cuda"), cells)
        self.assertEqual(batch.tace_graph.positions.device.type, "cpu")
        torch.testing.assert_close(actual.nodes.cpu(), expected.nodes, atol=3e-5, rtol=1e-5)
        torch.testing.assert_close(actual.pooled.cpu(), expected.pooled, atol=3e-5, rtol=1e-5)


if __name__ == "__main__":
    unittest.main()
