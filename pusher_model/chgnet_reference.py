from contextvars import ContextVar
from copy import copy
from importlib import metadata, resources
from pathlib import Path
import shutil
from . import sevennet_reference as reference
from .daughter_physics import CHGNET_CHECKPOINT_SHA256, CHGNET_MODEL_VERSION, CHGNET_VERSION, chgnet_engine, reference_engine_from_protocol


calculator_session = reference.calculator_session


_signed_force_task = ContextVar("chgnet_signed_force_task", default=None)


CPU_FIRST_DERIVATIVE = "ef_cpu_first_derivative"


def fetch_checkpoint(output):
    """Copy the official weights shipped in the pinned CHGNet wheel once."""
    output = Path(output)
    if output.is_file():
        if reference._sha(output) != CHGNET_CHECKPOINT_SHA256:
            raise ValueError("Existing file differs from the pinned CHGNet 0.3.0 checkpoint")
        return output
    if metadata.version("chgnet") != CHGNET_VERSION:
        raise ValueError(f"Install chgnet=={CHGNET_VERSION} to obtain the pinned checkpoint")
    source = resources.files("chgnet").joinpath("pretrained", CHGNET_MODEL_VERSION,
                                                "chgnet_0.3.0_e29f68s314m37.pth.tar")

    def copy_weights(stream):
        with source.open("rb") as weights:
            shutil.copyfileobj(weights, stream)
        stream.flush()
        if reference._sha(stream.name) != CHGNET_CHECKPOINT_SHA256:
            raise ValueError("Bundled weights differ from the pinned CHGNet 0.3.0 checkpoint")

    reference._serialize(output, copy_weights)
    return output


def _build_calculator(checkpoint, device):
    import torch
    from chgnet.model.dynamics import CHGNetCalculator
    from chgnet.model.model import CHGNet

    # Match CHGNet.load(model_name="0.3.0"), reading the verified artifact directly.
    model = CHGNet.from_file(str(checkpoint), mlp_out_bias=False, version=CHGNET_MODEL_VERSION)
    model.eval()
    if next(model.parameters()).dtype != torch.float32:
        raise ValueError("The pinned CHGNet reference requires float32 weights")
    calc = CHGNetCalculator(model=model, use_device=str(device))
    calc.pusher_reference_engine = chgnet_engine()
    calc.pusher_checkpoint_sha256 = CHGNET_CHECKPOINT_SHA256
    return calc


def make_calculator(checkpoint, device="cuda"):
    """Use a geometry-specific ASE cache with resident, checksum-verified weights."""
    checkpoint = Path(checkpoint).resolve()
    if metadata.version("chgnet") != CHGNET_VERSION or reference._sha(checkpoint) != CHGNET_CHECKPOINT_SHA256:
        raise ValueError(f"Use chgnet=={CHGNET_VERSION} and the pinned CHGNet 0.3.0 checkpoint")
    return reference._resident_calculator(checkpoint, device, chgnet_engine(), _build_calculator)


def displaced_forces(calc, atoms, task):
    """Evaluate signed displacements with the public EF task or its memory-limited CPU derivative."""
    if task == "ef":
        from ase.calculators.calculator import all_changes

        # Direct calculate bypasses ASE's per-geometry cache invalidation.
        calc.reset()
        calc.calculate(atoms, properties=["forces"], system_changes=all_changes, task="ef")
        return calc.results["forces"]

    import torch
    from chgnet.model.model import BatchedGraph
    from pymatgen.io.ase import AseAtomsAdaptor

    model = calc.model
    parameter = next(model.parameters())
    if (task != CPU_FIRST_DERIVATIVE or parameter.device.type != "cpu" or parameter.dtype != torch.float32
            or model.training or model.version != CHGNET_MODEL_VERSION or metadata.version("chgnet") != CHGNET_VERSION
            or calc.pusher_checkpoint_sha256 != CHGNET_CHECKPOINT_SHA256):
        raise ValueError("The memory-limited CPU derivative requires the pinned float32 CHGNet evaluation model")
    # A standalone geometry prevents the adaptor from reading stale ASE results for another supercell.
    geometry = atoms.copy()
    geometry.calc = None
    graph = model.graph_converter(AseAtomsAdaptor.get_structure(geometry)).to(parameter.device)
    batch = BatchedGraph.from_graphs([graph], bond_basis_expansion=model.bond_basis_expansion,
                                     angle_basis_expansion=model.angle_basis_expansion, compute_stress=False)
    # This pinned release differentiates the extensive energy before its final per-atom normalization.
    # The shallow view shares all weights. Its omitted composition offset is position-independent.
    extensive_model = copy(model)
    extensive_model.is_intensive = False
    energy = extensive_model._compute(batch)["e"].sum()

    def reject_unpack(_):
        raise RuntimeError("CHGNet tried to use a discarded higher-derivative tensor")

    # Keep the native differentiable backward kernels. Only saves made during that backward
    # serve a future derivative of the force. The finite-displacement caller consumes its value.
    with torch.autograd.graph.saved_tensors_hooks(lambda _: None, reject_unpack):
        gradient, = torch.autograd.grad(energy, batch.atom_positions, create_graph=True, retain_graph=False)
    return (-gradient).detach().numpy()


def settings(**kwargs):
    return reference.settings(engine=chgnet_engine(), **kwargs)


def measure_reference(geometry, settings_path, output_dir, **kwargs):
    if reference_engine_from_protocol(reference._read_settings(settings_path)) != chgnet_engine():
        raise ValueError("CHGNet measurements require the pinned CHGNet reference protocol")
    kwargs.setdefault("signed_force_task", _signed_force_task.get())
    return reference.measure_reference(geometry, settings_path, output_dir, **kwargs)
