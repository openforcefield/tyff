from __future__ import annotations

import json
import logging

import openmm
from openff.toolkit import Molecule, Topology
from parsl import File

from tyff.compute._files import PackingFiles, PreparingFiles
from tyff.configs.liquid import BulkLiquid

logger = logging.getLogger(__name__)


def _prepare_openmm_system(
    packing_future: dict[str, PackingFiles],
    job_dir: str,
) -> dict[str, PreparingFiles]:
    import pathlib

    from openff.toolkit import ForceField

    files = PreparingFiles(
        openmm_system=File(f"{job_dir}/openmm_system.xml"),
        interchange=File(f"{job_dir}/interchange.json"),
        packed_topology=File(f"{job_dir}/packed_topology.pdb"),
    )

    if pathlib.Path(files["openmm_system"].filepath).exists() and pathlib.Path(files["interchange"].filepath).exists():
        logger.info("Skipping system preparation: %s already exists", files["openmm_system"].filepath)
        return {
            "prepared_files": files,
        }

    with open(f"{job_dir}/compute_config.json") as f:
        compute_config: BulkLiquid = BulkLiquid(**json.load(f))  # type: ignore[typeddict-item]

    packing_files: PackingFiles = packing_future["packed_files"]

    packed_topology: Topology = Topology.from_pdb(
        file_path=packing_files["packed_topology"].filepath,
        unique_molecules=[Molecule.from_mapped_smiles(smiles) for smiles in compute_config["smiles"]],
    )

    force_field = ForceField(compute_config["force_field"])

    interchange = force_field.create_interchange(packed_topology)

    # later analysis depends on making `TensorSystem`s from `TensoTopology`s which may prefer
    # to be constructed from single-molecule `Interchange`s, so just save them out here
    #
    # ordering is quite fragile, but hope order of smiles list never changes mid-job
    for unique_molecule_index, unique_molecule in enumerate(
        [Molecule.from_mapped_smiles(smiles) for smiles in compute_config["smiles"]]
    ):
        single_molecule_interchange = force_field.create_interchange(unique_molecule.to_topology())
        with open(f"{job_dir}/single_molecule_interchange_{unique_molecule_index}.json", "w") as f:
            f.write(single_molecule_interchange.model_dump_json(indent=4))

    with open(files["interchange"].filepath, "w") as f:
        f.write(interchange.model_dump_json(indent=4))

    openmm_system = interchange.to_openmm()

    with open(files["openmm_system"].filepath, "w") as f:
        f.write(openmm.XmlSerializer.serialize(openmm_system))

    logger.info(
        "Wrote OpenMM system with %d particles to %s", openmm_system.getNumParticles(), files["openmm_system"].filepath
    )

    return {
        "prepared_files": files,
    }
