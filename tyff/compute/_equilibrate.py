from __future__ import annotations

from parsl import File

from tyff.compute._files import (
    EquilibrationFiles,
    MinimizationFiles,
)
from tyff.compute._openmm import _run_md

EquilibrationConfig = object


def _run_equilibration(
    equilibration_config: EquilibrationConfig,
    minimization_future: dict[str, MinimizationFiles],
    job_dir: str,
) -> dict[str, EquilibrationFiles]:
    files = EquilibrationFiles(
        topology=File(f"{job_dir}/equilibrated_topology.pdb"),
        dcd_trajectory=File(f"{job_dir}/equilibration_trajectory.dcd"),
        msgpack_trajectory=File(f"{job_dir}/equilibration_trajectory.msgpack"),
        log=File(f"{job_dir}/equilibrate.log"),
        state_data=File(f"{job_dir}/equilibration.csv"),
        system=File(f"{job_dir}/equilibration_system.xml"),
        integrator=File(f"{job_dir}/equilibration_integrator.xml"),
        checkpoint=File(f"{job_dir}/equilibration_checkpoint.chk"),
    )

    _run_md("equilibration", files, minimization_future["simulation_files"], job_dir, n_steps=10_000)

    # do we no longer need to wire through the compute config ... ?
    return {"simulation_files": files}
