from __future__ import annotations

from parsl import File

from tyff.compute._files import (
    EquilibrationFiles,
    ProductionFiles,
)
from tyff.compute._openmm import _run_md

ProductionConfig = object


def _run_production(
    production_config: ProductionConfig,
    equilibration_future: dict[str, EquilibrationFiles],
    job_dir: str,
) -> dict[str, ProductionFiles]:
    files = ProductionFiles(
        topology=File(f"{job_dir}/production_topology.pdb"),
        dcd_trajectory=File(f"{job_dir}/production_trajectory.dcd"),
        msgpack_trajectory=File(f"{job_dir}/production_trajectory.msgpack"),
        log=File(f"{job_dir}/production.log"),
        state_data=File(f"{job_dir}/production.csv"),
        system=File(f"{job_dir}/production_system.xml"),
        integrator=File(f"{job_dir}/production_integrator.xml"),
        checkpoint=File(f"{job_dir}/production_checkpoint.chk"),
    )

    _run_md("production", files, equilibration_future["simulation_files"], job_dir, n_steps=100_000)

    return {"simulation_files": files}
