from __future__ import annotations

import json
import logging
import os
import pathlib

import openmm
import openmm.app
import openmm.unit

import tyff.mm
from tyff.compute._files import EquilibrationFiles, MinimizationFiles, ProductionFiles
from tyff.configs.liquid import BulkLiquid
from tyff.exceptions import PressureNotDefinedError

logger = logging.getLogger(__name__)


def _get_platform() -> openmm.Platform:
    """
    Get the OpenMM platform to use for a simulation.

    ``$OPENMM_DEFAULT_PLATFORM`` is used if set, otherwise the first usable of CUDA, OpenCL and CPU.

    Returns
    -------
    openmm.Platform
        The OpenMM platform to use.
    """
    if "OPENMM_DEFAULT_PLATFORM" in os.environ:
        platform_name = os.environ["OPENMM_DEFAULT_PLATFORM"]
        logger.info("Using OpenMM platform %s (from $OPENMM_DEFAULT_PLATFORM)", platform_name)
        return openmm.Platform.getPlatformByName(platform_name)

    available_platforms = [openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())]
    logger.debug("Available OpenMM platforms: %s", available_platforms)

    for platform_name in ["CUDA", "OpenCL", "CPU"]:
        if platform_name not in available_platforms:
            continue

        try:
            platform = openmm.Platform.getPlatformByName(platform_name)
        except openmm.OpenMMException as error:
            logger.warning("Could not use OpenMM platform %s, trying the next one: %s", platform_name, error)
            continue

        logger.info("Using OpenMM platform %s", platform.getName())

        return platform

    raise ValueError(f"Could not find a usable OpenMM platform. Available platforms: {available_platforms}")


def _run_md(
    stage: str,
    files: EquilibrationFiles | ProductionFiles,
    previous_files: MinimizationFiles | EquilibrationFiles,
    job_dir: str,
    n_steps: int,
) -> None:
    """
    Run MD from the end of the previous stage and write the results to ``files``.

    The simulation is NPT, or NVT if the pressure in the compute config is None. Nothing is run if the topology in
    ``files`` already exists.

    Parameters
    ----------
    stage
        What to call this simulation in log and error messages.
    files
        The files to write.
    previous_files
        The files written by the previous stage.
    job_dir
        The directory with the ``compute_config.json`` of this job.
    n_steps
        The number of steps to run, a multiple of 10,000.
    """
    with open(f"{job_dir}/compute_config.json") as f:
        compute_config = BulkLiquid(**json.load(f))  # type: ignore[typeddict-item]

    if pathlib.Path(files["topology"].filepath).exists():
        logger.info("Skipping %s: %s already exists", stage, files["topology"].filepath)
        return

    with open(previous_files["topology"].filepath) as f:
        pdb_file = openmm.app.PDBFile(f)

    topology = pdb_file.getTopology()

    with open(previous_files["system"].filepath) as f:
        system = openmm.XmlSerializer.deserialize(f.read())

    with open(previous_files["integrator"].filepath) as f:
        integrator = openmm.XmlSerializer.deserialize(f.read())

    simulation = openmm.app.Simulation(
        topology,
        system,
        integrator,
        platform=_get_platform(),
    )

    try:
        simulation.loadCheckpoint(previous_files["checkpoint"].filepath)
    except (openmm.OpenMMException, OSError) as error:
        # loading checkpoint isn't so necessary when starting a new simulation since we are
        # already loading the correct positions. The checkpoint also adds low-level stuff like
        # RNG seeds, platform, hardware-specific stuff. It's nice to have these but I don't think
        # they're **required** for things to run - this is not as true for restarting failed jobs
        logger.warning(
            "Could not load checkpoint %s, starting from PDB positions instead: %s",
            previous_files["checkpoint"].filepath,
            error,
        )

        # but we need to set positions and box vectors if we fail to load the checkpoint!
        simulation.context.setPositions(pdb_file.getPositions())

        if topology.getPeriodicBoxVectors() is not None:
            simulation.context.setPeriodicBoxVectors(*topology.getPeriodicBoxVectors())

    # NVT has to be asked for with a pressure of None, so that a forgotten pressure is not mistaken for it
    if "pressure" not in compute_config:
        raise PressureNotDefinedError("No pressure defined. Set it to None to run an NVT simulation.")

    # let pressure be None for NVT simulations, including reporting as None to TensorReporter later
    pressure = compute_config["pressure"]

    has_barostat = any(isinstance(force, openmm.MonteCarloBarostat) for force in simulation.system.getForces())

    # the system already has a barostat if the previous stage was NPT
    if pressure is not None and not has_barostat:
        # TODO: Expose barostat (+ thermostat?) to user
        barostat = openmm.MonteCarloBarostat(
            (pressure * openmm.unit.kilopascal).value_in_unit(openmm.unit.bar),  # pressure in bar
            compute_config["temperature"],  # temperature in kelvin
        )

        simulation.system.addForce(barostat)

    logger.debug("Reinitializing context")
    simulation.context.reinitialize(preserveState=True)

    simulation.context.setVelocitiesToTemperature(
        compute_config["temperature"],  # kelvin, but as float
        compute_config["replicate_index"] + 1,
    )

    simulation.reporters.append(
        openmm.app.StateDataReporter(
            file=files["state_data"].filepath,
            reportInterval=1000,
            step=True,
            potentialEnergy=True,
            kineticEnergy=True,
            totalEnergy=True,
            temperature=True,
            volume=True,
            density=True,
            speed=True,
        )
    )

    simulation.reporters.append(
        openmm.app.DCDReporter(
            file=files["dcd_trajectory"].filepath,
            reportInterval=1000,
        )
    )

    simulation.reporters.append(
        tyff.mm.TensorReporter(
            output_file=files["msgpack_trajectory"].filepath,
            report_interval=1000,
            beta=1.0 / (openmm.unit.MOLAR_GAS_CONSTANT_R * compute_config["temperature"] * openmm.unit.kelvin),
            pressure=pressure if pressure is None else pressure * openmm.unit.kilopascal,
        )
    )

    logger.info("Running %d steps of %s MD", n_steps, stage)

    for index in range(n_steps // 10_000):
        logger.debug("Running from step %d to step %d", index * 10_000, (index + 1) * 10_000)
        try:
            simulation.step(10_000)
        except openmm.OpenMMException as error:
            raise RuntimeError(f"OpenMM crashed during {stage} in {job_dir=}") from error

    # update box
    state = simulation.context.getState(getPositions=True)
    simulation.topology.setPeriodicBoxVectors(state.getPeriodicBoxVectors())

    with open(files["topology"].filepath, "w") as f:
        openmm.app.PDBFile.writeFile(
            topology=simulation.topology,
            positions=state.getPositions(),
            file=f,
        )
    with open(files["system"].filepath, "w") as f:
        f.write(openmm.XmlSerializer.serialize(simulation.system))

    with open(files["integrator"].filepath, "w") as f:
        f.write(openmm.XmlSerializer.serialize(simulation.integrator))

    simulation.saveCheckpoint(files["checkpoint"].filepath)
