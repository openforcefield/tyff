from __future__ import annotations

import logging
import os

import openmm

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
