#!/usr/bin/env python

import os
import sys

import toml

from pyp.streampyp.web import Web


def get_pyp_configuration():

    # first try environment variable
    if "PYP_CONFIG" in os.environ:
        configuration_file = os.environ["PYP_CONFIG"]
    else:
        configuration_file = ""
    # then try default location
    if not os.path.exists(configuration_file):
        configuration_file = os.path.join(os.environ["HOME"], ".pyp/config.toml")
    if not os.path.exists(configuration_file):
        print("ERROR: Cannot find configuration file " + configuration_file)
    config = toml.load(configuration_file)

    return config

def standalone_mode():
    """Returns true when pyp is running in standalone mode
    """    
    config = get_pyp_configuration()
    if ( "slurm" not in config or "host" not in config["slurm"] ) and not Web.exists:
        return True
    else:
        return False

# The parts of pyp's code: what a release's code bundle (apptainer/bundle.sh) holds, and the
# same folders of a checkout. Each is bound over the same path under /opt/pyp, so the image's
# /opt/pyp/external stays visible.
CODE_PARTS = ("src", "bin", "config", "nextpyp.toml")

# The packages developed alongside pyp, bound the same way when the folder has them. A
# checkout does; a release's code bundle does not, and the image's copies run.
CODE_EXTRAS = (
    "external/cet_pick",
    "external/postprocessing",
    "external/prismpyp",
    "external/spr_pick",
)


def code_binds(pyp_config):
    """Binds that put pyp's code into the container, as one string of " -B" options.

    sources: the folder with pyp's code, a checkout for development or a release's code
    bundle. Its parts go read-only over the image's, and so do the packages of CODE_EXTRAS
    it has.

    A folder that is named is always bound: whatever started this pyp has checked that it
    is there, and a job on a machine without it must stop (the container refuses to start)
    and not run other code in its place. Nothing is checked here, since this pyp may not
    see the folder at its own path.

    When no folder is named, it is the pyp-code folder beside the container, where the
    installer puts a release's. That one is skipped when it is not there (a release from
    before bundles), and the image's own code runs.
    """
    code = pyp_config.get("sources")
    if code is None:
        if not pyp_config.get("container"):
            return ""
        code = os.path.join(os.path.dirname(pyp_config["container"]), "pyp-code")
        if not os.path.isdir(os.path.join(code, "src")):
            return ""
    extras = [part for part in CODE_EXTRAS if os.path.isdir(os.path.join(code, part))]
    return "".join(
        " -B {0}/{1}:/opt/pyp/{1}:ro".format(code, part)
        for part in list(CODE_PARTS) + extras
    )


def get_singularity_command(command, parameters, gpu=False):

    config = get_pyp_configuration()

    if standalone_mode():
        command = (
            f"mkdir -p {os.environ['PYP_SCRATCH']}; {command} {parameters}"
        )
    else:
        binds = "-B " + ",".join(config["pyp"]["binds"]) if config["pyp"].get("binds") else ""

        if os.path.exists(config["pyp"]["scratch"]):
            binds = binds + "," + config["pyp"]["scratch"]
        elif os.path.exists(config["pyp"]["scratch"].split("$")[0]):
            binds = binds + "," + config["pyp"]["scratch"].split("$")[0]

        if "SINGULARITY_CONTAINER" in os.environ:
            binds += " --no-home -B {0}/.ssh".format(os.environ["HOME"])

        binds += code_binds(config["pyp"])

        container = config["pyp"]["container"]

        if gpu:
            gpu_enable = "--nv"
        else:
            gpu_enable = ""

        command = (
            f"mkdir -p {os.environ['PYP_SCRATCH']}; singularity --quiet --silent exec {gpu_enable} {binds} {container} {command} {parameters}"
        )

    return command


# command to run slurm
def run_ssh(command):

    config = get_pyp_configuration()

    server = config["slurm"]["host"]

    command = f"ssh {server} \"bash --login -c '{command}'\""

    return command


# command to run slurm
def run_slurm(command, path="", env="", quick=False):
    """Container-aware launching of slurm commands

    Parameters
    ----------
    command : str
        Slurm command to run [sbatch, scontrol, squeue, etc.]
    path : str, optional
        Location to run, by default ''
    env : str, optional
        Environment variables to define, by default ''

    Returns
    -------
    [type] : str
        Command to run
    """

    config = get_pyp_configuration()

    if "path" in config["slurm"]:
        slurm_path = config["slurm"]["path"] + " > /dev/null 2>&1; "
    else:
        slurm_path = ""
    slurm_path = slurm_path + f"{command}"

    # command = os.path.join( slurm_path, command )
    command = slurm_path

    # add paths if specified
    if len(path) > 0:

        command += " -D {0}".format(path)

    # add exports if specified
    if len(env) > 0:

        command += " --export=ALL,{0}={0}".format(env)

    if quick and "quickQueue" in config["slurm"]:
        command = command + " " + config["slurm"]["quickQueue"]

    elif "queue" in config["slurm"]:
        command = command + " " + config["slurm"]["queue"]

    return command


# command to run pyp
def run_pyp(command, script=False, cpus=1, gpu=False):

    # we always want to execute pyp inside the container
    command = "/opt/pyp/bin/run/" + command

    # if this pyp instance was launched by the website, don't wrap the command with another containerization step
    # the website will handle the re-containerization, so just return the raw command
    if Web.exists:
        return command

    # if script or not os.environ['SINGULARITY_CONTAINER']:
    if script:

        command = get_singularity_command(command=command, parameters="", gpu=gpu)

        singularity_path = ""
        if "singularity" in get_pyp_configuration()["pyp"].keys():
            singularity_path = get_pyp_configuration()["pyp"]["singularity"]
        elif "slurm" in get_pyp_configuration() and "singularity" in get_pyp_configuration()["slurm"].keys():
            singularity_path = get_pyp_configuration()["slurm"]["singularity"]
        if len(singularity_path) > 0:
            command = singularity_path + "; " + command

    return command


def get_mpirun_command(cpus=1):
    mpirun = get_pyp_configuration()["slurm"]["mpirun"] + "; mpirun"
    mpirun = mpirun + " --oversubscribe -n {}".format(cpus)

    return mpirun
