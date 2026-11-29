import logging
import multiprocessing
import os
import shutil
from time import time
from pathlib import Path

import numpy as np

from pyp.inout.metadata.frealign_parfile import Parameters
from pyp.refine.relion.resources import relion_slurm_allocation
from pyp.system.slurm_mpi import slurm_node_allocation
from pyp.streampyp import jobs
from pyp.streampyp.web import Web
from pyp.system import project_params
from pyp.system.local_run import run_shell_command
from pyp.system.singularity import run_pyp, run_ssh
from pyp.system.utils import get_gpu_queue, needs_gpu, relion_wants_gpu

from pyp.system.logging import logger

def check_sbatch_job_finish(jobname):
    import time

    # import getpass
    # user = getpass.getuser()
    sbatch_job = 1
    while sbatch_job > 0:
        # command = 'squeue -u %s -o ' % user
        command = "squeue --me -o %j"
        command = run_ssh(command)
        [info, error] = run_shell_command(command, log_level=logging.TRACE)
        if jobname in info:
            time.sleep(5)
            logger.info("waiting for %s job finish" % jobname)
        else:
            sbatch_job = 0
    return


def get_array_job(parameters, series):
    # get job array number from series
    """
    START_NUM=$(( ($SLURM_ARRAY_TASK_ID - 1) * $TASKS_PER_ARR + 1 ))
    MAX_TASK=$(wc -l < %s)
    END_NUM=$(( $SLURM_ARRAY_TASK_ID * $TASKS_PER_ARR ))
    """
    tasks_per_arr = int(parameters["slurm_bundle_size"])
    return (series - 1) // tasks_per_arr + 1


def calculate_rec_swarm_required_resources(mparameters, fparameters, particles):
    nodes = 32
    threads = 32

    # TODO: should this be configurable by the user?
    threads = 17
    if "dcc" in fparameters["slurm_queue"]:
        nodes = len(
            fparameters["slurm_queue"].split("nodelist=")[1].split()[0].split(",")
        )
    elif "--nodes" in fparameters["slurm_queue"]:
        nodes = int(fparameters["slurm_queue"].split("--nodes=")[1].split(" ")[0])
    else:
        nodes = 10
    cores_per_node = multiprocessing.cpu_count()

    # split in 20 or minimum of 1000 particles
    increment = max(int(particles / nodes + 1), 1000)

    increment = max(int(particles / (nodes * cores_per_node / threads) + 1), 1000,)

    if int(mparameters["extract_box"]) > 450:
        increment = 2500

    return increment, threads


def create_pyp_swarm_file(parameters, files, timestamp, run_mode, swarm_file="pre_process.swarm"):

    # enable Nvidia GPU?
    gpu = needs_gpu(parameters)

    with open(os.path.join("swarm", swarm_file), "w") as f:
        if "extract_fmt" in parameters.keys() and "frealign_local" in parameters["extract_fmt"]:
            # remove existing files
            try:
                [
                    os.remove("../log/per_particle_refinement_{0}.log".format(logfile))
                    for logfile in files
                ]
            except:
                pass
            f.write(
                "\n".join(
                    [
                        "cd '{3}/swarm'; export {2}swarm={2}swarm; {0} --keep --file 'raw/{1}' --path '{3}' 2>&1 | tee '../log/{1}_per_particle_refinement.log'".format(
                            run_pyp(command="pyp", script=True, gpu=gpu),
                            s,
                            parameters["data_mode"],
                            os.getcwd(),
                            timestamp,
                        )
                        for s in files
                    ]
                )
            )
        else:
            f.write(
                "\n".join(
                    [
                        "cd '{4}/swarm'; export {3}swarm={3}swarm; {0} --file 'raw/{2}' --path '{4}' 2>&1 | tee '../log/{2}.log'".format(
                            run_pyp(
                                command="pyp",
                                script=True,
                                cpus=parameters["slurm_tasks"],
                                gpu=gpu,
                            ),
                            timestamp,
                            s,
                            run_mode,
                            os.getcwd(),
                        )
                        for s in files
                    ]
                )
            )
        f.write("\n")

    return swarm_file, gpu


def create_relion_extract_swarm_file(files, swarm_file="relion_extract.swarm"):
    """One swarm line per micrograph for Particle Extraction."""
    return create_named_extract_swarm_file(files, "relion_extract", swarm_file)


def create_named_extract_swarm_file(files, jobtype, swarm_file):
    """One swarm line per micrograph or tilt-series for an extract jobtype."""
    os.makedirs("swarm", exist_ok=True)
    Path("log").mkdir(exist_ok=True)
    cwd = os.getcwd()
    lines = [
        "cd '{cwd}'; mkdir -p log; set -o pipefail; export {jobtype}={jobtype}; {pyp} --file '{name}' 2>&1 | tee log/{name}.log".format(
            cwd=cwd,
            pyp=run_pyp(command="pyp", script=True),
            name=name,
            jobtype=jobtype,
        )
        for name in files
    ]
    path = os.path.join("swarm", swarm_file)
    with open(path, "w") as f:
        f.write("\n".join(lines))
        f.write("\n")
    return swarm_file


def create_class2d_split_swarm_file(parameters, split_indexes, swarm_file="class2d_splits.swarm"):
    """One swarm line per Class2D VDAM split."""
    os.makedirs("swarm", exist_ok=True)
    Path("log").mkdir(exist_ok=True)
    use_gpu = relion_wants_gpu(parameters)
    cwd = os.getcwd()
    lines = [
        "cd '{cwd}'; mkdir -p log; set -o pipefail; export relion_classify=relion_classify; {pyp} --file 'split{k}' 2>&1 | tee log/split{k}.log".format(
            cwd=cwd,
            pyp=run_pyp(command="pyp", script=True, gpu=use_gpu),
            k=k,
        )
        for k in split_indexes
    ]
    path = os.path.join("swarm", swarm_file)
    with open(path, "w") as f:
        f.write("\n".join(lines))
        f.write("\n")
    return swarm_file


def create_train_swarm_file(timestamp, train_type, train_jobtype=None, swarm_file="train.swarm"):
    with open(os.path.join("swarm", swarm_file), "w") as f:
        f.write(
            "cd '{2}'; export {1}={1}; {0} 2>&1 | tee log/{3}_{1}train.log".format(
                run_pyp(command="pyp", script=True, gpu=True),
                train_type+"train" if train_jobtype is None else train_jobtype,
                os.getcwd(),
                timestamp,
            )
        )
        f.write("\n")

    return swarm_file


def create_milo_swarm_file(parameters, timestamp, swarm_file="miloeval.swarm"):
    with open(os.path.join("swarm", swarm_file), "w") as f:
        f.write(
            "cd {2}; export {1}eval={1}eval; {0} 2>&1 | tee log/{3}_{1}milo_eval.log".format(
                run_pyp(command="pyp", script=True, gpu=True),
                "milo",
                os.getcwd(),
                timestamp,
            )
        )
        f.write("\n")

    return swarm_file


def create_other_swarm_file(parameters, timestamp, swarm_file, run_mode):
    gpu = needs_gpu(parameters)
    with open(os.path.join("swarm", swarm_file), "w") as f:
        f.write(
            "cd '{2}'; export {1}={1}; {0} 2>&1 | tee log/{3}_{1}.log".format(
                run_pyp(command="pyp", script=True, gpu=gpu),
                run_mode,
                os.getcwd(),
                timestamp,
            )
        )
        f.write("\n")

    return swarm_file


def create_tomohalf_swarm_file(parameters, files, timestamp, swarm_file="cryocare.swarm"):
    # enable Nvidia GPU?
    gpu = needs_gpu(parameters)

    with open(os.path.join("swarm", swarm_file), "w") as f:

        f.write(
            "\n".join(
                [
                    "cd '{4}/swarm'; export {3}={3}; {0} --file '{2}' --path '{4}' 2>&1 | tee '../log/{2}.log'".format(
                        run_pyp(
                            command="pyp",
                            script=True,
                            cpus=parameters["slurm_tasks"],
                            gpu=gpu,
                        ),
                        timestamp,
                        s,
                        "cryocare",
                        os.getcwd(),
                    )
                    for s in files
                ]
            )
        )
        f.write("\n")

    return swarm_file, gpu


def create_sva_mra_swarm_file(files, parameters, iteration, swarm_file="svaswarm.swarm"):
    f = open(swarm_file, "w")
    f.write(
        "\n".join(
            [
                "cd '{0}'; export svaswarm=svaswarm; {1} --file '{2}' --iter {3} --no-skip --no-debug 2>&1 | tee '../log/{2}_sva.log'".format(
                    os.getcwd(),
                    run_pyp(command="pyp", script=True, cpus=parameters["slurm_tasks"]),
                    s,
                    iteration,
                )
                for s in files
            ]
        )
    )
    f.write("\n")
    f.close()

    return swarm_file

def create_sva_run_swarm_file(parameters, swarm_file="svarun.swarm"):
    f = open(swarm_file, "w")
    f.write("cd '{0}'; export svarun=svarun; {1} 2>&1 | tee ../log/sva_run.log\n".format(
                    os.getcwd(),
                    run_pyp(command="pyp", script=True, cpus=parameters["slurm_tasks"])
                )
    )
    f.close()

    return swarm_file

def create_relion_refine_swarm_file(parameters, swarm_file="relion_refine.swarm"):
    f = open(swarm_file, "w")
    f.write("cd '{0}'; mkdir -p log; set -o pipefail; export relion_refine=relion_refine; {1} 2>&1 | tee log/relion_refine.log\n".format(
                    os.getcwd(),
                    run_pyp(
                        command="rln",
                        script=True,
                        cpus=parameters["slurm_relion_tasks"],
                        gpu=relion_wants_gpu(parameters),
                    )
                )
    )
    f.close()

    return swarm_file

def create_relion_class3d_swarm_file(parameters, swarm_file="relion_class3d.swarm"):
    f = open(swarm_file, "w")
    f.write("cd '{0}'; mkdir -p log; set -o pipefail; export relion_class3d=relion_class3d; {1} 2>&1 | tee log/relion_class3d.log\n".format(
                    os.getcwd(),
                    run_pyp(
                        command="rln",
                        script=True,
                        cpus=parameters["slurm_relion_tasks"],
                        gpu=relion_wants_gpu(parameters),
                    )
                )
    )
    f.close()

    return swarm_file

def create_relion_ctfrefine_swarm_file(parameters, swarm_file="relion_ctfrefine.swarm"):
    f = open(swarm_file, "w")
    f.write("cd '{0}'; mkdir -p log; set -o pipefail; export relion_ctfrefine=relion_ctfrefine; {1} 2>&1 | tee log/relion_ctfrefine.log\n".format(
                    os.getcwd(),
                    run_pyp(
                        command="rln",
                        script=True,
                        cpus=parameters["slurm_relion_tasks"],
                        gpu=relion_wants_gpu(parameters),
                    )
                )
    )
    f.close()

    return swarm_file


def create_relion_polish_swarm_file(parameters, swarm_file="relion_polish.swarm"):
    f = open(swarm_file, "w")
    f.write("cd '{0}'; mkdir -p log; set -o pipefail; export relion_polish=relion_polish; {1} 2>&1 | tee log/relion_polish.log\n".format(
                    os.getcwd(),
                    run_pyp(
                        command="rln",
                        script=True,
                        cpus=parameters["slurm_relion_tasks"],
                        gpu=relion_wants_gpu(parameters),
                    )
                )
    )
    f.close()

    return swarm_file


def create_relion_initial_refine_swarm_file(parameters, swarm_file="relion_initial_refine.swarm"):
    f = open(swarm_file, "w")
    f.write("cd '{0}'; mkdir -p log; set -o pipefail; export relion_initial_refine=relion_initial_refine; {1} 2>&1 | tee log/relion_initial_refine.log\n".format(
                    os.getcwd(),
                    run_pyp(
                        command="rli",
                        script=True,
                        cpus=parameters["slurm_relion_tasks"],
                        gpu=relion_wants_gpu(parameters),
                    )
                )
    )
    f.close()

    return swarm_file


def create_mcore_refine_swarm_file(parameters, swarm_file="swarm/mcore_refine.swarm"):
    os.makedirs(os.path.dirname(swarm_file) or ".", exist_ok=True)
    f = open(swarm_file, "w")
    f.write(
        "cd '{0}'; mkdir -p log; set -o pipefail; export warptools_refine=warptools_refine; {1} 2>&1 | tee log/mcore_refine.log\n".format(
            os.getcwd(),
            run_pyp(
                command="wmr",
                script=True,
                cpus=parameters["slurm_warp_tasks"],
                gpu=True,
            ),
        )
    )
    f.close()

    return swarm_file

def create_csp_swarm_file(files, parameters, iteration, swarm_file="cspswarm.swarm"):
    f = open(swarm_file, "w")
    f.write(
        "\n".join(
            [
                "cd '{0}'; export cspswarm=cspswarm; {1} --file '{2}' --iter {3} --no-skip --no-debug 2>&1 | tee '../log/{2}_csp.log'".format(
                    os.getcwd(),
                    run_pyp(command="pyp", script=True, cpus=parameters["slurm_tasks"]),
                    s,
                    iteration,
                )
                for s in files
            ]
        )
    )
    f.write("\n")
    f.close()

    return swarm_file


def create_csp_classmerge_file(iteration, parameters, swarm_file="csp_class_merge.swarm"):
    f = open(swarm_file, "w")
    # this function would not be called if iteration == 2, but just in case
    class_num = parameters["class_num"] if parameters["refine_iter"] > 2 else 1
    f.write(
        "\n".join(
            [
                "cd '{0}'; export classmerge=classmerge; {1} --iter {3} --classId {2} --no-skip --no-debug 2>&1 | tee ../log/r{2:02d}_csp_classmerge.log".format(
                    os.getcwd(),
                    run_pyp(command="pyp", script=True, cpus=parameters["slurm_tasks"]),
                    class_id+1, 
                    iteration,
                )
                for class_id in range(class_num)
            ]
        )
    )
    f.write("\n")
    f.close()

    return swarm_file


def create_script_file(swarm_file, command, path):
    with open(swarm_file, "w") as f:
        f.write("#!/bin/bash\n")
        f.write("cd '%s'\n" % path)
        f.write(command)
        f.write("\n")

    return swarm_file


def create_def_swarm_file(
    fp, parfile, tolerance, def_swarm_file="swarm/frealign_dsearch.swarm"
):
    with open(def_swarm_file, "w") as fsave:

        # input = np.array( [line.split() for line in open( args.parfile ) if not line.startswith('C') ], dtype=float )
        input = Parameters.from_file(parfile).data
        films = np.unique(input[:, 7])

        for f in films:

            if "frealignx" in fp["metric"]:
                tilts = np.unique(input[input[:, 7] == f][:, 20])
            else:
                tilts = np.unique(input[input[:, 7] == f][:, 19])

            for t in tilts:

                fsave.write(
                    "cd '{0}/swarm'; umask=33; export frealign_def=frealign_def; {1} --parfile {2} --film {3} --scanor {4} --tolerance {5}".format(
                        os.getcwd(),
                        run_pyp(command="fyp", script=True),
                        parfile,
                        int(f),
                        int(t),
                        tolerance,
                    )
                )
                fsave.write("\n")

    return def_swarm_file


def create_def_merge_file(
    parfile, tolerance, def_merge_file="swarm/frealign_mdefocus.swarm"
):
    with open(def_merge_file, "w") as f:
        f.write(
            "#!/bin/bash\ncd '{0}/swarm'; export frealign_def_merge=frealign_def_merge; {1} --parfile {2} --tolerance {3}".format(
                os.getcwd(), run_pyp(command="fyp", script=True), parfile, tolerance
            )
        )

    return def_merge_file


def create_rec_swarm_file(iteration, alignment_option):
    rec_swarm_file = "swarm/frealign_mrecons_%02d.swarm" % (iteration)
    f = open(rec_swarm_file, "w")
    f.write(
        "#!/bin/bash\ncd '{3}/swarm'; export frealign_rec=frealign_rec; {0} --iteration {1} --alignment_option {2}".format(
            run_pyp(command="fyp", script=True),
            iteration,
            alignment_option,
            os.getcwd(),
        )
    )
    f.close()
    run_shell_command("chmod u+x '%s'" % rec_swarm_file,logging.NOTSET)

    return rec_swarm_file


def create_rec_split_swarm_file(iteration, particles, classes, increment):
    """Within frealign_rec, create rec split swarm file"""

    rec_split_swarm_file = "swarm/frealign_mrecons_split_%02d.swarm" % (iteration)
    f = open(rec_split_swarm_file, "w")
    for ref in range(classes):
        first = count = 0
        last = min(first + increment - 1, particles - 1)
        for first in range(1, particles + 1, increment):
            last = min(first + increment - 1, particles)
            if particles - last < increment / 2:
                last = particles
            f.write(
                "cd '{0}/swarm'; export frealign_rec_split=frealign_rec_split; {1} --iteration {2} --ref {3} --first {4} --last {5} --count {6}\n".format(
                    os.getcwd(),
                    run_pyp(command="fyp", script=True),
                    iteration,
                    ref + 1,
                    first,
                    last,
                    count,
                )
            )
            count += 1
            if last == particles:
                break
    f.close()

    return rec_split_swarm_file


def create_rec_merge_swarm_file(iteration):
    """Within frealign_rec, create rec merge swarm file"""

    rec_swarm_file = "swarm/frealign_mrecons_%02d.swarm" % (iteration)
    f = open(rec_swarm_file, "w")
    f.write(
        "#!/bin/bash\ncd '{0}/swarm'; export frealign_rec_merge=frealign_rec_merge; {1} --iteration {2}".format(
            os.getcwd(), run_pyp(command="fyp", script=True), iteration
        )
    )
    f.close()
    run_shell_command("chmod u+x '%s'" % rec_swarm_file,logging.NOTSET)

    return rec_swarm_file


def create_ref_swarm_file(fp, iteration, classes, particles, metric, increment):
    ref_swarm_file = "swarm/frealign_msearch_%02d.swarm" % (iteration)
    f = open(ref_swarm_file, "w")
    threads = 1
    first = count = 0
    last = min(first + increment - 1, particles - 1)
    thread_count = 0
    for first in range(1, particles + 1, increment):
        last = min(first + increment - 1, particles)
        for ref in range(classes):
            f.write(
                "cd '{6}/swarm'; umask=33; export frealign_ref=frealign_ref; {0} --iteration {1} --ref {2} --first {3} --last {4} -metric {5}".format(
                    run_pyp(command="fyp", script=True),
                    iteration,
                    ref + 1,
                    first,
                    last,
                    metric.replace("-metric", ""),
                    os.getcwd(),
                )
            )
            thread_count += 1
            if thread_count == threads:
                f.write("\n")
                thread_count = 0
            else:
                f.write(" & ")
        count += 1
    f.close()

    return ref_swarm_file


def submit_jobs(
    submit_dir,
    command_file,
    jobtype,
    jobname,
    queue,
    scratch=0,
    threads=2,
    memory=2,
    gres="",
    account="",
    walltime="72:00:00",
    dependencies="",
    tasks_per_arr=1,
    csp_no_stacks=False,
    use_gpu=False,
    nodes=1,
    ntasks=1,
    ntasks_per_node=0
):
    """Submit jobs to batch system"""

    id = ""

    if queue == None:
        queue = ""

    # determine if this is a command file or an executable
    if os.path.isfile(command_file):
        myfile = command_file
    elif os.path.isfile(os.path.join(submit_dir, command_file)):
        myfile = os.path.join(submit_dir, command_file)
    else:
        myfile = ""

    # There are three classes of commands
    # 1) File with one command per line ()
    # 2) Bash script with single command (bash in first line)
    # 3) Binary or executable command (# and not bash)

    is_list = False
    is_script = False

    if os.path.isfile(myfile):
        with open(myfile) as f:
            firstline = f.readline()
            is_list = "#" not in firstline
            is_script = "#" in firstline and "bash" in firstline
        import stat
        try:
            os.chmod(myfile,stat.S_IRWXU)
        except:
            pass

    if is_list:
        with open(myfile) as file:
            nonempty_lines = [line for line in file if line != "\n"]
            procs = len(nonempty_lines)
    else:
        procs = 1

    # call the corresponding submission function
    if is_list and ( procs > 1 or jobtype == "cspswarm" or jobtype == "relion_extract"):
        id = jobs.submit_commands(
            submit_dir,
            command_file,
            jobtype,
            jobname,
            queue,
            threads,
            memory,
            gres,
            account,
            walltime,
            dependencies,
            tasks_per_arr,
            csp_no_stacks,
            use_gpu
        )
    else:
        id = jobs.submit_script(
            submit_dir,
            command_file,
            jobtype,
            jobname,
            queue,
            threads,
            memory,
            gres,
            account,
            walltime,
            dependencies,
            is_script,
            use_gpu,
            nodes=nodes,
            ntasks=ntasks,
            ntasks_per_node=ntasks_per_node
        )

    if id != "standalone":
        assert id is not None, f"Error submitting job {jobname} requesting {threads} threads, {memory} memory, {walltime} walltime, {nodes} nodes, use_gpu={use_gpu}, gres={gres}"
        logger.info(f"Submitting {procs:,} job(s) ({id.strip()})")

    return id if jobtype != "cspswarm" and "classmerge" not in jobtype else (id, procs)

def transfer_stack_to_scratch(dataset):
    stack = "%s_stack.mrc" % dataset

    if not os.path.exists("/scratch/%s_stack.mrc" % dataset):
        logger.info("starting copying the stack file over to /scratch")
        start = time.time()
        shutil.copy2(stack, "/scratch")
        end = time.time()
        time_elapsed = end - start
        logger.info(("{} seconds taken to transfer stack file\n".format(time_elapsed)))
    else:
        logger.info("stack file already in /scratch")


def get_frealign_queue(mp, fp, iteration):
    if "cc" not in project_params.param(fp["metric"], iteration):
        # make sure we use a high memory node since we need enough scratch space
        if (
            "hrem" in fp["queue"]
            and int(fp["queue"].split(":")[0]) > 1
            and int(mp["extract_box"]) > 512
        ):
            queue = fp["queue"] + ",mem=384g"
        else:
            queue = fp["queue"]
    else:
        queue = fp["queue"]

    return queue


def get_total_seconds(slurm_walltime: str) -> int:
    
    time = slurm_walltime.split("-")
    total_seconds = 0

    MIN = 60 
    HOUR = 60 * 60
    DAY = 60 * 60 * 24

    if len(time) > 1:
        day = int(time[0])
        time = time[1].split(":")
        total_seconds += day * DAY
    else:
        time = time[0].split(":")

    seconds = int(time[-1])
    minutes = int(time[-2])
    hours = int(time[-3])
    total_seconds += hours * HOUR + minutes * MIN + seconds 

    return total_seconds


def launch_csp(micrograph_list: list, parameters: dict, swarm_folder: Path):
    """launch_csp Launch csp

    Parameters
    ----------
    micrograph_list : list
        List of tilt-series/micrographs to submit 
    parameters : dict
        PYP parameters
    swarm_folder : Path
        Path to the swarm folder

    Returns
    -------
    str
        Slurm id of the split array (or merge if swarm was skipped), for
        downstream dependencies such as Warp particle export.
    """

    current_directory = Path().cwd()
    os.chdir(swarm_folder)

    iteration = parameters["refine_iter"]

    if len(micrograph_list) > 0:
        swarm_file = create_csp_swarm_file(
            micrograph_list, parameters, iteration, "cspswarm.swarm"
        )
    else:
        parameters["slurm_merge_only"] = True

    jobtype = "cspswarm"
    jobname = "Iteration %d (split)" % parameters["refine_iter"] if Web.exists else "cspswarm"
    
    # submit jobs to batch system
    import glob
    scratch_folder = swarm_folder.parents[0] / 'frealign' / 'scratch'
    swarm_id = ""
    if parameters["slurm_merge_only"] and os.path.exists(scratch_folder) and len(glob.glob(str(scratch_folder / '*.bz2'))) > 0 and parameters["class_num"] == 1:
        logger.warning(f"Found {len(glob.glob(str(scratch_folder / '*.bz2'))):,} refinement results from a previous run, attempting to resume!")
        id = ""
    else:
        if parameters["csp_parx_only"]:
            id = submit_jobs(
                ".",
                swarm_file,
                jobtype,
                jobname,
                queue=parameters["slurm_queue"] if "slurm_queue" in parameters else "",
                scratch=0,
                threads=2,
                memory=20
            ).strip()
            swarm_id = id
        else:
            (id, procs) = submit_jobs(
                ".",
                swarm_file,
                jobtype,
                jobname,
                queue=parameters["slurm_queue"] if "slurm_queue" in parameters else "",
                threads=parameters["slurm_tasks"],
                memory=parameters["slurm_tasks"]*parameters["slurm_memory_per_task"],
                gres=parameters["slurm_gres"],
                account=parameters.get("slurm_account"),
                walltime=parameters["slurm_walltime"],
                tasks_per_arr=parameters["slurm_bundle_size"],
                csp_no_stacks=parameters["csp_no_stacks"]
            )

            swarm_id = id.strip()
            # just use the first array job as prerequisite
            id = swarm_id + "_1"

    if parameters["class_num"] > 1 and iteration > 2:

        swarm_classmerge_file = create_csp_classmerge_file(
            iteration, parameters, "csp_class_merge.swarm"
        )
        
        # use a GPU if running noise2map
        use_gpu = parameters.get("reconstruct_denoise_enable") and parameters.get("reconstruct_denoise_method") == "noise2map"
        if use_gpu:
            jobtype = "classmerge, gpu"
        else:
            jobtype = "classmerge"
        jobname = "Iteration %d (%s)" % ( parameters["refine_iter"], jobtype ) if Web.exists else "classmerge"

        (id, procs) = submit_jobs(
            ".",
            swarm_classmerge_file,
            jobtype,
            jobname,
            queue=parameters["slurm_merge_queue"] if "slurm_merge_queue" in parameters else "",
            threads=parameters["slurm_merge_tasks"],
            memory=parameters["slurm_merge_tasks"]*parameters["slurm_merge_memory_per_task"],
            gres=parameters["slurm_merge_gres"],
            account=parameters.get("slurm_merge_account"),
            walltime=parameters["slurm_merge_walltime"],
            tasks_per_arr=1, # one class per array job
            csp_no_stacks=parameters["csp_no_stacks"],
            dependencies=id,
            use_gpu=use_gpu
        )

    jobtype = "cspmerge"
    jobname = "Iteration %d (merge)" % parameters["refine_iter"] if Web.exists else "cspmerge"

    # use a GPU if running noise2map
    if ( parameters.get("reconstruct_denoise_enable") and ( parameters.get("refine_iter") == 2 or parameters.get("class_num") == 1 ) ) and parameters.get("reconstruct_denoise_method") == "noise2map" or parameters.get("tomo_denoise_method") == "noise2map" and parameters.get("micromon_block") in ("", "tomo-denoising-eval"):
        gpu = True
        jobname = jobname.replace("merge)","merge, gpu)")
    else:
        gpu = False
        
    merge_id = submit_jobs(
        ".",
        run_pyp(command="pyp"),
        jobtype,
        jobname,
        queue=parameters["slurm_queue"] if "slurm_queue" in parameters else "",
        scratch=0,
        threads=parameters["slurm_merge_tasks"],
        memory=parameters["slurm_merge_tasks"]*parameters["slurm_merge_memory_per_task"],
        gres=parameters["slurm_merge_gres"],
        account=parameters.get("slurm_merge_account"),
        walltime=parameters["slurm_merge_walltime"],
        dependencies=id,
        use_gpu=gpu
    )

    os.chdir(current_directory)
    # Downstream jobs that consume per-series swarm outputs (Warp assets)
    # must wait for the whole array, not merge's first-task dependency.
    if swarm_id:
        return swarm_id
    if isinstance(merge_id, str):
        return merge_id.strip()
    return merge_id or ""

def launch_sva_mra(micrograph_list: list, parameters: dict, swarm_folder: Path):
    """launch_sva Launch sva

    Parameters
    ----------
    micrograph_list : list
        List of tilt-series/micrographs to submit 
    parameters : dict
        PYP parameters
    swarm_folder : Path
        Path to the swarm folder
    """

    if len(micrograph_list) > 0:
        swarm_file = create_sva_mra_swarm_file(
            micrograph_list, parameters, parameters["sva_refine_iter"], "svaswarm.swarm"
        )
    else:
        parameters["slurm_merge_only"] = True

    jobtype = "svaswarm"
    jobname = "Iteration %d (split)" % parameters["sva_refine_iter"] if Web.exists else "svaswarm"
    
    # submit jobs to batch system
    id = submit_jobs(
        ".",
        swarm_file,
        jobtype,
        jobname,
        queue=parameters["slurm_queue"] if "slurm_queue" in parameters else "",
        threads=parameters["slurm_tasks"],
        memory=parameters["slurm_tasks"]*parameters["slurm_memory_per_task"],
        gres=parameters["slurm_gres"],
        account=parameters.get("slurm_account"),
        walltime=parameters["slurm_walltime"],
        tasks_per_arr=parameters["slurm_bundle_size"],
        csp_no_stacks=parameters["csp_no_stacks"]
    )

    # just use the first array job as prerequisite
    id = id.strip()

    jobtype = "svamerge"
    jobname = "Iteration %d (merge)" % parameters["sva_refine_iter"] if Web.exists else "svamerge"

    submit_jobs(
        ".",
        run_pyp(command="pyp"),
        jobtype,
        jobname,
        queue=parameters["slurm_queue"] if "slurm_queue" in parameters else "",
        scratch=0,
        threads=parameters["slurm_merge_tasks"],
        memory=parameters["slurm_merge_tasks"]*parameters["slurm_merge_memory_per_task"],
        gres=parameters["slurm_merge_gres"],
        account=parameters.get("slurm_merge_account"),
        walltime=parameters["slurm_merge_walltime"],
        dependencies=id
    )

def launch_sva_run(parameters: dict):
    """launch_sva Launch sva modes 0, 1, and 2

    Parameters
    ----------
    parameters : dict
        PYP parameters
    swarm_folder : Path
        Path to the swarm folder
    """

    requested_ranks = int(parameters.get("slurm_tasks", 1))
    requested_nodes = int(parameters.get("slurm_nodes", 1))
    if requested_ranks < 1 or requested_nodes < 1:
        raise ValueError("STA Threads and Nodes must both be at least 1.")
    allocation = slurm_node_allocation(parameters)
    if requested_ranks > allocation["total_cpus"]:
        raise ValueError(
            f"STA request needs {requested_ranks} MPI ranks, but Nodes="
            f"{requested_nodes} reserves only {allocation['total_cpus']} CPUs. "
            "Choose a Threads value divisible by Nodes."
        )

    swarm_file = create_sva_run_swarm_file(
        parameters, "svarun.swarm"
    )

    jobtype = "svarun"
    jobname = "Iteration %d (mode %s)" % ( parameters["sva_refine_iter"], parameters["sva_mode"] ) if Web.exists else "svarun"

    # submit jobs to batch system
    id = submit_jobs(
        ".",
        swarm_file,
        jobtype,
        jobname,
        queue=parameters["slurm_queue"] if "slurm_queue" in parameters else "",
        threads=allocation["cpus_per_task"],
        memory=allocation["mem_gb"],
        gres=parameters["slurm_gres"],
        account=parameters.get("slurm_account"),
        walltime=parameters["slurm_walltime"],
        tasks_per_arr=parameters["slurm_bundle_size"],
        csp_no_stacks=parameters["csp_no_stacks"],
        nodes=allocation["nodes"],
        ntasks=allocation["ntasks"],
        ntasks_per_node=allocation["ntasks_per_node"]
    )

def launch_relion_refine(parameters: dict):
    """launch_sva Launch relion refinement

    Parameters
    ----------
    parameters : dict
        PYP parameters
    swarm_folder : Path
        Path to the swarm folder
    """

    swarm_file = create_relion_refine_swarm_file(
        parameters, "relionrefine.swarm"
    )

    use_gpu = relion_wants_gpu(parameters)
    jobtype = "relion_refine"
    if Web.exists:
        jobname = "Relion refine (gpu)" if use_gpu else "Relion refine"
    else:
        jobname = "relion_refine"

    allocation = relion_slurm_allocation(parameters)

    # submit jobs to batch system
    id = submit_jobs(
        ".",
        swarm_file,
        jobtype,
        jobname,
        queue=get_gpu_queue(parameters) if use_gpu else parameters.get("slurm_relion_queue", ""),
        threads=allocation["cpus_per_task"],
        memory=allocation["mem_gb"],
        gres=parameters.get("slurm_relion_gres", ""),
        account=parameters.get("slurm_relion_account"),
        walltime=parameters["slurm_relion_walltime"],
        csp_no_stacks=parameters["csp_no_stacks"],
        use_gpu=use_gpu,
        nodes=allocation["nodes"],
        ntasks=allocation["ntasks"],
        ntasks_per_node=allocation["ntasks_per_node"]
    )

def launch_relion_class3d(parameters: dict):
    """Launch Relion 3D classification (Class3D)."""

    swarm_file = create_relion_class3d_swarm_file(
        parameters, "relionclass3d.swarm"
    )

    use_gpu = relion_wants_gpu(parameters)
    jobtype = "relion_class3d"
    if Web.exists:
        jobname = "Relion Class3D (gpu)" if use_gpu else "Relion Class3D"
    else:
        jobname = "relion_class3d"

    allocation = relion_slurm_allocation(parameters)

    id = submit_jobs(
        ".",
        swarm_file,
        jobtype,
        jobname,
        queue=get_gpu_queue(parameters) if use_gpu else parameters.get("slurm_relion_queue", ""),
        threads=allocation["cpus_per_task"],
        memory=allocation["mem_gb"],
        gres=parameters.get("slurm_relion_gres", ""),
        account=parameters.get("slurm_relion_account"),
        walltime=parameters["slurm_relion_walltime"],
        csp_no_stacks=parameters["csp_no_stacks"],
        use_gpu=use_gpu,
        nodes=allocation["nodes"],
        ntasks=allocation["ntasks"],
        ntasks_per_node=allocation["ntasks_per_node"]
    )

def launch_relion_ctfrefine(parameters: dict):
    """Launch Relion SPA CTF refinement."""

    swarm_file = create_relion_ctfrefine_swarm_file(
        parameters, "relionctfrefine.swarm"
    )

    jobtype = "relion_ctfrefine"
    jobname = "Relion CTF refine" if Web.exists else "relion_ctfrefine"
    allocation = relion_slurm_allocation(parameters)

    id = submit_jobs(
        ".",
        swarm_file,
        jobtype,
        jobname,
        queue=parameters.get("slurm_relion_queue", ""),
        threads=allocation["cpus_per_task"],
        memory=allocation["mem_gb"],
        gres=parameters.get("slurm_relion_gres", ""),
        account=parameters.get("slurm_relion_account"),
        walltime=parameters["slurm_relion_walltime"],
        csp_no_stacks=parameters["csp_no_stacks"],
        use_gpu=False,
        nodes=allocation["nodes"],
        ntasks=allocation["ntasks"],
        ntasks_per_node=allocation["ntasks_per_node"]
    )


def launch_relion_polish(parameters: dict):
    """Launch Relion SPA Bayesian polishing."""

    swarm_file = create_relion_polish_swarm_file(
        parameters, "relionpolish.swarm"
    )

    do_train = bool(parameters.get("relion_gui_polish_train_param_optim"))
    jobtype = "relion_polish"
    jobname = "Relion polish (train)" if do_train and Web.exists else (
        "Relion polish" if Web.exists else "relion_polish"
    )
    allocation = relion_slurm_allocation(parameters)
    if do_train:
        allocation["nodes"] = 1
        allocation["ntasks"] = 1
        allocation["ntasks_per_node"] = 1
        allocation["mpi_ranks"] = 1

    id = submit_jobs(
        ".",
        swarm_file,
        jobtype,
        jobname,
        queue=parameters.get("slurm_relion_queue", ""),
        threads=allocation["cpus_per_task"],
        memory=allocation["mem_gb"],
        gres=parameters.get("slurm_relion_gres", ""),
        account=parameters.get("slurm_relion_account"),
        walltime=parameters["slurm_relion_walltime"],
        csp_no_stacks=parameters["csp_no_stacks"],
        use_gpu=False,
        nodes=allocation["nodes"],
        ntasks=allocation["ntasks"],
        ntasks_per_node=allocation["ntasks_per_node"]
    )


def launch_relion_initial_refine(parameters: dict):
    """Launch Relion tomography de novo initial model generation."""

    swarm_file = create_relion_initial_refine_swarm_file(
        parameters, "relioninitialrefine.swarm"
    )

    use_gpu = relion_wants_gpu(parameters)
    jobtype = "relion_initial_refine"
    if Web.exists:
        jobname = "Relion initial refine (gpu)" if use_gpu else "Relion initial refine"
    else:
        jobname = "relion_initial_refine"

    # Relion's gradient-driven de novo algorithm cannot run under MPI, so this job
    # scales with threads on one node. Reserve only that node's share of Threads:
    # asking for all of them on one node is rejected by SLURM as unsatisfiable.
    allocation = relion_slurm_allocation(parameters)
    allocation["nodes"] = 1
    allocation["ntasks"] = 1
    allocation["ntasks_per_node"] = 1
    allocation["mpi_ranks"] = 1

    id = submit_jobs(
        ".",
        swarm_file,
        jobtype,
        jobname,
        queue=get_gpu_queue(parameters) if use_gpu else parameters.get("slurm_relion_queue", ""),
        threads=allocation["cpus_per_task"],
        memory=allocation["mem_gb"],
        gres=parameters.get("slurm_relion_gres", ""),
        account=parameters.get("slurm_relion_account"),
        walltime=parameters["slurm_relion_walltime"],
        csp_no_stacks=parameters["csp_no_stacks"],
        use_gpu=use_gpu,
        nodes=allocation["nodes"],
        ntasks=allocation["ntasks"],
        ntasks_per_node=allocation["ntasks_per_node"]
    )


def create_warp_export_particles_swarm_file(parameters, swarm_file="warp_export_particles.swarm"):
    f = open(swarm_file, "w")
    f.write(
        "cd '{0}'; mkdir -p log; export warptools_export_particles=warptools_export_particles; {1} 2>&1 | tee log/warp_export_particles.log\n".format(
            os.getcwd(),
            run_pyp(
                command="wex",
                script=True,
                cpus=parameters["slurm_warp_tasks"],
                gpu=True,
            ),
        )
    )
    f.close()

    return swarm_file


def launch_warp_export_particles(parameters: dict, dependencies=""):
    """Launch Warp ts_export_particles on GPU.

    Parameters
    ----------
    parameters : dict
        PYP parameters
    dependencies : str
        Optional Slurm job id (typically the CSP split array) that must
        finish before export, so per-series Warp assets are already on disk.
    """

    swarm_file = create_warp_export_particles_swarm_file(
        parameters, "warp_export_particles.swarm"
    )

    jobtype = "warptools_export_particles"
    if Web.exists:
        jobname = "Warp export particles (gpu)"
    else:
        jobname = "warptools_export_particles"

    return submit_jobs(
        ".",
        swarm_file,
        jobtype,
        jobname,
        queue=get_gpu_queue(parameters),
        threads=parameters["slurm_warp_tasks"],
        memory=parameters["slurm_warp_tasks"] * parameters["slurm_warp_memory_per_task"],
        gres=parameters["slurm_warp_gres"],
        account=parameters.get("slurm_account"),
        walltime=parameters["slurm_warp_walltime"],
        dependencies=dependencies or "",
        csp_no_stacks=parameters.get("csp_no_stacks", False),
        use_gpu=True,
    )


def launch_mcore_refine(parameters: dict):
    """Launch Warp/M M-core refinement on GPU after Launch job setup."""

    swarm_file = create_mcore_refine_swarm_file(parameters, "swarm/mcore_refine.swarm")

    jobtype = "warptools_refine"
    if Web.exists:
        jobname = "M-core refine (gpu)"
    else:
        jobname = "warptools_refine"

    submit_jobs(
        ".",
        swarm_file,
        jobtype,
        jobname,
        queue=get_gpu_queue(parameters),
        threads=parameters["slurm_warp_tasks"],
        memory=parameters["slurm_warp_tasks"] * parameters["slurm_warp_memory_per_task"],
        gres=parameters["slurm_warp_gres"],
        account=parameters.get("slurm_account"),
        walltime=parameters["slurm_warp_walltime"],
        csp_no_stacks=parameters.get("csp_no_stacks", False),
        use_gpu=True,
    )


def create_relion_image_handler_swarm_file(parameters, swarm_file="relion_image_handler.swarm"):
    """One pyp process. The Relion binary runs inside that process, without MPI."""
    params_file = os.path.join(os.getcwd(), "pyp_params.toml")
    command = (
        "cd '{cwd}'; mkdir -p log; set -o pipefail; "
        "export relion_image_handler=relion_image_handler; "
        "{pyp} --params_file='{params}' 2>&1 | tee log/relion_image_handler.log\n"
    ).format(
        cwd=os.getcwd(),
        pyp=run_pyp(command="pyp", script=True, cpus=1),
        params=params_file,
    )
    with open(swarm_file, "w") as handle:
        handle.write(command)
    return swarm_file


def launch_relion_image_handler(parameters):
    """Submit one image-handler task on the Relion resource section."""
    swarm_file = create_relion_image_handler_swarm_file(parameters)
    allocation = slurm_node_allocation(parameters, prefix="slurm_relion_")
    submit_jobs(
        ".",
        swarm_file,
        "relion_image_handler",
        "Stack operations"
        if str(parameters.get("micromon_block") or "") in ("sp-stack-handler", "spr_tomo_stack_handler")
        else "Map operations",
        queue=parameters.get("slurm_relion_queue") or "",
        threads=allocation["cpus_per_task"],
        memory=allocation["mem_gb"] or 4,
        gres="",
        account=parameters.get("slurm_relion_account") or "",
        walltime=parameters.get("slurm_relion_walltime") or "1:00:00",
        csp_no_stacks=parameters.get("csp_no_stacks", False),
        use_gpu=False,
        nodes=1,
        ntasks=1,
        ntasks_per_node=1,
    )


def create_relion_helix_toolbox_swarm_file(parameters, swarm_file="relion_helix_toolbox.swarm"):
    """One pyp process. relion_helix_toolbox runs inside that process, without MPI."""
    params_file = os.path.join(os.getcwd(), "pyp_params.toml")
    command = (
        "cd '{cwd}'; mkdir -p log; set -o pipefail; "
        "export relion_helix_toolbox=relion_helix_toolbox; "
        "{pyp} --params_file='{params}' 2>&1 | tee log/relion_helix_toolbox.log\n"
    ).format(
        cwd=os.getcwd(),
        pyp=run_pyp(command="pyp", script=True, cpus=1),
        params=params_file,
    )
    with open(swarm_file, "w") as handle:
        handle.write(command)
    return swarm_file


def launch_relion_helix_toolbox(parameters):
    """Submit one helix-toolbox task on the Relion resource section."""
    swarm_file = create_relion_helix_toolbox_swarm_file(parameters)
    allocation = slurm_node_allocation(parameters, prefix="slurm_relion_")
    submit_jobs(
        ".",
        swarm_file,
        "relion_helix_toolbox",
        "Helix toolbox",
        queue=parameters.get("slurm_relion_queue") or "",
        threads=allocation["cpus_per_task"],
        memory=allocation["mem_gb"] or 4,
        gres="",
        account=parameters.get("slurm_relion_account") or "",
        walltime=parameters.get("slurm_relion_walltime") or "1:00:00",
        csp_no_stacks=parameters.get("csp_no_stacks", False),
        use_gpu=False,
        nodes=1,
        ntasks=1,
        ntasks_per_node=1,
    )
