"""
talk to the website using JSON-RPC
https://jsonrpcclient.readthedocs.io/en/latest/api.html
"""

import os
import re
import time
from collections import namedtuple
import pathlib

import json
import requests
from requests.exceptions import ConnectionError as RequestsConnectionError
from requests.exceptions import ConnectTimeout
from urllib3.exceptions import NewConnectionError
from jsonrpcclient import parse, request, Error, Ok


def _request_not_sent(ex):
    """
    True when a requests ConnectionError happened before the request reached the website:
    the connection was refused, the name did not resolve, or connecting timed out.
    A connection dropped after the request was sent (RemoteDisconnected, a reset) is False,
    since the website may have received the request and carried it out (issue 174).
    """
    if isinstance(ex, ConnectTimeout):
        return True
    cause = ex.args[0] if ex.args else None
    return isinstance(getattr(cause, "reason", cause), NewConnectionError)


def array_id():
    """
    Which element of a SLURM job array this process is, or None if it isn't one.
    """
    try:
        return int(os.environ["SLURM_ARRAY_TASK_ID"])
    except (KeyError, ValueError):
        return None


class Web:

    endpoint = "pyp"

    # seconds to connect and to wait for the answer, for an ordinary call
    TIMEOUT = 60
    # slurm_sbatch waits for sbatch, which is slow when the cluster or the website is busy.
    # Its answer is the job id the launch needs, and it must not be sent twice (issue 174)
    SBATCH_TIMEOUT = (10, 900)

    exists = "NEXTPYP_WEBHOST" in os.environ

    @classmethod
    def init_env(cls):
        # some pyp functions actually write to the home directory
        # but on a single-user web server that doesn't make sense anymore
        # so just put the "home" directory in the current directory
        os.environ["HOME"] = "./"

    def __init__(self):
        self.host = os.environ["NEXTPYP_WEBHOST"]
        self.token = os.environ["NEXTPYP_TOKEN"]
        self.webid = os.environ["NEXTPYP_WEBID"]
        self.url = f"{self.host}/{Web.endpoint}"
        
    def _post(self, method: str, params: dict, timeout=None):
        """
        POST one JSON-RPC call, retrying when the website is down.

        An upgrade stops the website for a minute or two. A job that asks it to
        submit the next step during that window used to get None and stall.
        Connection failures are retried for five minutes. A response from the
        website, including an error response, is returned immediately.

        Only a request that never reached the website is retried. After a read
        timeout or a dropped connection the website may still carry it out, and
        calls like slurm_sbatch are not idempotent: sending it again during a stall
        submitted the same job three times (issue 174).
        """
        if timeout is None:
            timeout = Web.TIMEOUT
        payload = request(method, params)
        payload["token"] = self.token
        headers = {'content-type': 'application/json'}
        body = json.dumps(payload)
        delay = 1.0
        deadline = time.monotonic() + 300
        while True:
            try:
                return requests.post(self.url, data=body, headers=headers, timeout=timeout)
            except RequestsConnectionError as ex:
                # ReadTimeout is not a ConnectionError, so it goes to the caller
                if not _request_not_sent(ex):
                    raise
                if time.monotonic() >= deadline:
                    print(
                        f"\tfailed to send message to web server: {type(ex).__name__}: {ex}"
                    )
                    return None
                print(
                    f"\tweb server not reachable ({type(ex).__name__}: {ex}); retrying in {delay:.0f}s"
                )
                time.sleep(delay)
                delay = min(delay * 2, 30)

    def _request(self, method: str, rpc_timeout=None, **params):
        try:
            response = self._post(method, params, timeout=rpc_timeout)
            if response is None:
                return None
            parsed = parse(response.json())
            if isinstance(parsed, Ok):
                return parsed.result
            elif isinstance(parsed, Error):
                raise Exception(parsed.message)
            return None
        except Exception as ex:
            print(
                f"\tfailed to send message to web server: {type(ex).__name__}: {ex}"
            )

    def _request_raw(self, method: str, **params):
        """
        Sends the JSON-RPC request, returns the raw text response from the server
        """
        try:
            response = self._post(method, params)
            if response is None:
                return None
            parsed = parse(response.json())
            if isinstance(parsed, Ok):
                return parsed.result
        except Exception as ex:
            print(
                f"\tfailed to send message to web server: {type(ex).__name__}: {ex}"
            )

    def _send(self, method: str, **params):
        """
        Sends the JSON-RPC request, and doesn't wait for a response
        """
        try:
            response = self._post(method, params)
            if response is None:
                return
            response.raise_for_status()
        except Exception as ex:
            print(
                f"\tfailed to send notification to web server: {type(ex).__name__}: {ex}"
            )

    def ping(self):
        """
        :return: the string 'pong'
        """
        return self._request_raw("ping")

    def slurm_started(self, arrayid):
        self._request("slurm_started", webid=self.webid, arrayid=arrayid)
        
    def slurm_ended(self, arrayid, exit_code):
        self._request("slurm_ended", webid=self.webid, arrayid=arrayid, exit_code=exit_code)

    def failed(self):
        """
        Attempts to send a failure signal to the website.
        Will not throw an exception, so safe to use inside error-handling blocks.
        """
        try:
            self._request("failed",webid=self.webid, arrayid=array_id())
        except:
            pass

    def slurm_sbatch(
        self, web_name, cluster_name, commands, dir=None, env=[], args=[], deps=[], mpi=None, job_type=None
    ):
        """
        Launches a SLURM job using sbatch

        :param [str] web_name: A user-friendly name for the job, displayed on the website
        :param [str] cluster_name: The name of the job submitted to SLURM
        :param [str] commands: The bash commands to run, must be Web.CommandsScript or Web.CommandsGrid
        :param str dir: The directory in which to run the commands
        :param [(str, str)] env: A list of environment variables for the process, eg, [('VAR1', 'val'), ('VAR2', 'val')]
        :param [str] args: A list of arguments for sbatch, eg, ['--time=1']
        :param [str] deps: A list of job database IDs (returned from this function) to depend on, eg, ['cebm7FSpfDm3vly3']
        :param [dict] mpi: If not None, the website will launch the singularity container within mpirun.
                           Pass a dictionary of arguments to mpirun:
                             oversubscribe: boolean
                             cpus: int
                           NOTE: The `mpi` argument is not currently supported by the website.
        :param [str] job_type: A type for the job, to use in SLURM templates via the `job.type` variable
        :return str: Returns the database id of the submitted job
        """

        # filter out empty arguments
        args = [it for it in args if len(it) > 0]

        # validate the arguments at submission time so we can fail early
        if any([arg.startswith("--output=") for arg in args]):
            raise ValueError(
                "job outputs are handled automatically by nextPYP, no need to specify them explicitly"
            )
        if any([arg.startswith("--error=") for arg in args]):
            raise ValueError(
                "job errors are handled automatically by nextPYP, no need to specify them explicitly"
            )
        if any([arg.startswith("--chdir=") for arg in args]):
            raise ValueError(
                "the submission directory is handled automatically by nextPYP, no need to specify it explicitly"
            )
        if any([arg.startswith("--array=") for arg in args]):
            raise ValueError(
                "the job array is handled automatically by nextPYP, no need to specify it explicitly"
            )

        return self._request(
                "slurm_sbatch",
                rpc_timeout=Web.SBATCH_TIMEOUT,
                webid=self.webid,
                web_name=web_name,
                cluster_name=cluster_name,
                commands=commands.render(),
                dir=dir,
                env=env,
                args=args,
                deps=deps,
                mpi=mpi,
                type=job_type
            )

    class CommandsScript:
        def __init__(self, commands, array_size=None, bundle_size=None):
            """
    		Runs commands together as a script inside a single launch of singularity/MPI

    		:param [str] commands: the list of commands
    		:param int: None to run commands sequentially on one SLURM node.
    		            Pass a positive integer to run the script in parallel on multiple SLURM nodes.
    		:param [int] bundle_size: The bundle size to use for SLURM jobs, or None to not use bundling
    		"""
            self.commands = commands
            self.array_size = array_size
            self.bundle_size = bundle_size

        def render(self):
            return {
                "type": "script",
                "commands": self.commands,
                "array_size": self.array_size,
                "bundle_size": self.bundle_size
            }

    class CommandsGrid:
        def __init__(self, commands, bundle_size=None):
            """
    		Runs commands as a 2D grid, some sequentially, and some in parallel.
    		Each command is individually wrapped in a singularity/MPI launch

    		:param [[str]] commands: The grid of commands.
    		                         The outer dimension is run in parallel as a SLURM array.
    		                         The inner dimension is run in sequence inside a single SLURM array element.
    		                         eg: [[c1, c2, c3]] runs three commands in the sequence c1,c2,c3 on a single compute node.
    		                             [[c1], [c2], [c3]] runs three commands in parallel, with each ci running on a different compute node.
    		                             [[c1, c2], [c3]] runs two commands c1,c2 on one compute node, and command c3 on another compute node
    		:param [int] bundle_size: The bundle size to use for SLURM jobs, or None to not use bundling
    		"""
            self.commands = commands
            self.bundle_size = bundle_size

        def render(self):
            return {
                "type": "grid",
                "commands": self.commands,
                "bundle_size": self.bundle_size
            }

    CTF = namedtuple(
        "CTF",
        [
            "mean_df",
            "cc",
            "df1",
            "df2",
            "angast",
            "ccc",
            "x",
            "y",
            "z",
            "pixel_size",
            "voltage",
            "magnification",
            "cccc",
            "counts",
        ],
    )

    AVGROT = namedtuple(
        "AVGROT",
        ["freq", "avgrot_noastig", "avgrot", "ctf_fit", "quality_fit", "noise"],
    )

    XF = namedtuple("XF", ["mat00", "mat01", "mat10", "mat11", "x", "y"])

    BOXX = namedtuple("BOXX", ["x", "y", "w", "h", "in_bounds", "cls"])

    REFINEMENT_DICTIONARY = {}

    def write_parameters(self, parameter_id, parameters):
        serial_parameters = parameters.copy()
        for k in serial_parameters:
            if isinstance(serial_parameters[k],pathlib.Path):
                serial_parameters[k] = str(serial_parameters[k])

        self._request(
            "write_parameters",
            webid=self.webid,
            parameter_id=parameter_id,
            parameters=serial_parameters
        )

    def write_micrograph(self, micrograph_id, ctf, avgrot, xf, boxx):
        self._request(
            "write_micrograph",
            webid=self.webid,
            micrograph_id=micrograph_id,
            ctf=ctf,
            avgrot=avgrot,
            xf=xf,
            boxx=boxx
        )

    def write_tiltseries(self, tiltseries_id, ctf, avgrot, xf, boxx, metadata):

        try:
            virion_coords = metadata["virion_coordinates"].tolist()
        except KeyError:
            virion_coords = None

        try:
            spike_coords = metadata["spike_coordinates"].tolist()
        except KeyError:
            spike_coords = None

        self._request(
            "write_tiltseries",
            webid=self.webid,
            tiltseries_id=tiltseries_id,
            ctf=ctf,
            avgrot=avgrot,
            xf=xf,
            boxx=boxx,
            metadata={
                "tilts": metadata["tilts"],
                "drift": [l.tolist() for l in metadata["drift"].values()],
                "ctf_values": [l.tolist() for l in metadata["ctf_values"].values()],
                "ctf_profiles": [l.tolist() for l in metadata["ctf_profiles"].values()],
                "tilt_axis_angle": metadata["tilt_axis_angle"],
                "virion_coordinates": virion_coords,
                "spike_coordinates": spike_coords,
                # MissAlign infer only; older websites ignore unknown metadata keys
                "missalign_loss": metadata.get("missalign_loss"),
            }
        )

    def write_reconstruction(self, reconstruction_id, metadata, fsc, plots):

        series_information = re.search("\\d+_\\d+$", reconstruction_id)[0].split("_")
        class_num = int(series_information[0])
        iteration = int(series_information[1])

        self._request(
            "write_reconstruction",
            webid=self.webid,
            reconstruction_id=reconstruction_id,
            class_num=class_num,
            iteration=iteration,
            metadata=metadata,
            fsc=fsc.tolist(),
            plots=plots
        )

    def write_tomo_drgn_convergence(self, epoch):

        self._request(
            "write_tomo_drgn_convergence",
            webid=self.webid,
            epoch=epoch
        )

    def write_missalign_training_metrics(self, metrics):

        self._request(
            "write_missalign_training_metrics",
            webid=self.webid,
            metrics=metrics
        )

    def write_refinement_bundle(self, refinement_bundle_id, iteration):

        self._request(
            "write_refinement_bundle",
            webid=self.webid,
            refinement_bundle_id=refinement_bundle_id,
            iteration=iteration
        )

    def write_refinement(self, refinement_id, iteration):

        self._request(
            "write_refinement",
            webid=self.webid,
            refinement_id=refinement_id,
            iteration=iteration
        )

    def write_particle_count(self, particle_count):

        self._request(
            "write_particle_count",
            webid=self.webid,
            particle_count=int(particle_count),
        )

    def write_block_summary(self, **fields):
        """Optional class count, selection, gallery, and plot ids for one finished block."""

        params = dict(fields)
        params["webid"] = self.webid
        self._request("write_block_summary", **params)

    def write_classes(self, classes_id, metadata):

        self._request(
            "write_classes",
            webid=self.webid,
            classes_id=classes_id,
            metadata=metadata
        )

    def log(self, timestamp, level, path, line, msg):
        """
        Send a log entry to the website.

        Every array element sends its own log entries, each tagged with the element it came from, so the
        website can show one element's log at a time.

        :param int timestamp: milliseconds from the unix epoch
        :param int level: logging level numeric value
        :param str path: path to the originating python source file
        :param int line: line number in the originating python source file
        :param str msg: the message to log
        """
        params = dict(
            webid=self.webid,
            timestamp=timestamp,
            level=level,
            path=path,
            line=line,
            msg=msg
        )

        # Left out entirely when we aren't an array element, rather than sent as null. That's how the
        # website tells "this job has no elements" apart from "this pyp is too old to say", which it
        # has to attribute to element 1 instead.
        arrayid = array_id()
        if arrayid is not None:
            params["arrayid"] = arrayid

        return self._send("log", **params)
