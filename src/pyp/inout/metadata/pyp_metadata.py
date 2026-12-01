
import os, sys
import glob
import logging
import re
import math
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
import pickle
import stat
import uuid
from tqdm import tqdm

from pyp.system import mpi
from pyp.system.local_run import run_shell_command
from pyp.system import project_params
from pyp.utils import movie2regex, symlink_force, symlink_relative, ensure_real_directory
from pyp.system.utils import get_imod_path
from pyp.streampyp.logging import TQDMLogger
from pyp.inout.image import mrc
from pyp.inout.metadata import frealign_parfile, cistem_star_file
from pyp.analysis.geometry import getRelionMatrix, spk2Relion, relion2Spk, eulerZYZtoZXZ, cistem2_alignment2Relion
from pyp.analysis.geometry import transformations as vtk

from pyp.system.logging import logger

# lines to skip when reading text files
HEADERS = ["#", "C"]
# parfile columns 
PARHEADER = frealign_parfile.NEW_PAR_HEADER[-1].replace("\n", "").split()[1:]
PAREXTENDED = frealign_parfile.EXTENDED_NEW_PAR_HEADER[-1].replace("\n", "").split()[17:]
# PYP
FILES_PYP = {"pyp": (".pyp_config", "dict")}

# SPR schema
FILES_SPR = {"image": 
                {
                    "path": "%s.mrc", 
                    "format": "image",
                    "header": ["x", "y", "z"],
                    "index": None
                },
            "ctf": 
                {
                    "path": "%s.ctf", 
                    "format": "text", 
                    "header": ["ctf"],
                    "index": ["mean_df", "cc", "DF1", "DF2", "ANGAST", "ccc", 
                    "x", "y", "z", "pixel_size", "voltage", "magnification", "cccc", "counts" ],
                },
            "ctf_avrot": 
                {
                    "path": "%s_avgrot.txt", 
                    "format": "text", 
                    "header": ["col1", "col2", "col3", "col4", "col5", "col6"],
                    "index": None
                }, 
            "box": 
                {
                    "path": "%s.boxx", 
                    "format": "text", 
                    "header": ["x", "y", "Xsize", "Ysize", "inside", "selection"], 
                    "index": None
                },
            "drift": 
                {
                    "path": "%s.xf", 
                    "format": "text", 
                    "header": ["m00", "m01", "m02", "m03", "dx", "dy"], 
                    "index": None
                }
            }

# TOMO schema
FILES_TOMO= {"image": 
                {
                    "path": "%s.mrc", 
                    "format": "image",
                    "header": ["x", "y", "z"],
                    "index": None
                },
            "tomo": 
                {
                    "path": "%s.rec", 
                    "format": "image",
                    "header": ["x", "y", "z"],
                    "index": None
                },
            "order": 
                {
                    "path": "%s.order", 
                    "format": "text",
                    "header": ["order"],
                    "index": None
                },
            "ali": 
                {
                    "path": "%s.xf", 
                    "format": "text",
                    "header": ["m00", "m01", "m02", "m03", "dx", "dy"],
                    "index": None
                },
            "drift": 
                {
                    "path": "TILTSERIES_SCANORD_ANGLE.xf", 
                    "format": "text", 
                    "header": ["m00", "m01", "m02", "m03", "dx", "dy"],
                    "index": None
                }, 
            "frames": 
                {
                    "path": "frame_list.txt", 
                    "format": "text-str", 
                    "header": ["filename"],
                    "index": None
                },
            "tlt": 
                {
                    "path": "%s.tlt", 
                    "format": "text", 
                    "header": ["tilt_angle"], 
                    "index": None
                },
            "global_ctf": 
                {
                    "path": "%s.ctf", 
                    "format": "text", 
                    "header": ["_"],
                    "index": None
                }, 
            "ctf": 
                {
                    "path": "%s.def", 
                    "format": "text", 
                    "header": ["tilt_angle", "df1", "df2", "ast", "cc", "est_res"],
                    "index": None
                }, 
            "ctf_avrot": 
                {
                    "path": "%s_*_ctffind4_avrot.txt", 
                    "format": "text", 
                    "header": ["col1", "col2", "col3", "col4", "col5", "col6"],
                    "index": None
                }, 
            "ts_ctf_avgrot": 
                {
                    "path": "%s_avgrot.txt", 
                    "format": "text", 
                    "header": ["col1", "col2", "col3", "col4", "col5", "col6"],
                    "index": None
                }, 
            "ctf_tilt": 
                {
                    "path": "%s_????.txt", 
                    "format": "text", 
                    "header": ["counter", "df1", "df2", "angast", "cc", "res", "tilt_axis_angle", "tilt_angle", "thickness"],
                    "index": None
                }, 
            "box": 
                {
                    "path": "%s.spk", 
                    "format": "model", 
                    "header": ["x", "y", "z", "r"],
                    "index": None
                },
            "vir": 
                {
                    "path": "%s.vir", 
                    "format": "model", 
                    "header": ["x", "y", "z", "r"], 
                    "index": None
                },
            "exclude": 
                {
                    "path": "%s_exclude_views.mod", 
                    "format": "model", 
                    "header": ["x","y","exclude_view"],
                    "index": None
                }, 
            "exclude_manual": 
                {
                    "path": "%s_exclude_views_manual.mod", 
                    "format": "model", 
                    "header": ["x","y","exclude_view"],
                    "index": None
                }, 
            "gold3d": 
                {
                    "path": "%s_gold3d.mod", 
                    "format": "model", 
                    "header": ["x", "y", "z"], 
                    "index": None
                },
            "gold": 
                {
                    "path": "%s_gold.mod", 
                    "format": "model", 
                    "header": ["x", "y", "z"], 
                    "index": None
                },
            "web": 
                {
                    "path": "%s.pickle", 
                    "format": "pickle",
                    "header": ["web"],
                    "index": None
                },
            }


def foreign_frame_names(frame_names, micrograph):
    """Movie names in frame_names that do not belong to micrograph.

    A tilt movie is named ``{micrograph}_tilt_...``. Parallel jobs share one
    ``frame_list.txt``, so a list from another series must not be saved here.
    """
    prefix = f"{micrograph}_"
    foreign = []
    for raw in frame_names:
        name = Path(str(raw).strip()).name
        if not name:
            continue
        if Path(name).stem == micrograph or name.startswith(prefix):
            continue
        foreign.append(name)
    return foreign


def _nearest_file(name):
    """First ``name`` in the working directory or a parent directory."""
    current = Path.cwd().resolve()
    for directory in (current, *current.parents):
        candidate = directory / name
        if candidate.is_file():
            return candidate
    return None


def _project_dir_for_series(config_dir):
    """Project directory recorded by tomo_swarm, else the directory with the config."""
    marker = _nearest_file("project_folder.txt")
    if marker is not None:
        recorded = marker.read_text().strip()
        if recorded and Path(recorded).is_dir():
            return recorded
    if config_dir is not None:
        return str(config_dir)
    return None


def series_movie_source(metadata):
    """This tilt series' ``movie_source``, or None when parameters are unavailable.

    Particle picking chdirs into a per-series directory, so the project
    configuration may be in a parent. A per-series sidecar overlays that
    configuration. ``project_folder.txt`` selects the project that holds the
    sidecar; a missing sidecar leaves the project-level source unchanged.
    """
    parameters = getattr(metadata, "parameters", None)
    config_dir = None
    if not parameters or parameters == 0:
        config = _nearest_file(".pyp_config.toml")
        if config is not None:
            config_dir = config.parent
            parameters = project_params.load_parameters(config_dir)
    if not parameters or parameters == 0:
        return None

    overlaid = project_params.apply_movie_parameters_for_series(
        getattr(metadata, "micrograph", None),
        dict(parameters),
        project_dir=_project_dir_for_series(config_dir),
    )
    if not overlaid or overlaid == 0:
        return None
    return overlaid.get("movie_source")


def tilt_profile_index(path, micrograph, suffix):
    """Tilt index in ``{micrograph}_{index}{suffix}``.

    ``TS12`` must not claim ``TS12_2``. A ``*`` left in the name by an
    unexpanded glob pattern is not an index.
    """
    name = Path(str(path)).name
    if not suffix or not name.startswith(f"{micrograph}_") or not name.endswith(suffix):
        return None
    index = name[len(micrograph) + 1:-len(suffix)]
    if not index.isdigit():
        return None
    return int(index)


def _reject_glob_filename(path):
    """Do not create a file whose name still contains a glob wildcard."""
    if any(char in os.path.basename(path) for char in "*?"):
        raise ValueError(f"refusing to write a filename that still contains a wildcard: {path}")


def getFilesByPattern(pattern, file_path, micrograph):
        
    root_pattern, file_format = os.path.splitext(pattern)

    regex = movie2regex(pattern, micrograph)
    r = re.compile(regex)
    
    directory = file_path.replace(os.path.basename(file_path), "")
    if len(directory) == 0: 
        directory = "./" 
    
    files = list(filter(r.match, os.listdir(directory)))

    try:
        pos_tiltangle = root_pattern.replace("TILTSERIES", "").split("_").index("ANGLE")
        files.sort(key=lambda x: float(x.replace(micrograph, "").replace(file_format, "").split("_")[pos_tiltangle]))
    except:
        pos_tiltangle = -1

    return list(map(lambda x: directory + x, files))  


class LocalMetadata:

    def __init__(self, filename, is_spr=True):

        # self.data
        # self.files
        # self.filename
        # self.micrograph
        # self.parameters 
        # self.counter
        
        
        self.filename = filename
        self.micrograph = os.path.splitext(os.path.basename(filename))[0] 
        self.parameters = None
        self.counter = 0

        if os.path.exists(filename):
            # try to open an existing pickle file
            # file = open(filename, "rb")
            try:
                # self.data = pickle.load(filename)
                self.data = pd.read_pickle(filename)
            except Exception as e:
                logger.exception("Cannot read metadata pickle %s", filename)
                raise
        else:
            self.data = {"mode": "spr" if is_spr else "tomo"}
            self.write()

        # determine metadata by mode
        self.files = FILES_SPR if "spr" in self.data["mode"] else FILES_TOMO
        
        # load pyp configuration if available
        try:
            self.loadPYPConfig()
        except:
            pass

    def __str__(self):
        # visulization of the metadata 
        output = ""
        for key in self.data.keys():
            output += f"\033[0;33m{key}: \033[0m"
            if type(self.data[key]) == str:
                output += self.data[key] 
            else:
                try:
                    row = self.data[key].shape[0]
                    col = self.data[key].shape[1]
                    output += f"({row} x {col})\n"
                    output += self.data[key].head(3).to_string() 
                except:
                    num = len(self.data[key])
                    output += f"({num} items)\n"

            output += "\n\n"
        return output


    def loadPYPConfig(self, file=".pyp_config.toml"):
        if os.path.exists(file):
            self.parameters = project_params.load_parameters()


    def isSPR(self):
        return True if "spr" in self.data["mode"] else False

    def isTomo(self):
        return True if "tomo" in self.data["mode"] else False

    def loadFiles(self, write=True):
        """ Load all the data based on data mode (spr or tomo)
        """
        # One shared frame_list.txt is how a parallel job stores another
        # tilt-series' movies in this pickle. Fail the job instead of exiting 0:
        # a successful exit is what the website reports as a successful series.
        skip_frame_list = False
        if Path("frame_list.txt").exists():
            listed = open("frame_list.txt", "r").read().split("\n")
            foreign = foreign_frame_names(listed, self.micrograph)
            # mdoc frames are SubFramePath basenames and need not start with the
            # tilt-series name. Pattern-named movies still must.
            if foreign and series_movie_source(self) != "mdoc":
                message = (
                    "Refusing frame list for %s; %s belongs to another tilt-series"
                    % (self.micrograph, foreign[0])
                )
                logger.error(message)
                raise Exception(message)

        for key in self.files:

            file_type = self.files[key]["format"]
            file_path = self.files[key]["path"]
            transpose = False
            files = []

            if "%s" in file_path:
                # the name is a literal, so any glob metacharacters it contains must not act as wildcards
                micrograph_literal = glob.escape(self.micrograph)
                if key == "ctf_avrot":
                    # sort by indexes given by ctffind tilt ({micrograph}_{index}_ctffind4_avrot.txt)
                    files = glob.glob(file_path % (micrograph_literal))
                    if self.isTomo():
                        suffix = "_ctffind4_avrot.txt"
                        files = [
                            f for f in files
                            if tilt_profile_index(f, self.micrograph, suffix) is not None
                        ]
                        files.sort(key=lambda f: tilt_profile_index(f, self.micrograph, suffix))
                    transpose = True
                elif key == "ts_ctf_avgrot":
                    files = glob.glob(file_path % (micrograph_literal))
                    transpose = True
                elif key == "ctf_tilt":
                    # sort by indexes given by ctffind tilt ({micrograph}_{index}.txt)
                    files = glob.glob(file_path % (micrograph_literal))
                    suffix = ".txt"
                    files = [
                        f for f in files
                        if tilt_profile_index(f, self.micrograph, suffix) is not None
                    ]
                    files.sort(key=lambda f: tilt_profile_index(f, self.micrograph, suffix))
                    transpose = True
                else:
                    files = glob.glob(file_path % (micrograph_literal))
            elif key == "drift":

                if Path("frame_list.txt").exists() and not skip_frame_list:

                    files = open("frame_list.txt", "r").read().split("\n")

                    # it contains the name of movie frames instead of .xf
                    files = [str(Path(f).stem) + ".xf" for f in files]
                    files = [f for f in files if Path(f).exists()]

            elif key == "frames":
                if Path(file_path).exists() and not skip_frame_list:
                    files = [file_path]

            multiple_files = len(files) > 1
            if file_type == "text" and multiple_files:
                self.data[key] = {}
            for f in files:
                if file_type == "text":
                    self.loadTextFile(key, f, multiple_files, transpose)
                elif file_type == "model":
                    self.loadModelFile(key, f)
                elif file_type == "par":
                    self.loadParFile(key, f)
                elif file_type == "image":
                    self.loadImageDim(key, f)
                elif file_type == "pickle":
                    self.loadPickleFile(key, f)
                elif file_type == "text-str":
                    self.loadTextStr(key, f)
                else:
                    raise Exception(f"File type {file_type} not recognized")

            self.counter = 0

        if write:
            self.write()

    def updateData(self, data):

        for key in data.keys():
            self.data[key] = data[key]


    def meta2PYP(self, path=".", data_path="."):
        """
        Write corresponding pyp files
        """
        name = self.micrograph
        if self.isSPR():
            for key in self.data.keys():
                if "drift" in key:
                    xf_motion = self.data["drift"].to_numpy()
                    np.savetxt(os.path.join(path, name + ".xf"), xf_motion, fmt="%s", delimiter='\t')
                elif key == "ctf":
                    ctf = self.data["ctf"].to_numpy()
                    np.savetxt(os.path.join(path, name + ".ctf"), ctf)
                elif key == "box":
                    boxx = self.data["box"].to_numpy()
                    if not os.path.exists(os.path.join(path, name + ".boxx")):
                        np.savetxt(os.path.join(path, name + ".boxx"), boxx, fmt="%s", delimiter='\t')
                    if not os.path.exists(os.path.join(path, name + ".box")):
                        np.savetxt(os.path.join(path, name + ".box"), boxx[:,:4], fmt="%s", delimiter='\t')
                elif key == "ctf_avrot":
                    avgrot = self.data["ctf_avrot"]
                    np.savetxt(os.path.join(path, name + "_avgrot.txt"), avgrot.T, fmt="%s", delimiter='\t')

        elif self.isTomo():
            prospective_keys = set(self.files.keys())
            existing_keys = prospective_keys.intersection(self.data.keys())
            for key in existing_keys:

                file_type = self.files[key]["format"]
                file_path = self.files[key]["path"]
                data = self.data[key]

                if file_type == "text":
                    transpose = False
                    template = None
                    if key == "drift" and self.parameters is not None:
                        if "frames" in self.data:
                            files = self.data["frames"]
                            template = [str(Path(f).stem) + ".xf" for f in files]
                    elif key == "ctf_avrot" and isinstance(data, dict):
                        # The index is the dict key. Do not wait for .pyp_config.toml:
                        # without it the path is still "{series}_*_ctffind4_avrot.txt"
                        # and savetxt creates a file with a literal asterisk.
                        template = [str(self.files[key]["path"] % (self.micrograph)).replace("*", "%04d" % (index)) for index in data.keys()]
                        transpose = True
                    elif key == "ts_ctf_avgrot" and self.parameters is not None:
                        template = None
                        transpose = True
                    elif key == "ctf_tilt" and isinstance(data, dict):
                        template = [str(self.files[key]["path"] % (self.micrograph)).replace("????", "%04d" % (index)) for index in data.keys()]
                        transpose = True
                        # convert metadata from ctffind4 to ctffind5 format for backwards compatibility
                        if len(data[0].keys()) == 6:
                            # add three new columns: "tilt_axis_angle", "tilt_angle", "thickness"
                            data["tilt_axis_angle"] = 0
                            data["tilt_angle"] = 0
                            data["thickness"] = 0
                    elif key == "global_ctf" and self.parameters is not None:
                        ctf = self.data["global_ctf"].to_numpy()
                        np.savetxt(os.path.join(path, name + ".ctf"), ctf)
                    try:
                        self.writeTextFile(data, file_path, output_path=path, template=template, transpose=transpose)
                    except Exception:
                        # A leftover wildcard means the tilt index was never filled in.
                        # Swallowing that leaves "{series}_*_ctffind4_avrot.txt" on disk.
                        if template is None and any(char in file_path for char in "*?"):
                            raise
                        pass
                elif file_type == "model":
                    self.writeModelFile(data, os.path.join(path, file_path))
                elif file_type == "tomo" or file_type == "image":
                    pass
                elif file_type == "pickle":
                    self.writePickleFile(data, os.path.join(path, file_path))
                elif file_type == "text-str":
                    self.writeTextStr(data, os.path.join(path, file_path))
                else:
                    raise Exception(f"File type {file_type} not recognized")
        else:
            raise Exception("Mode not recognized")  


    def loadTextFile(self, key, file, mutiple_files=False, transpose=False):
        """ Load data from text file 
        """
        assert (key in self.files), f"{key} not in the schema"
        assert (os.path.exists(file)), f"{file} does not exist"
        
        arr = np.loadtxt(file, ndmin=2, comments=HEADERS, dtype=float)

        if transpose:
            arr = arr.T
        header = self.files[key]["header"]
        index = self.files[key]["index"]

        assert (len(header) == arr.shape[1]), f"Headers do not match the dimension of array ({key},{file}): {len(header)} != {arr.shape[1]}"

        df = pd.DataFrame(arr, index=index, columns=header)

        if mutiple_files:
            if key not in self.data:
                self.data[key] = {}
            self.data[key][self.counter] = df
            self.counter += 1
        else:        
            self.data[key] = df

    def loadPickleFile(self, key, file):
        """ Load data from pickle file 
        """
        assert (key in self.files), f"{key} not in the schema"
        assert (os.path.exists(file)), f"{file} does not exist"
        
        with open(file,'rb') as f:
            self.data[key] = pickle.load(f)

    def loadModelFile(self, key, file):
        """ Load data from IMOD model file
        """
        assert (key in self.files), f"{key} not in the schema"
        assert (os.path.exists(file)), f"{file} does not exist"

        header = self.files[key]["header"]

        command = f"{get_imod_path()}/bin/imodinfo -a {file}"
        [output, _] = run_shell_command(command, log_level=logging.NOTSET)

        modfile = output.split("contour")
        indexes = []
        if len(modfile) > 1:
            for c in range(1, len(modfile)):
                # split the contour once: re-splitting it for every point is quadratic in the point count
                lines = modfile[c].split("\n")
                points_in_contour = int(lines[0].split()[2])
                for point in range(points_in_contour):
                    indexes.append(
                        np.array(lines[point + 1].split(), dtype=float)
                    )

        arr = np.array(indexes)
        if len(arr) > 0:
            # remove fourth column if using a 5-column model format
            if arr.shape[1] == 5:
                arr = np.delete( arr, 3, 1 )
            # add fourth column if using a 3-column model format
            elif arr.shape[1] == 3 and file.endswith(".spk"):
                arr = np.hstack((arr, np.zeros((arr.shape[0], 1))))
            assert (len(header) == arr.shape[1]), f"Headers do not match the dimension of array ({key},{file}): {len(header)} != {arr.shape[1]}"
    
            df = pd.DataFrame(arr, columns=header)
            self.data[key] = df


    def loadImageDim(self, key, file):
        """ Load dimension of tomogram from .rec 
        """
        assert (key in self.files), f"{key} not in the schema"
        assert (os.path.exists(file)), f"{file} does not exist"

        header = self.files[key]["header"]

        command = f"{get_imod_path()}/bin/header -size '{file}'"
        [output, error] = run_shell_command(command, log_level=logging.NOTSET)

        x, y, z = list(map(int, output.split()))
        if file.endswith(".rec"):
            arr = np.array([x, z, y])
        else:
            arr = np.array([x, y, z])
        arr.resize((1, 3))

        df = pd.DataFrame(arr, columns=header)
        self.data[key] = df

    def loadTextStr(self, key, file):
        assert (key in self.files), f"{key} not in the schema"
        assert (os.path.exists(file)), f"{file} does not exist"

        lst = [file for file in open(file, 'r').read().split("\n")]
        self.data[key] = lst

    def loadParFile(self, key, file):
        """ Load data from parfile
        """
        return 

    def update(self, key, filename, write=True):
        """ 
        """
        if write:
            self.write()

    def toArray(self, key):
        """ Return data in form of numpy array by key

        Args:
            key (str): key in the data dictionary
        """
        return 


    def write(self):
        """ Write out pickle file
        """
        if self.parameters is not None:
            project_params.record_gain_reference_in_metadata(
                self, self.parameters, project_params.resolve_project_dir(),
            )

        destination = os.path.abspath(self.filename)
        temporary = os.path.join(
            os.path.dirname(destination),
            f".{os.path.basename(destination)}.{uuid.uuid4().hex}.tmp",
        )
        fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
        try:
            with os.fdopen(fd, "wb") as file:
                if os.path.exists(destination) and not os.path.islink(destination):
                    os.fchmod(file.fileno(), stat.S_IMODE(os.stat(destination).st_mode))
                pickle.dump(self.data, file)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, destination)
        finally:
            if os.path.lexists(temporary):
                os.unlink(temporary)

    def writeTextFile(self, data, path, output_path=".", template=None, transpose=False):
        """ Produce text file(s) from numpy array

        Args:
            data (DataFrame): 2D data, it can also be numpy array
            path (str): output file name
            template (None or list, optional): List of file templates (it should be a list of raw frame movies). Defaults to None.
        """
        # if we have multiple files to output (i.e. frame alignment .xf in tomo)
        if template is not None:

            extension = os.path.splitext(os.path.basename(path))[1]
            self.counter = 0

            assert (type(data) == dict), "Data is expected to be a dictionary where keys are continuous indexes starting from 0"
            assert (len(data.keys()) == len(template)), f"Number of files do not match ({len(data.keys())} != {len(template)})"

            for t in template:
                template_ext = os.path.splitext(os.path.basename(t))[1]
                filename = os.path.join( output_path, os.path.basename(t).replace(template_ext, extension) )
                try:
                    d = data[self.counter]
                except KeyError:
                    raise Exception(f"{self.counter} is out of range 0-{len(data.keys())-1}.")

                if transpose:
                    np.savetxt(filename, d.T, fmt="%f\t")
                else:
                    np.savetxt(filename, d, fmt="%f\t")
                self.counter += 1

            self.counter = 0
        elif transpose:
            filename = path % (self.micrograph)
            _reject_glob_filename(filename)
            np.savetxt(filename, data.T, fmt="%f\t")
        else:
            filename = path % (self.micrograph)
            _reject_glob_filename(filename)
            np.savetxt(filename, data, fmt="%f\t")

    def writePickleFile(self, data, path):
        """ Produce pickle file(s)

        Args:
            data (DataFrame): 2D data, it can also be numpy array
            path (str): output file name
        """
        # if we have multiple files to output (i.e. frame alignment .xf in tomo)
        with open( path % (self.micrograph), 'wb') as f:
            pickle.dump(data, f)

    def writeTextStr(self, data, path):

        with open(path, "w") as f:
            f.write("\n".join(data))

    def writeModelFile(self, data, path):

        path = path % self.micrograph

        tmp = os.path.join( os.environ["PYP_SCRATCH"], f"{self.micrograph}_tmp.txt" )

        # swap y and z
        c = data.columns
        data[[c[1], c[2]]] = data[[c[2], c[1]]]

        np.savetxt(tmp, data.values, fmt="%f\t")

        # generate model from txt
        if data.shape[1] > 3:
            command = f"{get_imod_path()}/bin/point2model -scat -sphere 5 -values 1 {tmp} {path}"
        else:
            command = f"{get_imod_path()}/bin/point2model -scat -sphere 5 {tmp} {path}"
        run_shell_command(command, log_level=logging.TRACE)
        if os.path.exists(tmp):
            os.remove(tmp)

        # label yz-swap in the model file
        command = f"{get_imod_path()}/bin/imodtrans -Y -T {path} {path}~ && mv {path}~ {path}"
        run_shell_command(command, log_level=logging.TRACE)


    def getMissings(self):
        """ Get mssing entries in the metadata
        """
        return list(set(self.files.keys()) - set(self.data.keys()))


    def refresh_entries(self, parameters, update_virion=False):
        # clean metadata entries based on parameters from pyp
        meta_update = False
        # remove entries that need to be re-calculated
        pre_processing = parameters.get("micromon_block") in ("tomo-preprocessing","tomo-pure-preprocessing","","tomo-session","tomo-import","tomo-import-pure")
 
        if "ctf_force" in parameters and parameters["ctf_force"] and pre_processing:
            logger.info(
                f"CTF parameters will be re-computed"
            )
            if "ctf" in self.data:
                del self.data["ctf"]
                meta_update = True
            if "ctf_avrot" in self.data:
                del self.data["ctf_avrot"]
                meta_update = True
            if "ts_ctf_avgrot" in self.data:
                del self.data["ts_ctf_avgrot"]
                meta_update = True
            if "ctf_tilt" in self.data:
                del self.data["ctf_tilt"]
                meta_update = True

        if "movie_force" in parameters and parameters["movie_force"] and not ( parameters["data_mode"] == "tomo" and parameters["movie_no_frames"] ) and "drift" in self.data and pre_processing:
            logger.info(
                f"Movie drift parameters will be re-computed"
            )
            del self.data["drift"]
            meta_update = True

        if parameters["data_mode"] == "tomo":
            if "tomo_vir_force" in parameters and parameters["tomo_vir_force"]:
                if "vir" in self.data:
                    logger.info(
                        f"Virion parameters will be re-computed"
                    )
                    if not parameters.get("micromon_block") == "tomo-segmentation-closed":
                        del self.data["vir"]
                        meta_update = True
                # also remove tomo spk
                if "box" in self.data:
                    del self.data["box"]
                    meta_update = True

            if "tomo_ali_force" in parameters and parameters["tomo_ali_force"] and parameters.get("tomo_ali_method") != "import" and "ali" in self.data and pre_processing:
                logger.info(
                    f"Tilt-series alignments will be re-computed"
                )
                del self.data["ali"]
                meta_update = True

        if ( "detect_force" in parameters and parameters["detect_force"] or update_virion ) and 'box' in self.data:
            logger.info(
                f"Particle detection will be re-computed"
            )
            del self.data["box"]
            meta_update = True

        # update current pkl file
        if meta_update:
            self.write()
            logger.info("Updating metadata (pkl) file")


def getTomoBinFactor(original_x, original_y, bin_tomo_x=512):

    squarex = math.ceil(original_x / (bin_tomo_x * 1.0)) * bin_tomo_x
    squarey = math.ceil(original_y / (bin_tomo_x * 1.0)) * bin_tomo_x
    square = max(squarex, squarey)

    return square, square / bin_tomo_x


def getTomoRefinement(tomo_name, matrix, tilt_angles, spike_counter, counter):

    BOX = 256
    center = BOX / 2
    low_tilt = tilt_angles[0][0]
    high_tilt = tilt_angles[-1][0]
    m = matrix
    spike_name = f"{tomo_name}_spk{spike_counter:04d}.rec"

    components = [counter, low_tilt, high_tilt, center, center, center, BOX, BOX, BOX, 0, 0, 0, 
                    m[0, 0], m[0, 1], m[0, 2], m[0, 3],
                    m[1, 0], m[1, 1], m[1, 2], m[1, 3],
                    m[2, 0], m[2, 1], m[2, 2], m[2, 3],
                    m[3, 0], m[3, 1], m[3, 2], m[3, 3], 
                    1, 1, 1, 0, spike_name]

    components = list(map(str, components))

    return "\t".join(components)


def _relion_ctf_scalefactor(tilt_angle_deg):
    """Ice-thickness CTF amplitude scale: Relion reconstruct tomograms writes cos(tilt)."""
    return math.cos(math.radians(float(tilt_angle_deg)))


def _relion5_particle_image_size(ptl_global, tomo_rec=None):
    """2D particle box size for Relion optics, not leftover tomo_ext_size."""
    try:
        box = int(ptl_global["box_size"].values[0] or 0)
    except (KeyError, IndexError, TypeError, ValueError):
        box = 0
    if box > 0:
        return box
    if tomo_rec is not None:
        try:
            return int(tomo_rec["tomo_ext_size"].values[0] or 0)
        except (KeyError, IndexError, TypeError, ValueError):
            return 0
    return 0


def _relion5_compact_2d_stack(visible_images):
    """Relion 5 2D particle stacks store only visible frames.

    Relion extract writes compact stacks via getVisibleSlices. relion_refine
    then loops img_id in 0..n_visible-1 and calls getImage(img_id) on the MRC.
    Padding missing tilts with zeros makes those leading slices empty, so the
    initial sigma2_noise estimate for that optics group is all-negative.
    """
    stack = np.asarray(visible_images)
    if stack.ndim == 2:
        stack = stack[np.newaxis, ...]
    if stack.ndim != 3:
        raise ValueError(
            f"Relion 5 2D stack must be (n, y, x) or (y, x), got shape {stack.shape}"
        )
    return stack


def _relion5_centered_coords_angst(
    relion_x, relion_y, relion_z, size_x, size_y, size_z, pixel_size
):
    """Å from tomogram centre for Relion 5 particles.star.

    Relion 5 reads rlnCenteredCoordinateAngst as
    coord_px = centred_A / tiltSeriesPixelSize + (size/2).
    Relion-4 rlnCoordinateX is unbinned tomogram pixels matching rlnTomoSizeX.
    """
    pixel_size = float(pixel_size)
    return (
        (float(relion_x) - float(size_x) / 2.0) * pixel_size,
        (float(relion_y) - float(size_y) / 2.0) * pixel_size,
        (float(relion_z) - float(size_z) / 2.0) * pixel_size,
    )


def _relion5_origin_angst_from_cistem(dx, dy, dz):
    """Relion OriginAngst from cistem2_alignment2Relion translations.

    cistem2 returns -Particle.shift. Relion OriginAngst is the opposite
    sign (the mapping Relion recovered vs artiax). CenteredCoordinate
    stays the unbaked 3D position.
    """
    return (-float(dx), -float(dy), -float(dz))


def _tilt_from_extended(series_tilts, scanord):
    """Refined Tilt for one stack slice, or None if the parfile has no record.

    Extended tilt blocks are keyed by TIND, the acquisition order, which on a
    dose-symmetric series is not the slice index in the aligned stack. Only that
    key is accepted: refinement drops the highest-dose tilts, and falling back to
    the slice index would find whichever tilt happens to have been acquired in
    that position and silently return a completely different angle. Callers are
    expected to keep the tilt-series metadata when there is no record.
    """
    if not series_tilts:
        return None

    keys = [scanord]
    try:
        as_int = int(scanord)
    except (TypeError, ValueError):
        as_int = None
    if as_int is not None and as_int != scanord:
        keys.append(as_int)

    for key in keys:
        regions = series_tilts.get(key)
        if regions:
            return regions[0] if 0 in regions else next(iter(regions.values()))

    # The extended file may store TIND as a float.
    try:
        wanted = float(scanord)
    except (TypeError, ValueError):
        return None
    for stored, regions in series_tilts.items():
        try:
            if float(stored) == wanted and regions:
                return regions[0] if 0 in regions else next(iter(regions.values()))
        except (TypeError, ValueError):
            continue
    return None


class GlobalMetadata:
    """
    Merge all the metadata and convert to different format
    """
    def __init__(self, name, parameters, imagelist="", mode="spr", getpickle=False, parfile="", path="."):
        self.name = name
        self.mode = mode
        self.data = {}
        self.refinement = pd.DataFrame()
        self.extended = []

        try: 
            self.scope_data = pd.DataFrame(
                {
                    "pixel_size": parameters["scope_pixel"], 
                    "AC": parameters["scope_wgh"], 
                    "fames": 60, 
                    "movie_Xsize": 5760, 
                    "movie_Ysize": 4092,
                    "voltage": parameters["scope_voltage"], 
                    "CS": parameters["scope_cs"], 
                    "total_dose": 60, 
                    "negative_stain": 0,
                    "phase_plate": 0,
                    "dose_rate": parameters["scope_dose_rate"],
                }, 
                index=["scope"]
                )

            if "tomo" in mode:
                self.tomo_rec = pd.DataFrame(
                    {
                        "tomo_rec_binning" : parameters["tomo_rec_binning"], 
                        "tomo_rec_thickness" : parameters["tomo_rec_thickness"], 
                        "tomo_ext_binn" : parameters["tomo_ext_binn"], 
                        "tomo_ext_size" : parameters["tomo_ext_size"], 
                        "tomo_ali_square" : "true" if parameters.get("tomo_ali_square") else "false", 
                        "tomo_ali_format" : "true" if parameters.get("tomo_ali_format") else "false",
                    }, 
                    index=["tomogram"]
                )

            self.micrograph_global = pd.DataFrame(
                {
                    "image_pixel_size": parameters["scope_pixel"], 
                    "image_Xsize": 5760, 
                    "image_Ysize": 4092, 
                    "ctf_hand": parameters["csp_ctf_handedness"] if "csp_ctf_handedness" in parameters else 1.0,
                }, 
                index=["micrograph"]
                )

            self.ptl_global = pd.DataFrame(
                {
                    "ptl_bin": int(parameters["extract_bin"] if "extract_bin" in parameters else 1),
                    "ptl_pixel_size": float(parameters["scope_pixel"]) * int(parameters["extract_bin"] if "extract_bin" in parameters else 1),  
                    "inversed": 0,
                    "normalized":  0,
                    "box_size": parameters["extract_box"] if "extract_box" in parameters else 0, 
                    "dimension": 2,
                }, 
                index=["particle"]
                )
        except:
            type, value, traceback = sys.exc_info()
            sys.__excepthook__(type, value, traceback)
            logger.warning("Some PYP parameters are missing, metadata initialized with empty tables")
            self.scope_data = pd.DataFrame()
            self.micrograph_global = pd.DataFrame()
            self.ptl_global = pd.DataFrame()

        if getpickle and isinstance(imagelist, list):
            self.MergePickle(imagelist, path)

        if parfile:
            par_imagelist = imagelist if isinstance(imagelist, list) and len(imagelist) > 0 else None
            self.Read_GlobalParfile(parfile, imagelist=par_imagelist)
        else:
            logger.info(
                "Only global metadata will be exported"
                )

        # update image size if possible (from pkl files)
        if len(self.data.keys()) > 0:
            randome_micrograph = list(self.data.keys())[0]
            if "image" in self.data[randome_micrograph]:
                data = self.data[randome_micrograph]["image"].values[0]

                self.scope_data["movie_Xsize"] = data[0]
                self.scope_data["movie_Ysize"] = data[1]
                self.micrograph_global["image_Xsize"] = data[0]
                self.micrograph_global["image_Ysize"] = data[1]

    def MergePickle(self, imagelist, path="."):
        """
        Read individual local pickle files and merge the metadata ready to conversion
        """
        pickle_files = glob.glob(os.path.join(path, "*.pkl"))
        pickle_list = [x.split("/")[-1].replace(".pkl", "") for x in pickle_files] 
        
        assert not set(imagelist).difference(set(pickle_list)), f"Dataset images list not matching pickle files, check missing ones"
        merged_locals = {}
        for file in imagelist:
            picklefile = os.path.join(path, file + ".pkl")
            local_meta_data = pd.read_pickle(picklefile)
            merged_locals[file] = local_meta_data
        self.data.update(merged_locals)


    def WritePickle(self, path=".", to_pyp=False):
        
        imagelist = list(self.data.keys())
        if "spr" in self.mode:
            is_spr = True
        else:
            is_spr = False    
        for image in imagelist:
            localdata = self.data[image]
            localmeta = LocalMetadata(os.path.join(path, image + ".pkl"), is_spr = is_spr)
            localmeta.updateData(localdata)
            localmeta.write()
            if to_pyp:
                localmeta.meta2PYP(path=path)


    def UpdateGeneral(self, data=None, fromstar=True, frompar=False):
        if self.data and frompar:
            if "spr" in self.mode:
                self.micrograph_global.at[0, 
                    ["image_pixel_size", "image_Xsize", "image_Ysize" ]
                    ] = self.data[list(self.data.keys())[0]]["ctf"][["pixel_size", "x", "y"]].values
            elif "TOMO" in self.mode:
                pass
        elif not data.empty and fromstar:
            if "spr" in self.mode:
                self.scope_data.at[0, "fames"] =  float(data[[Relion.IMAGESIZEZ]].values)
                self.scope_data.at[0, "movie_Xsize"] =  float(data[[Relion.IMAGESIZEX]].values)
                self.scope_data.at[0, "movie_Ysize"] =  float(data[[Relion.IMAGESIZEY]].values)
                self.scope_data.at[0, "voltage"] =  float(data[[Relion.VOLTAGE]].values)
                self.scope_data.at[0, "dose_rate"] =  float(data[[Relion.MICROGRAPHDOSERATE]].values)
                micrographsizeX = float(data[Relion.IMAGESIZEX].values[0]) * float(data[Relion.MICROGRAPHBIN].values[0])
                micrographsizeY = float(data[Relion.IMAGESIZEY].values[0]) * float(data[Relion.MICROGRAPHBIN].values[0])
                self.micrograph_global[["image_Xsize"]] = micrographsizeX
                self.micrograph_global[["image_Ysize"]] = micrographsizeY
 

    def UpdatePtlOptics(self, data, fromstar=True):
        
        if fromstar:
            if Relion.IMAGEPIXELSIZE in data.columns:
                self.ptl_global.at[0, "ptl_pixel_size"] = data[Relion.IMAGEPIXELSIZE].values[0]
            if Relion.IMAGESIZE in data.columns:
                self.ptl_global["box_size"] = data[Relion.IMAGESIZE].values[0]
            if Relion.IMAGEDIMENSION in data.columns:
                self.ptl_global["dimension"] = data[Relion.IMAGEDIMENSION].values[0]
            self.ptl_global["inversed"] = 1
            self.ptl_global["normalized"] = 1


    def UpdateDrift(self, imagename, xyarray, fromstar=True):
        if "spr" in self.mode and fromstar:
            if imagename not in self.data.keys():
                self.data.update({imagename: {}})
            drift_col = ["m00", "m01", "m02", "m03", "dx", "dy"]    
            frames = xyarray.shape[0]
            m00 = np.array([1] * frames).reshape(-1, 1)
            m01 = np.array([0] * frames).reshape(-1, 1)
            m02 = np.array([0] * frames).reshape(-1, 1)
            m03 = np.array([1] * frames).reshape(-1, 1)

            drift = np.hstack((m00, m01, m02, m03, xyarray)).astype(float)
            
            self.data[imagename]["drift"] = pd.DataFrame(drift, columns=drift_col)


    def UpdateCTF(self, imagename, data, fromstar=True):
        if "spr" in self.mode and fromstar:
            
            """
            {"ctf index": ["mean_df", "cc", "DF1", "DF2", "ANGAST", "ccc", 
                    "x", "y", "z", "pixel_size", "voltage", "magnification", "cccc", "counts" ]}
            CTF_PARAMS = [DEFOCUSU, DEFOCUSV, DEFOCUSANGLE, CS, PHASESHIFT, AC,
                BEAMTILTX, BEAMTILTY, BEAMTILTCLASS, CTFSCALEFACTOR, CTFBFACTOR,
                CTFMAXRESOLUTION, CTFFIGUREOFMERIT]
            """
            ctfindex = [
                "mean_df", "cc", "DF1", "DF2", "ANGAST", "ccc", 
                "x", "y", "z", "pixel_size", "voltage", "magnification", "cccc", "counts" 
            ]
            if imagename not in self.data.keys():
                self.data.update({imagename: {}})
            self.data[imagename]["ctf"] = pd.DataFrame(index=ctfindex, columns=["ctf"])
            # necessary values u, v, ast.values
            df1 = data[Relion.DEFOCUSU].values[0]
            df2 = data[Relion.DEFOCUSV].values[0] 
            angast = data[Relion.DEFOCUSANGLE].values[0]
            meandf = (float(df1) + float(df2)) / 2
            if Relion.CTFFIGUREOFMERIT in data.columns:          
                cc = data[Relion.CTFFIGUREOFMERIT].values[0]
                ccc = data[Relion.CTFFIGUREOFMERIT].values[0]
            else:
                cc = 0
                ccc = 0
            if Relion.CTFMAXRESOLUTION in data.columns:          
                cccc = data[Relion.CTFMAXRESOLUTION].values[0]
            else:
                cccc = 0 
            x = self.micrograph_global["image_Xsize"].values[0]
            y = self.micrograph_global["image_Ysize"].values[0]
            z = 1
            pixelsize = self.micrograph_global["image_pixel_size"].values[0]
            voltage = self.scope_data["voltage"].values[0]
            mag = 10000
            counts = 0

            self.data[imagename]["ctf"] = pd.DataFrame(np.array(
                [meandf, cc, df1, df2, angast, ccc, x, y, z, pixelsize, voltage, mag, cccc, counts], dtype=float
                ).reshape(-1,1), index=ctfindex, columns=["ctf"])


    def UpdateCoord(self, imagename, coordsarray, fromstar=True):
        
        if fromstar:
            if imagename not in self.data.keys():
                self.data.update({imagename: {}})

            boxsize = self.ptl_global["box_size"].values[0]
            ptl_psz = self.ptl_global["ptl_pixel_size"].values[0]
            original_pz = self.micrograph_global["image_pixel_size"].values[0]
            orginal_boxsize = boxsize * ptl_psz / original_pz
            ptl_num = coordsarray.shape[0]
            boxx = ["x", "y", "Xsize", "Ysize", "inside", "selection"]
            xsize = np.array([orginal_boxsize] * ptl_num).reshape(-1, 1)
            inside =  np.array([1] * ptl_num).reshape(-1, 1)
            selection =  np.array([0] * ptl_num).reshape(-1, 1)
            # center to the upleft corner
            coordsarray[:,0] = coordsarray[:,0] - xsize[0,0]/2
            coordsarray[:,1] = coordsarray[:,1] - xsize[0,0]/2
            box = np.hstack((coordsarray, xsize, xsize, inside, selection))
            self.data[imagename]["box"] = pd.DataFrame(box, columns=boxx)  


    def Read_GlobalParfile(self, parfile, imagelist=None):
        """
        Read global refinement parfile to standard metadata
        """
        assert os.path.isdir(parfile), "Input parameter path is not a directory"
        
        parameter_list = [image_name for image_name in glob.glob(os.path.join(parfile, "*.cistem")) if not "_extended" in image_name and not "_stat.cistem" in image_name]
        if imagelist is not None:
            allowed = set(imagelist)
            parameter_list = [
                path
                for path in parameter_list
                if Path(path).name.split("_r0")[0] in allowed
            ]

        par_data, tilt_dict, particles_dict = cistem_star_file.merge_all_binary_with_filmid(
            parameter_list, read_extend=True, intact=True, imagelist=imagelist
        )

        self.refinement = pd.DataFrame(par_data, columns=cistem_star_file.Parameters.HEADER_STRS)
        self.extended = [tilt_dict, particles_dict]


    def meta2Star(self, filename, imagelist, select=1, stack="stack.mrcs", parfile="", frame_refinement=False, version="30001", output_path=".", write_optimisation_set=True):
        """
        From metadata to star file for relion import
        """
        # refinement star
        version = "# version " + version + "\n"

        # replace image id with image names
        mapping_dict = {i: value for i, value in enumerate(imagelist)}

        self.refinement["IMAGE_IS_ACTIVE"] = self.refinement["IMAGE_IS_ACTIVE"].map(mapping_dict)
        
        if "spr" in self.mode:

            """
            # update micrograph names to film column
            coord = []
            newfilm = self.refinement["IMAGE_IS_ACTIVE"].copy()
            for id, imagename in enumerate(imagelist):
                
                relion_image_path = os.path.join(output_path, "Micrographs")
                relion_image = os.path.join(relion_image_path, imagename + ".mrc")
                
                mask = self.refinement["IMAGE_IS_ACTIVE"].astype(int).isin([id])
                newfilm.mask(mask, other=relion_image, inplace=True)
                
                # extract box coordinates, shift from left corner to center
                boxx = self.data[imagename]["box"].astype(int)
                boxx["x"] = boxx["x"] + boxx["Xsize"]/2
                boxx["y"] = boxx["y"] + boxx["Ysize"]/2
                coord.append(boxx.loc[(boxx["inside"] >= 1) & (boxx["selection"] >= select), "x" : "y"])

            self.refinement["FILM"] = newfilm

            self.refinement[["COORDX", "COORDY"]] = pd.concat(coord, axis=0, ignore_index=True)
            
            assert self.refinement["NO"].size == self.refinement["COORDX"].size, f"Particle number is not equal to box coordinates number"

            """

            optics_header = """

data_optics

loop_ 
_rlnOpticsGroup #1 
_rlnOpticsGroupName #2 
_rlnAmplitudeContrast #3 
_rlnSphericalAberration #4 
_rlnVoltage #5 
_rlnImagePixelSize #6 
_rlnMicrographOriginalPixelSize #7 
_rlnImageSize #8 
_rlnImageDimensionality #9 
"""
            data_particles_header = """
data_particles

loop_ 
_rlnImageName #1 
_rlnMicrographName #2 
_rlnCoordinateX #3 
_rlnCoordinateY #4 
_rlnAnglePsi #5 
_rlnAngleTilt #6  
_rlnAngleRot #7 
_rlnDefocusU #8 
_rlnDefocusV #9 
_rlnDefocusAngle #10 
_rlnOriginXAngst #11 
_rlnOriginYAngst #12 
_rlnPhaseShift #13 
_rlnOpticsGroup #14
_rlnGroupNumber #15 
_rlnRandomSubset #16 
        """
            
            os.makedirs("relion", exist_ok=True)
            saved_file = os.path.join(output_path, "relion", filename)
            if not frame_refinement:
                ac = self.scope_data["AC"].values[0]
                cs = self.scope_data["CS"].values[0]
                voltage = self.scope_data["voltage"].values[0]
                ptl_pxl = self.ptl_global["ptl_pixel_size"].values[0]
                # get values and write refine star
                if not os.path.exists(stack):
                    optics_group = 1
                    optics_groupname = "opticsGroup" + str(optics_group)
                    image_original_pxl = self.micrograph_global["image_pixel_size"].values[0]
                    ptl_size = self.ptl_global["box_size"].values[0]
                    ptl_dimension = self.ptl_global["dimension"].values[0]

                    data_optics = version  +  optics_header 
                    data_optics_value = f"\n{optics_group}  {optics_groupname}  {ac}    {cs}    {voltage}   {ptl_pxl}   {image_original_pxl}    {ptl_size}  {ptl_dimension} \n\n"
                    data_optics_str = data_optics + data_optics_value

                    shifts = - (self.refinement[["X_SHIFT", "Y_SHIFT"]].astype(int))

                    align_ctf = self.refinement[["PSI", "THETA", "PHI", "DEFOCUS_1", "DEFOCUS_2", "DEFOCUS_ANGLE"]]
                    micrograph_coord = self.refinement[["IMAGE_IS_ACTIVE", "ORIGINAL_X_POSITION", "ORIGINAL_Y_POSITION"]]
                    total_ptl = int(self.refinement.iloc[-1, 0])
                    length = len(str(total_ptl))
                    ptl_name = pd.DataFrame([f"{i:0{length}d}@stack.mrcs" for i in range(1, total_ptl + 1)], columns=["PTL_NAME"])
                    phase_op_group = pd.DataFrame(
                        {
                            "PHASE": np.array([0] * total_ptl), 
                            "OPTGROUP": np.array([1] * total_ptl),
                            "GROUPNUM": np.array([1] * total_ptl), 
                        }
                    )

                    randomsubset = pd.DataFrame(np.random.randint(1, high=3, size=total_ptl, dtype=int), columns=["RAND_SUBSET"])
                    columns = [ptl_name, micrograph_coord, align_ctf, shifts, phase_op_group, randomsubset]
                    star_columns = pd.concat(columns, axis=1)
                    star_header = data_optics_str + version + data_particles_header
                    npvalue = star_columns.to_numpy(dtype=str, copy=True)

                    np.savetxt(saved_file, npvalue, fmt='%s', header=star_header, delimiter="\t", comments='')

                else:

                    comm = "par2star.py --stack {0} --apix {1} --ac {2} --cs {3} --voltage {4} {5} {6}".format(
                        stack, ptl_pxl, ac, cs, voltage, parfile, saved_file
                    )
                    run_shell_command(comm, log_level=logging.TRACE)
                logger.info(f"Alignments exported to {Path(saved_file).resolve()}")
            else:
                # mostly using stack instead of exporting raw shifts
                pass

        elif "tomo" in self.mode:
        # tomo conversion
            tomo_data_header = """
data_global

loop_ 
_rlnTomoName #1 
_rlnTomoTiltSeriesName #2 
_rlnTomoFrameCount #3 
_rlnTomoSizeX #4 
_rlnTomoSizeY #5 
_rlnTomoSizeZ #6 
_rlnTomoHand #7 
_rlnOpticsGroupName #8 
_rlnTomoTiltSeriesPixelSize #9 
_rlnVoltage #10 
_rlnSphericalAberration #11 
_rlnAmplitudeContrast #12 
_rlnTomoImportFractionalDose #13 
"""
        
        # tomo tilt would be one block for each tilt series
        # tomo tilt data: data_{tilt_name}
            tomo_tilt_header = """
data_%s

loop_ 
_rlnTomoProjX #1 
_rlnTomoProjY #2 
_rlnTomoProjZ #3 
_rlnTomoProjW #4 
_rlnDefocusU #5 
_rlnDefocusV #6 
_rlnDefocusAngle #7 
_rlnCtfScalefactor #8 
_rlnMicrographPreExposure #9 
"""
        # subtomograms refinement star
            optics_header = """
data_optics

loop_ 
_rlnOpticsGroup #1 
_rlnOpticsGroupName #2 
_rlnSphericalAberration #3 
_rlnVoltage #4 
_rlnTomoTiltSeriesPixelSize #5 
_rlnCtfDataAreCtfPremultiplied #6 
_rlnImageDimensionality #7 
_rlnTomoSubtomogramBinning #8 
_rlnImagePixelSize #9 
_rlnImageSize #10
        """
            data_particles_header = """
data_particles

loop_ 
_rlnTomoName #1 
_rlnTomoParticleId #2 
_rlnTomoManifoldIndex #3 
_rlnCoordinateX #4 
_rlnCoordinateY #5 
_rlnCoordinateZ #6 
_rlnOriginXAngst #7 
_rlnOriginYAngst #8 
_rlnOriginZAngst #9 
_rlnAngleRot #10 
_rlnAngleTilt #11 
_rlnAnglePsi #12 
_rlnClassNumber #13 
_rlnRandomSubset #14 
_rlnTomoParticleName #15 
_rlnOpticsGroup #16 
_rlnImageName #17 
_rlnCtfImage #18 
_rlnGroupNumber #19 
_rlnNormCorrection #20 
_rlnLogLikeliContribution #21 
_rlnMaxValueProbDistribution #22 
_rlnNrOfSignificantSamples #23
        """
            particles_header = """
# version 30001 by xpytools

data_particles

loop_
_rlnTomoName #1
_rlnTomoParticleId #2
_rlnTomoManifoldIndex #3
_rlnCoordinateX #4
_rlnCoordinateY #5
_rlnCoordinateZ #6
_rlnOriginXAngst #7
_rlnOriginYAngst #8
_rlnOriginZAngst #9
_rlnAngleRot #10
_rlnAngleTilt #11
_rlnAnglePsi #12
_rlnClassNumber #13
_rlnRandomSubset #14
_rlnLogLikeliContribution #15
_rlnImageName #16
"""

            particles_header_relion5_optics = f"""

data_general

_rlnTomoSubTomosAre2DStacks   1

data_optics

loop_
_rlnOpticsGroup #1
_rlnOpticsGroupName #2
_rlnSphericalAberration #3
_rlnVoltage #4
_rlnTomoTiltSeriesPixelSize #5
_rlnImageDimensionality #6
_rlnTomoSubtomogramBinning #7
_rlnImagePixelSize #8
_rlnImageSize #9
_rlnAmplitudeContrast #10
"""  

            particles_header_relion5_particles = f"""

data_particles 

loop_
_rlnTomoName #1
_rlnTomoParticleId #2
_rlnCenteredCoordinateXAngst #3
_rlnCenteredCoordinateYAngst #4
_rlnCenteredCoordinateZAngst #5
_rlnOriginXAngst #6
_rlnOriginYAngst #7
_rlnOriginZAngst #8
_rlnAngleRot #9
_rlnAngleTilt #10
_rlnAnglePsi #11
_rlnTomoParticleName #12
_rlnOpticsGroup #13
_rlnImageName #14
_rlnTomoVisibleFrames #15
"""

        # frame refined motion star, one block for each subtomogram
            motion_header = """
# version 30001

data_general

_rlnParticleNumber                   13320


# version 30001

data_TS_01/1

loop_
_rlnOriginXAngst #1
_rlnOriginYAngst #2
_rlnOriginZAngst #3
        """

            # global parameters
            pixel_size = self.scope_data["pixel_size"].values[0]
            voltage = self.scope_data["voltage"].values[0]
            cs = self.scope_data["CS"].values[0]
            ac = self.scope_data["AC"].values[0]
            dose_rate = self.scope_data["dose_rate"].values[0]

            dataset, format = os.path.splitext(filename)

            if not os.path.exists(output_path):
                os.makedirs(output_path)

            tomogram_file = os.path.join( os.path.abspath(output_path), f"relion/{dataset}_tomograms{format}")
            particle_file = os.path.join( os.path.abspath(output_path), f"relion/{dataset}_particles{format}")

            # 2 star files are required:
            # tomogram.star (for ImportTomo), coord.star (for ImportParticle)

            #################
            # tomogram.star #
            #################

            header = tomo_data_header
            body = ""

            logger.info(f"Exporting metadata for {len(self.data)} tomograms")
            with tqdm(desc="Progress", total=len(self.data), file=TQDMLogger()) as pbar:
                micrograph_counter = 1
                for micrograph in self.data.keys():
                    film_index = imagelist.index(micrograph)
                    data = self.data[micrograph]

                    # link tilt-series .mrc to relion folder if needed
                    if not os.path.exists(os.path.join(output_path, "relion", "Movies")):
                        os.makedirs(os.path.join(output_path, "relion", "Movies"))
                    if not os.path.exists(os.path.join(output_path, "relion", "Movies", f"{micrograph}.mrc")):
                        os.symlink(os.path.join(os.getcwd(), "mrc", f"{micrograph}.mrc"), os.path.join(output_path, "relion", "Movies", f"{micrograph}.mrc"))

                    # raw image size
                    num_tilts = data["image"].values[0][-1]
                    x = data["image"].values[0][0]
                    y = data["image"].values[0][1]

                    tomo_x = data["tomo"].values[0][0]
                    tomo_y = data["tomo"].values[0][1]
                    # tomo_z = data["tomo"].values[0][2]

                    # square, binning = getTomoBinFactor(x, y, bin_tomo_x=tomo_x)
                    binning = self.tomo_rec.loc["tomogram", "tomo_rec_binning"]
                    full_tomo_x = tomo_x * binning
                    full_tomo_y = tomo_y * binning
                    z = self.tomo_rec.loc["tomogram", "tomo_rec_thickness"]

                    # not sure what they are
                    hand = -1.0 if not self.micrograph_global["ctf_hand"].values[0] else 1.0
                    optic_group_name = f"opticsGroup{micrograph_counter}"

                    micrograph_optics = list(map(str, [micrograph, f"Movies/{micrograph}.mrc", num_tilts, full_tomo_x, full_tomo_y, z, hand, optic_group_name, pixel_size, voltage, cs, ac, dose_rate]))
                    header += "\t".join(micrograph_optics)
                    header += "\n"

                    body += "\n\n"
                    body += tomo_tilt_header % (micrograph)
                    for tilt in range(num_tilts):

                        tilt_angle = data["tlt"].values[tilt][0]
                        xf = data["ali"].values[tilt]

                        df1 = data["ctf"].values[tilt][1]
                        df2 = data["ctf"].values[tilt][2]
                        astang = data["ctf"].values[tilt][3]
                        scanord = data["order"].values[tilt][0]
                        exposure = scanord * dose_rate

                        # add csp tilt parameters to xf
                        dx_tilt = dy_tilt = 0.0
                        series_tilts = (
                            self.extended[0].get(micrograph, {})
                            if self.extended
                            else {}
                        )
                        tilt_obj = _tilt_from_extended(series_tilts, scanord)
                        if tilt_obj is not None:
                            dx_tilt = tilt_obj.shift_x
                            dy_tilt = tilt_obj.shift_y

                            tilt_angle = tilt_obj.angle

                        xf[4] -= dx_tilt / pixel_size
                        xf[5] -= dy_tilt / pixel_size

                        matrix = getRelionMatrix(tilt_angle, xf, z, [x, y], full_tomo_x, full_tomo_y)
                        matrix[:-1,3] = 0
                        for r in range(matrix.shape[0]):
                            body += f"[{matrix[r,0]:.8f},{matrix[r,1]:.8f},{matrix[r,2]:.8f},{matrix[r,3]:.8f}] "


                        ctf_scale = _relion_ctf_scalefactor(tilt_angle)
                        micrograph_tilt = list(map(str, [df1, df2, astang, ctf_scale, exposure]))
                        body += "\t".join(micrograph_tilt) + "\n"
                    micrograph_counter = micrograph_counter + 1
                    pbar.update(1)

            header += body
            with open(tomogram_file, "w") as f:
                f.write(header)
            logger.info(f"Tomogram metadata exported to {tomogram_file}")

            ###### end of tomogram.star #######

            #################
            #   coord.star  #
            #################
            header = particles_header_relion5_optics

            counter = 1
            manifold = 1
            class_num = 1
            random_subset = 2

            # fill out optics section
            optics_group = 1
            image_size = _relion5_particle_image_size(self.ptl_global, self.tomo_rec)
            for micrograph in self.data.keys():
                film_index = imagelist.index(micrograph)
                data = self.data[micrograph]
                x = data["image"].values[0][0]
                y = data["image"].values[0][1]
                tomo_x = data["tomo"].values[0][0]
                tomo_y = data["tomo"].values[0][1]
                tomo_z = data["tomo"].values[0][2]

                binning = self.tomo_rec.loc["tomogram", "tomo_rec_binning"]
                full_tomo_x = tomo_x * binning
                full_tomo_y = tomo_y * binning
                full_thickness = self.tomo_rec.loc["tomogram", "tomo_rec_thickness"]

                # coordinates = data["box"].values
                if micrograph in self.extended[1].keys():                                    
                    micrograph = list(map(str, [f"{optics_group}",  f"opticsGroup{optics_group}", f"{self.scope_data['CS'].values[0]}", f"{self.scope_data['voltage'].values[0]}", f"{self.micrograph_global['image_pixel_size'].values[0]}", 2, f"{self.ptl_global['ptl_bin'].values[0]}", f"{self.ptl_global['ptl_bin'].values[0]*self.micrograph_global['image_pixel_size'].values[0]}", f"{image_size}", f"{self.scope_data['AC'].values[0]}"]))
                    header += "\t".join(micrograph) + "\n"
                optics_group += 1

            # fill out particles section
            header += particles_header_relion5_particles
            
            logger.info(f"Exporting particle metadata from {len(self.data)} tomograms")
            with tqdm(desc="Progress", total=len(self.data), file=TQDMLogger()) as pbar:
                optics_group = 1
                for micrograph in self.data.keys():
                    film_index = imagelist.index(micrograph)
                    data = self.data[micrograph]
                    x = data["image"].values[0][0]
                    y = data["image"].values[0][1]
                    tomo_x = data["tomo"].values[0][0]
                    tomo_y = data["tomo"].values[0][1]
                    tomo_z = data["tomo"].values[0][2]

                    binning = self.tomo_rec.loc["tomogram", "tomo_rec_binning"]
                    full_tomo_x = tomo_x * binning
                    full_tomo_y = tomo_y * binning
                    full_thickness = self.tomo_rec.loc["tomogram", "tomo_rec_thickness"]

                    # coordinates = data["box"].values
                    if micrograph in self.extended[1].keys():
                        particle_obj = self.extended[1][micrograph]

                        current_film_index = self.refinement["IMAGE_IS_ACTIVE"].to_numpy() == micrograph
                        particle_counter = 1
                        combined_stack = os.path.join(output_path, "relion", "stacks", micrograph + "_stack.mrcs")
                        try:
                            from pyp.inout.image.core import get_image_dimensions

                            combined_nz = get_image_dimensions(combined_stack)[2]
                        except Exception:
                            combined_nz = None
                        for particle_index in particle_obj.keys():

                            particle_obj = self.extended[1][micrograph][particle_index]

                            ppsi = particle_obj.psi
                            ptheta = particle_obj.theta
                            pphi = particle_obj.phi
                            pshiftx = particle_obj.shift_x
                            pshifty = particle_obj.shift_y
                            pshiftz = particle_obj.shift_z

                            x = particle_obj.x_position_3d / binning
                            y = particle_obj.y_position_3d / binning
                            z = particle_obj.z_position_3d / binning

                            relion_x, relion_y, relion_z = spk2Relion(x, y, z, binning, full_tomo_x, full_tomo_y, thickness=full_thickness, tomo_x_bin=tomo_x, tomo_y_bin=tomo_y, tomo_z_bin=tomo_z)

                            # try different scanning orders to get particle alignment
                            """
                            # NOTE: ensure ptlind should match the index in spk file
                            for scanord in range(0, 40, 5):
                                condition = np.where(
                                                (self.refinement.values[:, FILM_COL] == film_index) & \
                                                (self.extended.values[:, PTLIND_COL - EXTEND_START] == particle_index) & \
                                                (self.extended.values[:, SCANORD_COL - EXTEND_START] == scanord)
                                            )
                                if condition[0].size != 0:
                                    break

                            # if particle is not in the parfile
                            if condition[0].size == 0:
                                continue

                            particle_data = self.extended.values[condition, :][0, 0, :]
                            ptl_condition = np.where(
                                                (self.refinement.values[:, FILM_COL] == film_index) & \
                                                (self.extended.values[:, PTLIND_COL - EXTEND_START] == particle_index) & \
                                                (np.abs(self.extended.values[:, TILTAN_COL - EXTEND_START]) <= 20)
                                            )

                            particle_score = np.mean(self.refinement.values[ptl_condition, :][:, :, 14])
                            if np.isnan(particle_score):
                                particle_score = 0
                            """
                            # matrix = particle_data[MATRIX0_COL - EXTEND_START : MATRIX15_COL - EXTEND_START + 1]


                            particle_score = particle_obj.score
                            # normX, normY, normZ = particle_data[NOMRX_COL - EXTEND_START : NORMZ_COL - EXTEND_START + 1]
                            rot, tilt, psi, dx, dy, dz = cistem2_alignment2Relion(ppsi, ptheta, pphi, pshiftx, pshifty, pshiftz)

                            # CenteredCoordinate is the unbaked 3D position (CTF geometry).
                            # cistem2 returns -Particle.shift; Relion OriginAngst is the
                            # opposite sign (image residual). Native 2D stacks are integer
                            # crops, so writing OriginAngst here is not a double-shift.
                            relion_x, relion_y, relion_z = _relion5_centered_coords_angst(
                                relion_x,
                                relion_y,
                                relion_z,
                                full_tomo_x,
                                full_tomo_y,
                                full_thickness,
                                pixel_size,
                            )
                            dx, dy, dz = _relion5_origin_angst_from_cistem(dx, dy, dz)
                            
                            # keep track of visible projection indexes
                            tomo_visible_frames = np.zeros(num_tilts,dtype='int')
                            
                            # find indexes of all particle projections and get their occupancy
                            current_particle_index = self.refinement["PIND"].to_numpy() == particle_index
                            condition = np.where( np.logical_and(current_film_index, current_particle_index) )

                            # Set available projection indexes to 1, in the frame
                            # order of the aligned tilt-series (IMIND) rather than
                            # the acquisition order (TIND). The tilt rows of
                            # tomograms.star are written in stack order and the 2D
                            # stack crops frame IMIND, so a TIND mask would make
                            # Relion pair each image with the wrong tilt: on a
                            # dose-symmetric series the two orders differ, and the
                            # nysbc tilt series were offset by four slices, i.e.
                            # about 12 degrees on every image.
                            non_zero_indexes = self.refinement["IMIND"].to_numpy()[condition[0]].astype('int')
                            tomo_visible_frames[ non_zero_indexes ] = 1
                            tomo_visible_frames_indexes = np.where( tomo_visible_frames != 0 )[0]
                            tomo_visible_frames_string = f"[{','.join(tomo_visible_frames.astype('str').tolist())}]"

                            if np.count_nonzero(condition) > 0:
                                n_vis = len(tomo_visible_frames_indexes)
                                start = particle_counter
                                end = particle_counter + n_vis - 1
                                if combined_nz is not None and end > combined_nz:
                                    logger.warning(
                                        "Skipping %s particle %s: sections %s-%s exceed series stack z=%s",
                                        micrograph,
                                        int(particle_index + 1),
                                        start,
                                        end,
                                        combined_nz,
                                    )
                                elif not os.path.exists(combined_stack):
                                    logger.warning(
                                        "No series stack %s; skipping Relion particle %s/%s",
                                        combined_stack,
                                        micrograph,
                                        int(particle_index + 1),
                                    )
                                else:
                                    # Section range: first section @ series stack, length = visible frames.
                                    # relion5.materialize_relion5_particle_stacks splits it for relion_refine.
                                    image_name = f"{start:06d}@stacks/{micrograph}_stack.mrcs"
                                    particle = list(map(str, [micrograph, counter, relion_x, relion_y, relion_z, f"{dx:.3f}", f"{dy:.3f}", f"{dz:.3f}", f"{rot:.2f}", f"{tilt:.2f}", f"{psi:.2f}", micrograph+f"/{int(particle_index+1)}", optics_group, image_name, tomo_visible_frames_string] ))
                                    header += "\t".join(particle) + "\n"
                                    counter += 1
                                    class_num *= -1
                                    random_subset = 1 if random_subset == 2 else 2
                                particle_counter += n_vis

                        pbar.update(1)
                    optics_group += 1

            with open(particle_file, "w") as f:
                f.write(header)
            logger.info(f"Particle metadata exported to {particle_file}")

            # Parallel per-series extract jobs must not race on this shared file.
            if write_optimisation_set:
                with open(os.path.join( os.path.abspath(output_path),"relion","matching_optimisation_set.star"),'w') as f:
                    f.write(f"""
data_

_rlnTomoParticlesFile   {dataset}_particles.star
_rlnTomoTomogramsFile   {dataset}_tomograms.star
"""
                            )

            ###### end of coord.star #######


    def weak_meta2Star(self, imagelist, filename, input_dir, coords=True, version="30001"):
        """
        From metadata to star file for relion import
        """
        # refinement star
        version = "# version " + version + "\n"
        current_dir = os.getcwd()

        if "spr" in self.mode:

            # update micrograph names to film column
            image_name = []
            coord = []
            ctf = []
            # newfilm = self.refinement["FILM"].copy()
            relion_image_path = "Micrographs/"

            # Replace a directory symlink so per-file writes cannot clobber an
            # upstream block's mrc/ folder (Class2D used to do exactly that).
            ensure_real_directory("relion/Micrographs")

            # relion_films = [relion_image_path + x + ".mrc" for x in imagelist]

            data_parent = None
            if getattr(self, "parameters", None):
                data_parent = self.parameters.get("data_parent")

            for id, imagename in enumerate(imagelist):

                # link averages to Micrographs
                target = f"{current_dir}/relion/Micrographs/{imagename}.mrc"
                if os.path.lexists(target):
                    try:
                        os.remove(target)
                    except OSError:
                        pass
                src = Path(input_dir) / "mrc" / f"{imagename}.mrc"
                if not src.exists():
                    found = project_params.find_in_data_ancestors(
                        data_parent, "mrc", f"{imagename}.mrc"
                    )
                    if found:
                        src = Path(found)
                try:
                    if src.exists():
                        symlink_relative(str(src.resolve()), target)
                except OSError:
                    pass

                ctfmeta = self.data[imagename]["ctf"]
                ctf_row = ctfmeta.T
                ctf_mic = ctf_row[["DF1", "DF2", "ANGAST", "ccc", "cccc"]]
                # extract box coordinates, shift from left corner to center
                if coords:
                    if "box" in self.data[imagename].keys():
                        boxx = self.data[imagename]["box"].astype(int)
                        boxx["x"] = boxx["x"] + boxx["Xsize"]/2
                        boxx["y"] = boxx["y"] + boxx["Ysize"]/2
                        coord.append(boxx.loc[(boxx["inside"] >= 1) & (boxx["selection"] >= 0), "x" : "y"])

                        # repeat the ctf information to match particles rows
                        repeat = len(coord[-1])
                        ctf_per_image = pd.concat([ctf_mic] * repeat, ignore_index=True)

                        # repeat image names
                        film = [relion_image_path + imagename + ".mrc"] * repeat
                        relion_films = pd.DataFrame({"FILM": film})
                    else:
                        continue
                else:
                    # coord = pd.DataFrame({"COORDX":[0], "COORDY":[0]})
                    ctf_per_image = ctf_mic
                    relion_films = pd.DataFrame({"FILM": [relion_image_path + imagename + ".mrc"]})

                ctf.append(ctf_per_image)
                image_name.append(relion_films)

            self.refinement["IMAGE_IS_ACTIVE"] = pd.concat(image_name, axis=0, ignore_index=True)
            self.refinement[["DF1", "DF2", "ANGAST", "CTF_MERIT", "CTF_MAX_RESOLUTION"]] = pd.concat(ctf, axis=0, ignore_index=True)

            if coords:
                self.refinement[["ORIGINAL_X_POSITION", "ORIGINAL_Y_POSITION"]] = pd.concat(coord, axis=0, ignore_index=True)

            optics_header = """

data_optics

loop_ 
_rlnOpticsGroup #1 
_rlnOpticsGroupName #2 
_rlnAmplitudeContrast #3 
_rlnSphericalAberration #4 
_rlnVoltage #5 
_rlnImagePixelSize #6 
_rlnMicrographOriginalPixelSize #7 
_rlnImageSize #8
"""
            if coords:
                data_particles_header = """
data_particles

loop_ 
_rlnImageName #1 
_rlnMicrographName #2 
_rlnCoordinateX #3 
_rlnCoordinateY #4 
_rlnDefocusU #5
_rlnDefocusV #6 
_rlnDefocusAngle #7 
_rlnCtfFigureOfMerit #8 
_rlnCtfMaxResolution #9
_rlnPhaseShift #10
_rlnOpticsGroup #11
_rlnGroupNumber #12 
_rlnRandomSubset #13 """
            else:
                data_particles_header = """
data_particles

loop_ 
_rlnMicrographName #1
_rlnDefocusU #2
_rlnDefocusV #3 
_rlnDefocusAngle #4 
_rlnCtfFigureOfMerit #5 
_rlnCtfMaxResolution #6 """

            ac = self.scope_data["AC"].values[0]
            cs = self.scope_data["CS"].values[0]
            voltage = self.scope_data["voltage"].values[0]
            ptl_pxl = self.ptl_global["ptl_pixel_size"].values[0]

            # get values and write refine star
            optics_group = 1
            optics_groupname = "opticsGroup" + str(optics_group)
            image_original_pxl = self.micrograph_global["image_pixel_size"].values[0]

            data_optics = version  +  optics_header 
            data_optics_value = f"\n{optics_group}  {optics_groupname}  {ac}    {cs}    {voltage}   {ptl_pxl}   {image_original_pxl}    64 \n\n"
            data_optics_str = data_optics + data_optics_value

            # shifts = - (self.refinement[["SHX", "SHY"]].astype(int))

            CTFs = self.refinement[["DF1", "DF2", "ANGAST", "CTF_MERIT", "CTF_MAX_RESOLUTION"]]
            if coords: 
                micrograph_coord = self.refinement[["IMAGE_IS_ACTIVE", "ORIGINAL_X_POSITION", "ORIGINAL_Y_POSITION"]]
                total_ptl = micrograph_coord.shape[0]
                length = len(str(total_ptl))
                ptl_name = pd.DataFrame([f"{i:0{length}d}@stack.mrcs" for i in range(1, total_ptl + 1)], columns=["PTL_NAME"])
                phase_op_group = pd.DataFrame(
                    {
                        "PHASE": np.array([0] * total_ptl),
                        "OPTGROUP": np.array([1] * total_ptl),
                        "GROUPNUM": np.array([1] * total_ptl),
                    }
                )
                randomsubset = pd.DataFrame(np.random.randint(1, high=3, size=total_ptl, dtype=int), columns=["RAND_SUBSET"])
                columns = [ptl_name, micrograph_coord, CTFs, phase_op_group, randomsubset]
            else:
                micrograph_coord = self.refinement[["IMAGE_IS_ACTIVE"]]

                columns = [micrograph_coord, CTFs]

            star_columns = pd.concat(columns, axis=1)

            star_header = data_optics_str + version + data_particles_header

            npvalue = star_columns.to_numpy(dtype=str, copy=True)
            np.savetxt(filename, npvalue, fmt='%s', header=star_header, delimiter="\t", comments='')
            logger.info(f"Metadata exported to {filename}")

        else:
            # run tomo export
            # tomo conversion
            tomo_data_header = """
# version 30001

data_global

loop_ 
_rlnTomoName #1 
_rlnTomoTiltSeriesName #2 
_rlnTomoFrameCount #3 
_rlnTomoSizeX #4 
_rlnTomoSizeY #5 
_rlnTomoSizeZ #6 
_rlnTomoHand #7 
_rlnOpticsGroupName #8 
_rlnTomoTiltSeriesPixelSize #9 
_rlnVoltage #10 
_rlnSphericalAberration #11 
_rlnAmplitudeContrast #12 
_rlnTomoImportFractionalDose #13 
"""
        
            # tomo tilt would be one block for each tilt series
            # tomo tilt data: data_{tilt_name}
            tomo_tilt_header = """
# version 30001

data_%s

loop_ 
_rlnTomoProjX #1 
_rlnTomoProjY #2 
_rlnTomoProjZ #3 
_rlnTomoProjW #4 
_rlnDefocusU #5 
_rlnDefocusV #6 
_rlnDefocusAngle #7 
_rlnCtfScalefactor #8 
_rlnMicrographPreExposure #9 
"""
            # subtomograms refinement star
            optics_header = """
# version 30001

data_optics

loop_ 
_rlnOpticsGroup #1 
_rlnOpticsGroupName #2 
_rlnSphericalAberration #3 
_rlnVoltage #4 
_rlnTomoTiltSeriesPixelSize #5 
_rlnCtfDataAreCtfPremultiplied #6 
_rlnImageDimensionality #7 
_rlnTomoSubtomogramBinning #8 
_rlnImagePixelSize #9 
_rlnImageSize #10
        """
            data_particles_header = """
# version 30001

data_particles

loop_ 
_rlnTomoName #1 
_rlnTomoParticleId #2 
_rlnTomoManifoldIndex #3 
_rlnCoordinateX #4 
_rlnCoordinateY #5 
_rlnCoordinateZ #6 
_rlnOriginXAngst #7 
_rlnOriginYAngst #8 
_rlnOriginZAngst #9 
_rlnAngleRot #10 
_rlnAngleTilt #11 
_rlnAnglePsi #12 
_rlnClassNumber #13 
_rlnRandomSubset #14 
_rlnTomoParticleName #15 
_rlnOpticsGroup #16 
_rlnImageName #17 
_rlnCtfImage #18 
_rlnGroupNumber #19 
_rlnNormCorrection #20 
_rlnLogLikeliContribution #21 
_rlnMaxValueProbDistribution #22 
_rlnNrOfSignificantSamples #23
        """
            particles_header = """
# version 30001 by xpytools

data_particles

loop_
_rlnTomoName #1
_rlnTomoParticleId #2
_rlnTomoManifoldIndex #3
_rlnCoordinateX #4
_rlnCoordinateY #5
_rlnCoordinateZ #6
_rlnOriginXAngst #7
_rlnOriginYAngst #8
_rlnOriginZAngst #9
_rlnAngleRot #10
_rlnAngleTilt #11
_rlnAnglePsi #12
_rlnClassNumber #13
_rlnRandomSubset #14
"""

            # global parameters
            pixel_size = self.scope_data["pixel_size"].values[0]
            voltage = self.scope_data["voltage"].values[0]
            cs = self.scope_data["CS"].values[0]
            ac = self.scope_data["AC"].values[0]
            dose_rate = self.scope_data["dose_rate"].values[0]

            dataset, format = os.path.splitext(Path(filename).name)
            tomogram_file = os.path.join( os.getcwd(), 'relion', f"{dataset}_tomograms{format}" )
            particle_file = os.path.join( os.getcwd(), 'relion', f"{dataset}_particles{format}" )

            # 2 star files are required: 
            # tomogram.star (for ImportTomo), coord.star (for ImportParticle)

            #################
            # tomogram.star #
            #################

            header = tomo_data_header
            body = ""

            logger.info(f"Exporting metadata for {len(self.data)} tomograms")
            with tqdm(desc="Progress", total=len(self.data), file=TQDMLogger()) as pbar:
                for micrograph in self.data.keys():
                    film_index = imagelist.index(micrograph)
                    data = self.data[micrograph]

                    # link tilt-series .mrc to relion folder if needed
                    if not os.path.exists(os.path.join("relion", "Movies")):
                        os.mkdir(os.path.join("relion", "Movies"))
                    if not os.path.exists(os.path.join("relion", "Movies", f"{micrograph}.mrc")):
                        symlink_relative(os.path.join(input_dir, "mrc", f"{micrograph}.mrc"), os.path.join("relion", "Movies", f"{micrograph}.mrc"))

                    # raw image size
                    num_tilts = data["image"].values[0][-1]
                    x = data["image"].values[0][0]
                    y = data["image"].values[0][1]

                    tomo_x = data["tomo"].values[0][0]
                    tomo_y = data["tomo"].values[0][1]
                    # tomo_z = data["tomo"].values[0][2]

                    # square, binning = getTomoBinFactor(x, y, bin_tomo_x=tomo_x)
                    binning = self.tomo_rec.loc["tomogram", "tomo_rec_binning"]
                    full_tomo_x = tomo_x * binning
                    full_tomo_y = tomo_y * binning
                    z = self.tomo_rec.loc["tomogram", "tomo_rec_thickness"]

                    # not sure what they are
                    hand = -1.0 if not self.micrograph_global["ctf_hand"].values[0] else 1.0
                    optic_group_name = "opticsGroup1"

                    micrograph_optics = list(map(str, [micrograph, f"Movies/{micrograph}.mrc", num_tilts, full_tomo_x, full_tomo_y, z, hand, optic_group_name, pixel_size, voltage, cs, ac, dose_rate]))
                    header += "\t".join(micrograph_optics)
                    header += "\n"

                    body += "\n\n"
                    body += tomo_tilt_header % (micrograph)
                    for tilt in range(num_tilts):

                        tilt_angle = data["tlt"].values[tilt][0]
                        xf = data["ali"].values[tilt]

                        df1 = data["ctf"].values[tilt][1]
                        df2 = data["ctf"].values[tilt][2]
                        astang = data["ctf"].values[tilt][3]
                        scanord = data["order"].values[tilt][0]
                        exposure = scanord * dose_rate

                        # add csp tilt parameters to xf
                        dx_tilt = dy_tilt = 0.0

                        xf[4] -= dx_tilt / pixel_size
                        xf[5] -= dy_tilt / pixel_size

                        matrix = getRelionMatrix(tilt_angle, xf, z, [x, y], full_tomo_x, full_tomo_y)
                        for r in range(matrix.shape[0]):
                            body += f"[{matrix[r,0]:.10f},{matrix[r,1]:.10f},{matrix[r,2]:.10f},{matrix[r,3]:.10f}] "


                        ctf_scale = _relion_ctf_scalefactor(tilt_angle)
                        micrograph_tilt = list(map(str, [df1, df2, astang, ctf_scale, exposure]))
                        body += "\t".join(micrograph_tilt) + "\n"

                    pbar.update(1)

            header += body
            with open(tomogram_file, "w") as f:
                f.write(header)
            logger.info(f"Tomogram metadata exported to {tomogram_file}")

            ###### end of tomogram.star #######

            if coords:
                #################
                #   coord.star  #
                #################
                header = particles_header

                counter = 1
                manifold = 1 
                class_num = 1
                random_subset = 2

                logger.info(f"Exporting particle metadata from {len(self.data)} tomograms")
                with tqdm(desc="Progress", total=len(self.data), file=TQDMLogger()) as pbar:
                    for micrograph in self.data.keys():
                        film_index = imagelist.index(micrograph)
                        data = self.data[micrograph]
                        x = data["image"].values[0][0]
                        y = data["image"].values[0][1]
                        tomo_x = data["tomo"].values[0][0]
                        tomo_y = data["tomo"].values[0][1]
                        tomo_z = data["tomo"].values[0][2]

                        binning = self.tomo_rec.loc["tomogram", "tomo_rec_binning"]
                        full_tomo_x = tomo_x * binning
                        full_tomo_y = tomo_y * binning
                        full_thickness = self.tomo_rec.loc["tomogram", "tomo_rec_thickness"]

                        coordinates = data["box"].values
                        for particle_index, coord in enumerate(coordinates):
                            x, y, z = coord[:3]
                            relion_x, relion_y, relion_z = spk2Relion(x, y, z, binning, full_tomo_x, full_tomo_y, thickness=full_thickness, tomo_x_bin=tomo_x, tomo_y_bin=tomo_y, tomo_z_bin=tomo_z)

                            # there is no alignment info here, only particle coordinates
                            particle = list(map(str, [micrograph, counter, manifold, relion_x, relion_y, relion_z, f"{0:.3f}", f"{0:.3f}", f"{0:.3f}", f"{0:.2f}", f"{tilt:.2f}", f"{0:.2f}", class_num, random_subset]))
                            header += "\t".join(particle) + "\n"

                            counter += 1
                            class_num *= -1
                            random_subset = 1 if random_subset == 2 else 2
                        pbar.update(1)

                with open(particle_file, "w") as f:
                    f.write(header)
                logger.info(f"Particle metadata exported to {particle_file}")

                ###### end of coord.star #######


    def SpaStar2meta(self, refinestar, motionstar, rln_path="relion", linkavg=True, parameters=None):
        """
        Extract metadata from RELION SPA star files
        """
        from_motion = os.path.isfile(motionstar)
        if from_motion:
            motion_corr = parse_star_tables(motionstar)

            self.scope_data.at[0, "pixel_size"] = motion_corr[Relion.OPTICDATA][Relion.MICROGRAPHORIGINALPIXELSIZE].values[0]
            self.scope_data["voltage"] = motion_corr[Relion.OPTICDATA][Relion.VOLTAGE].values[0]
            self.scope_data["AC"] = motion_corr[Relion.OPTICDATA][Relion.AC].values[0]
            self.scope_data["CS"] = motion_corr[Relion.OPTICDATA][Relion.CS].values[0]
            self.micrograph_global.at[0, "image_pixel_size"] =  motion_corr[Relion.OPTICDATA][Relion.MICROGRAPHPIXELSIZE].values[0]

        refinement_meta = parse_star_tables(refinestar)

        # get drifts from motion correction star
        assert Relion.PARTICLEDATA in refinement_meta.keys(), "No particle information from star file"
        self.refinement=refinement_meta[Relion.PARTICLEDATA]
        self.mode="spr"
        refinement_opt = refinement_meta[Relion.OPTICDATA]

        if Relion.MICROGRAPH_NAME in self.refinement.columns:
            rlnlist = self.refinement[Relion.MICROGRAPH_NAME].apply(os.path.basename).values
            imagelist = np.unique(rlnlist) # remove duplicates and keep the order
        # get alignment and ctf metadta from star
        if linkavg:
            relion_avgs = self.refinement[Relion.MICROGRAPH_NAME].values
            avgs_array = np.unique(relion_avgs)
            logger.info(f"Generating symbolic links to raw data for {len(avgs_array):,} micrographs")
            with tqdm(desc="Progress", total=len(avgs_array), file=TQDMLogger()) as pbar:
                for avg in avgs_array:
                    avg_src = os.path.join(rln_path, avg)
                    dst_name = os.path.join("mrc", os.path.basename(avg))
                    # update image size - from .mrc images
                    assert (os.path.exists(avg_src)), f"{avg_src} does not exist"
                    command = f"{get_imod_path()}/bin/header -size '{avg_src}'"
                    [output, error] = run_shell_command(command, log_level=logging.NOTSET)
                    x, y, z = list(map(int, output.split()))
                    arr = np.array([[x, y, z]])
                    imagekey = os.path.basename(avg).replace(".mrc", "")
                    if imagekey not in self.data:
                        self.data[imagekey] = {}
                    self.data[imagekey]["image"] = pd.DataFrame(arr, columns=FILES_TOMO["image"]["header"])
                    symlink_force(avg_src, dst_name)

                    pbar.update(1)

        if from_motion:

            logger.info(f"Importing CTF parameters and particle metadata from {len(imagelist):,} movies")
            with tqdm(desc="Progress", total=len(imagelist), file=TQDMLogger()) as pbar:
                for image in imagelist:
                    imagekey = image.replace(".mrc", "")
                    check_images = motion_corr[Relion.MICROGRAPHDATA][Relion.MICROGRAPH_META].str.contains(imagekey)
                    if check_images.any():
                        motionstar =  motion_corr[Relion.MICROGRAPHDATA][Relion.MICROGRAPH_META][check_images.values].values[0]
                        image_general, frame_motions =  Read_MotionCorr(os.path.join(rln_path, motionstar))

                        if image == imagelist[0]:
                            self.UpdateGeneral(image_general, fromstar=True)
                            self.UpdatePtlOptics(refinement_opt, fromstar=True)

                        self.UpdateDrift(imagekey, frame_motions, fromstar=True)

                        datablock = self.refinement.loc[self.refinement[Relion.MICROGRAPH_NAME].str.contains(image)]
                        ctfs = []
                        for ctfparameter in Relion.CTF_PARAMS:
                            if ctfparameter in datablock.columns:
                                ctfs.append(ctfparameter)
                        ctfmeta = datablock[ctfs]
                        self.UpdateCTF(imagekey, ctfmeta, fromstar=True)

                        coords = datablock[Relion.COORDS].to_numpy(dtype=float)

                        self.UpdateCoord(imagekey, coords, fromstar=True)
                    pbar.update(1)

        else:

            logger.info(f"Importing CTF parameters and particle metadata from {len(imagelist):,} micrographs")
            with tqdm(desc="Progress", total=len(imagelist), file=TQDMLogger()) as pbar:
                for image in imagelist:
                    imagekey = image.replace(".mrc", "")
                    datablock = self.refinement.loc[self.refinement[Relion.MICROGRAPH_NAME].str.contains(image)]
                    ctfs = []
                    for ctfparameter in Relion.CTF_PARAMS:
                        if ctfparameter in datablock.columns:
                            ctfs.append(ctfparameter)
                    ctfmeta = datablock[ctfs]
                    self.UpdateCTF(imagekey, ctfmeta, fromstar=True)

                    coords = datablock[Relion.COORDS].to_numpy(dtype=float)

                    self.UpdateCoord(imagekey, coords, fromstar=True)
                    frame_motions = np.array([[0, 0]])
                    self.UpdateDrift(imagekey, frame_motions, fromstar=True)

                    pbar.update(1)

        return list(self.data.keys()), parameters


    def TomoStar2meta(self, tomostar, refinestar, rln_path="relion/", parameters=None):
        """ Convert TOMO metadata from Relion to PYP 

            Required inputs (Relion): 
                - tomograms.star 
                - refinement.star (any star file from Refine3D)
                - *.tlt
                - *.xf
            Outputs (PYP):
                - Metadata in pickle 
                - refinement.txt (sub-volumne averaging) 

                NOTE: You'll need to run the first iteration of csp to obtain initial parfile 
                        csp -refine_iter 2 -refine_par=refinement.txt 

        Args:
            tomostar (Path): Path to tomograms.star
            refinestar (Path): Path to run_iter???_data.star
            rln_path (str, optional): Path to Relion project folder, used for searching all .tlt and .xf files. Defaults to "relion/".

        Returns:
            Dict: Metadata for all the tilt-series 
        """

        assert (os.path.exists(tomostar)), f"{tomostar} does not exist"
        assert (os.path.exists(refinestar)), f"{refinestar} does not exist"

        #################
        # tomogram.star #
        #################
        tomogram_star = parse_star_tables(tomostar)
        tomogram_star_keys = set(tomogram_star.keys()) - set("data_global")
        tomograms = {}
        logger.info(f"Generating symbolic links to raw data for {tomogram_star['data_global'].shape[0]:,} files")
        with tqdm(desc="Progress", total=tomogram_star["data_global"].shape[0], file=TQDMLogger()) as pbar:

            for index, row in tomogram_star["data_global"].iterrows():
                name = row[Relion.TOMONAME]
                path = row[Relion.TILTSERIESPATH]
                numTilt = row[Relion.TILT]
                x = row[Relion.TOMOX]
                y = row[Relion.TOMOY]
                z = row[Relion.TOMOZ]
                # store relion tomogram size x, y, z for further coordinate conversion
                tomograms[name] = [x, y, z, os.path.dirname(path)] 

                if name not in self.data:
                    self.data[name] = {} 

                # assume pixel size, cs, voltage etc. are the same 
                self.scope_data["voltage"] = row[Relion.VOLTAGE]
                self.scope_data["AC"] = row[Relion.AC]
                self.scope_data["CS"] = row[Relion.CS]
                self.scope_data["pixel_size"] = row[Relion.TOMOPIXELSIZE]
                self.scope_data["dose_rate"] = row[Relion.TOMODOSE]
                self.micrograph_global["ctf_hand"] = row[Relion.HAND]

                # update image size - from .mrc images
                assert (os.path.exists(Path(rln_path) / path)), f"{Path(rln_path) / path} does not exist"

                command = f"{get_imod_path()}/bin/header -size '{Path(rln_path) / path}'"
                [output, error] = run_shell_command(command, log_level=logging.NOTSET)
                x, y, z = list(map(int, output.split()))
                arr = np.array([[x, y, z]])
                self.data[name]["image"] = pd.DataFrame(arr, columns=FILES_TOMO["image"]["header"])
                symlink_force(f"{Path(rln_path) / path}", f"{Path('mrc') / f'{name}.mrc'}")

                pbar.update(1)

        logger.info(f"Importing tomography metadata from {len(self.data)} tilt-series")
        with tqdm(desc="Progress", total=len(self.data), file=TQDMLogger()) as pbar:
            for tomo in self.data.keys():

                tag = f"data_{tomo}"
                assert (tag in tomogram_star_keys), f"{tomo} not in star file"

                movie_dir = tomograms[tomo][3]

                # tilt - from .tlt file
                tlt_file = Path(rln_path) / movie_dir / f"{tomo}.tlt"
                assert (os.path.exists(tlt_file)), f"{tomo}.tlt not found. Please put it in {Path(rln_path) / movie_dir}"
                tlt = np.loadtxt(tlt_file, ndmin=1, comments=HEADERS, dtype=float)
                df = pd.DataFrame(np.reshape(tlt, (tlt.shape[0], 1)), index=FILES_TOMO["tlt"]["index"], columns=FILES_TOMO["tlt"]["header"])
                self.data[tomo]["tlt"] = df

                # ali - from .xf file
                xf_file = Path(rln_path) / movie_dir / f"{tomo}.xf"
                assert (os.path.exists(xf_file)), f"{tomo}.xf not found. Please put it in {Path(rln_path) / movie_dir}"
                ali = np.loadtxt(xf_file, ndmin=2, comments=HEADERS, dtype=float)
                df = pd.DataFrame(ali, index=FILES_TOMO["ali"]["index"], columns=FILES_TOMO["ali"]["header"])
                self.data[tomo]["ali"] = df

                # get shift info from IMOD tilt.com script for tomogram reconstruction 
                imod_tilt_file = Path(rln_path) / movie_dir / f"{tomo}.com"
                if os.path.exists(imod_tilt_file):
                    with open(imod_tilt_file) as f:
                        try:
                            tomogram_shifts = [line for line in f.read().split("\n") if "SHIFT" in line][0]
                            shiftx, shiftz = tomogram_shifts.split()[1:]
                            tomograms[tomo].append([float(shiftx), float(shiftz)]) 
                        except:
                            logger.warning(f"SHIFT not found in {tomo}.com. Assume no shifts applied to tomogram in RELION")
                            tomograms[tomo].append([0.0, 0.0])
                else:
                    tomograms[tomo].append([0.0, 0.0]) 
                    logger.warning(f"{tomo}.com not found. We'll assume you do NOT shift your tomogram in RELION")

                # ctf - from tomograms.star
                df1 = tomogram_star[tag][Relion.DEFOCUSU].to_numpy()
                df2 = tomogram_star[tag][Relion.DEFOCUSV].to_numpy()
                astang = tomogram_star[tag][Relion.DEFOCUSANGLE].to_numpy()
                cc = np.copy(astang)
                est_res = np.copy(astang)
                cc.fill(0.1)       # make up some values
                est_res.fill(5.0)  # make up some values

                # order - derived from dose fraction in tomograms.star
                exposures = tomogram_star[tag][Relion.MICROGRAPHPREEXPOSURE].to_numpy()
                scanord = exposures / self.scope_data["dose_rate"].values[0]

                # update dictionary using DataFrame
                ctf = np.row_stack((tlt, df1, df2, astang, cc, est_res)).T
                self.data[tomo]["ctf"] = pd.DataFrame(ctf, index=FILES_TOMO["ctf"]["index"], columns=FILES_TOMO["ctf"]["header"])
                self.data[tomo]["order"] = pd.DataFrame(scanord, index=FILES_TOMO["order"]["index"], columns=FILES_TOMO["order"]["header"])

                tomo_size = np.array([[512,512,256]]) # asign default values, change during pyp processing if needed
                self.data[tomo]["tomo"] = pd.DataFrame(tomo_size, index=FILES_TOMO["tomo"]["index"], columns=FILES_TOMO["tomo"]["header"])
                self.data[tomo]["box"] = []

                pbar.update(1)

        ##################
        # particles.star #
        ##################
        particle_star = parse_star_tables(refinestar)

        counter = 1
        tomo_spike_counter = {}
        refinement_header = """number  lwedge  uwedge  posX    posY    posZ    geomX   geomY   geomZ   normalX normalY normalZ matrix[0]       matrix[1]       matrix[2]        matrix[3]       matrix[4]       matrix[5]       matrix[6]       matrix[7]       matrix[8]       matrix[9]       matrix[10]       matrix[11]      matrix[12]      matrix[13]      matrix[14]      matrix[15]      magnification[0]       magnification[1]      magnification[2]        cutOffset       filename\n"""
        refinement = ["" for _ in range(len(particle_star["data_particles"].index))]

        logger.info(f"Importing particle metadata from {particle_star['data_particles'].shape[0]:,} particle projections")
        with tqdm(desc="Progress", total=particle_star["data_particles"].shape[0], file=TQDMLogger()) as pbar:
            for index, row in particle_star["data_particles"].iterrows():
                name = row[Relion.TOMONAME]
                x, y = self.data[name]["image"].at[0, "x"], self.data[name]["image"].at[0, "y"]
                square, binning = getTomoBinFactor(x, y)

                # unbinned particle coordinates
                coord_x, coord_y, coord_z = row[Relion.COORDX], row[Relion.COORDY], row[Relion.COORDZ]
                dx, dy, dz = row[Relion.ORIGINXANGST], row[Relion.ORIGINYANGST], row[Relion.ORIGINZANGST]
                rot, tilt, psi = row[Relion.ANGLEROT], row[Relion.ANGLETILT], row[Relion.ANGLEPSI]

                coord_x -= dx / self.scope_data["pixel_size"].values[0]
                coord_y -= dy / self.scope_data["pixel_size"].values[0]
                coord_z -= dz / self.scope_data["pixel_size"].values[0]

                if name not in tomo_spike_counter:
                    tomo_spike_counter[name] = 0

                # convert relion coordinate to PYP (.spk)
                coord_x, coord_y, coord_z = relion2Spk(coord_x, coord_y, coord_z, binning, tomograms[name][0], tomograms[name][1], tomograms[name][2], shiftx=tomograms[name][-1][0], shiftz=tomograms[name][-1][-1])
                self.data[name]["box"].append([coord_x, coord_y, coord_z])

                # translate right-handed ZYZ to left-handed ZXZ
                # first compile left-handedness matrix 
                mrot = vtk.rotation_matrix(np.radians(-rot), [0, 0, 1])
                mtilt = vtk.rotation_matrix(np.radians(-tilt), [0, 1, 0])
                mpsi = vtk.rotation_matrix(np.radians(-psi), [0, 0, 1])
                zyz = np.dot(mpsi, np.dot(mtilt, mrot))
                zxz = eulerZYZtoZXZ(zyz)

                # compile refinement.txt
                refinement[counter-1] = getTomoRefinement(name, zxz, self.data[name]["tlt"].values, tomo_spike_counter[name], counter)

                # increment global counter and local spike counter
                counter += 1
                tomo_spike_counter[name] += 1

                pbar.update(1)

        # wrap box coordinate in DataFrame
        logger.info(f"Converting particle metadata from {len(self.data.keys())} tilt-series")
        with tqdm(desc="Progress", total=len(self.data.keys()), file=TQDMLogger()) as pbar:
            for tomo in self.data.keys():
                arr = np.asarray(self.data[tomo]["box"])
                if arr.size == 0:
                    arr = np.empty((0, len(FILES_TOMO["box"]["header"])), dtype=float)
                # add dummy radius column, if needed
                if arr.shape[1] == 3:
                    arr = np.hstack([arr, np.ones([arr.shape[0],1])])
                self.data[tomo]["box"] = pd.DataFrame(arr, index=FILES_TOMO["box"]["index"], columns=FILES_TOMO["box"]["header"])

                pbar.update(1)

        # save volumes file to frealign/ folder
        volumes_file = os.path.join( os.getcwd(), 'frealign', parameters["data_set"] + '_from_star_volumes.txt' )
        with open(volumes_file, "w") as f:
            f.write(refinement_header)
            f.write("\n".join(refinement))
        logger.info(f"Saved particle alignments to {volumes_file}")

        return list(self.data.keys()), parameters


    def TomoStar2metaV5(self, tomo_star_file, tilt_series_star_file, refine_star_file, motion_star_file=None, rln_path="relion/", parameters=None):
        """ Convert TOMO metadata from Relion v5 to PYP 

            Required inputs (from Relion): 
                - tomograms.star 
                - aligned_tilt_series.star 
                - refinement.star (any star file from Refine3D)
                - corrected_tilt_series.star (if using movie frames)
                - *.xf
            Outputs (PYP):
                - Metadata in pickle format 
                - refinements.txt (for sub-volumne averaging)

                NOTE: You'll need to run the first iteration of csp to obtain initial parfile 
                        csp -refine_iter 2 -refine_par=refinement.txt 

        Args:
            tomo_star_file (Path): Path to tomograms.star
            tilt_series_star_file (Path): Path to aligned_tilt-series.star
            refine_star_file (Path): Path to run_iter???_data.star
            motion_star_file (Path): Path to corrected_tilt_series.star
            rln_path (str, optional): Path to Relion project folder, used for searching all .tlt and .xf files. Defaults to "relion/".

        Returns:
            Dict: Metadata for all the tilt-series 
        """

        # make sure we have access to all the necessary files
        assert (os.path.exists(tomo_star_file)), f"{tomo_star_file} does not exist"
        assert (os.path.exists(refine_star_file)), f"{tilt_series_star_file} does not exist"
        assert (os.path.exists(refine_star_file)), f"{refine_star_file} does not exist"

        ##############################################
        # aligned_tilt_series.star and tomogram.star #
        ##############################################

        tilt_series_star = parse_star_tables(tilt_series_star_file)
        tomogram_star = parse_star_tables(tomo_star_file)
        tomograms = {}

        logger.info(f"Parse metadata and generate symlinks to raw tilt-series for {tomogram_star['data_global'].shape[0]:,} files")
        with tqdm(desc="Progress", total=tomogram_star["data_global"].shape[0], file=TQDMLogger()) as pbar:

            initialization_done = False
            
            # keep track of included tilts in case some where excluded during tilt-series alignment
            included_tilts = {}

            for (index, tilt_series_row), (_, tomogram_row) in zip( tilt_series_star["data_global"].iterrows(), tomogram_star["data_global"].iterrows() ):
 
                name = tilt_series_row[Relion.TOMONAME]
                tag = f"data_{name}"
 
                # we only need to parse global parameters once
                if not initialization_done:

                    # get voltage, wgh, and cs
                    parameters["scope_voltage"] = self.scope_data["voltage"] = tomogram_row[Relion.VOLTAGE]
                    parameters["scope_wgh"] = self.scope_data["AC"] = tomogram_row[Relion.AC]
                    parameters["scope_cs"] =self.scope_data["CS"] = tomogram_row[Relion.CS]

                    # if using movie frames, make sure they have the same dimensions as the tilt-series
                    if motion_star_file != None:
                        if (tomogram_row[Relion.MICROGRAPHORIGINALPIXELSIZE] != tomogram_row[Relion.TOMOTILTSERIESPIXELSIZE]):
                            logger.warning(f"# Movie frames and tilt-series should have the same pixel size: {tomogram_row[Relion.MICROGRAPHORIGINALPIXELSIZE]} != {tomogram_row[Relion.TOMOTILTSERIESPIXELSIZE]}. Before running refinement, please generate tilt-series with the same pixel size as the movie frames #")
                        # get raw data pixel size
                        parameters["scope_pixel"] = self.scope_data["pixel_size"] = tomogram_row[Relion.MICROGRAPHORIGINALPIXELSIZE]
                    else:
                        parameters["scope_pixel"] = self.scope_data["pixel_size"] = tomogram_row[Relion.TOMOTILTSERIESPIXELSIZE]
                    
                    # get tilt-series pixel size
                    tilt_series_pixel_size = float(tomogram_row[Relion.TOMOTILTSERIESPIXELSIZE])
                    
                    # if they differ, apply data_bin factor
                    if tilt_series_pixel_size > parameters["scope_pixel"]:
                        parameters["data_bin"] = int(tilt_series_pixel_size / parameters["scope_pixel"])
                    else:
                        parameters["data_bin"] = 1
                    
                    # Get tomogram dimensions and binning from tomograms.star
                    unbinned_tomogram_size = np.array([tomogram_row[Relion.TOMOX], tomogram_row[Relion.TOMOY], tomogram_row[Relion.TOMOZ]]) * parameters["data_bin"]
                    tomogram_binning = tomogram_row[Relion.TOMOTOMOGRAMBINNING] * parameters["data_bin"]

                    # make sure binning is an even integer as required by pyp and adjust tomogram dimensions accordingly
                    if tomogram_binning % 2:
                        integer_even_binning = round(tomogram_binning-tomogram_binning%2+2)
                        factor = integer_even_binning / tomogram_binning
                        tomogram_binning = integer_even_binning
                        unbinned_tomogram_size = np.round(unbinned_tomogram_size*factor)

                    # save values to pyp parameters
                    parameters["tomo_rec_binning"] = round(tomogram_binning)
                    parameters["tomo_rec_thickness"] = int(unbinned_tomogram_size[2])
                    binned_tomogram_size = np.round( np.array([[unbinned_tomogram_size[0],unbinned_tomogram_size[1],unbinned_tomogram_size[2]]]) / tomogram_binning )
                    binned_tomogram_size += binned_tomogram_size % 2
                    
                    # set handedness
                    self.micrograph_global.at[0,"ctf_hand"] = tomogram_row[Relion.HAND]             
                    parameters["csp_ctf_handedness"] = True if self.micrograph_global["ctf_hand"].values[0] == -1.0 else False

                    initialization_done = True

                if name not in self.data:
                    self.data[name] = {} 

                # save *binned* tomogram dimensions
                self.data[name]["tomo"] = pd.DataFrame( binned_tomogram_size.astype('int'), index=FILES_TOMO["tomo"]["index"], columns=FILES_TOMO["tomo"]["header"])
                
                # star file for this tilt-series, e.g.: AlignTiltSeries/job005/tilt_series/TS_01.star
                tilt_series_star_file = Path(rln_path) / tilt_series_row[Relion.TOMOTILTSERIESSTARFILE]
                assert (os.path.exists(tilt_series_star_file)), f"{tilt_series_star_file} does not exist"                
                
                # store relion tomogram size x, y, z for further coordinate conversion
                tomograms[name] = [unbinned_tomogram_size[0], unbinned_tomogram_size[1], unbinned_tomogram_size[2], os.path.dirname(tilt_series_star_file)]
 
                # get image size from .mrc files
                file_path = os.path.join(Path(tilt_series_star_file).parents[1], "external", name, f"{name}.mrc")
                assert (os.path.exists(file_path)), f"{file_path} does not exist"
                from pyp.inout.image.core import get_image_dimensions
                x, y, z = get_image_dimensions(file_path)
                arr = np.array([[x, y, z]])
                self.data[name]["image"] = pd.DataFrame(arr, columns=FILES_TOMO["image"]["header"])
                
                tilt_series_star = parse_star_tables(tilt_series_star_file)
                
                # parse tilt-angles and tilt names
                tilt_angles = np.zeros([z])
                tilt_names = []
                for tilt_index, tilt_row in tilt_series_star[f"data_{name}"].iterrows():
                    tilt_angles[tilt_index] = tilt_row[Relion.TOMONOMINALSTAGETILTANGLE]
                    tilt_names.append(tilt_row[Relion.MICROGRAPHMOVIENAME])
                df = pd.DataFrame(np.reshape(tilt_angles, (tilt_angles.shape[0], 1)), index=FILES_TOMO["tlt"]["index"], columns=FILES_TOMO["tlt"]["header"])
                self.data[name]["tlt"] = df

                # ali - from IMOD's .xf file
                xf_file = os.path.join(Path(tilt_series_star_file).parents[1], "external", name, f"{name}.xf")
                assert (os.path.exists(xf_file)), f"{name}.xf not found"
                ali = np.loadtxt(xf_file, ndmin=2, comments=HEADERS, dtype=float)
                ali[:,-2:] *= parameters["data_bin"]
                df = pd.DataFrame(ali, index=FILES_TOMO["ali"]["index"], columns=FILES_TOMO["ali"]["header"])
                self.data[name]["ali"] = df

                # get CTF information from tomograms.star
                df1 = tilt_series_star[tag][Relion.DEFOCUSU].to_numpy()
                df2 = tilt_series_star[tag][Relion.DEFOCUSV].to_numpy()
                astang = tilt_series_star[tag][Relion.DEFOCUSANGLE].to_numpy()
                cc = np.copy(astang)
                est_res = np.copy(astang)
                cc.fill(0.1)       # make up some values
                est_res.fill(5.0)  # make up some values

                # order - derived from dose fraction in tomograms.star
                exposures = tilt_series_star[tag][Relion.MICROGRAPHPREEXPOSURE].to_numpy()
                scanord = exposures / self.scope_data["dose_rate"].values[0]

                # update dictionary using DataFrame
                ctf = np.row_stack((tilt_angles, df1, df2, astang, cc, est_res)).T
                self.data[name]["ctf"] = pd.DataFrame(ctf, index=FILES_TOMO["ctf"]["index"], columns=FILES_TOMO["ctf"]["header"])
                self.data[name]["order"] = pd.DataFrame(scanord, index=FILES_TOMO["order"]["index"], columns=FILES_TOMO["order"]["header"])

                self.data[name]["box"] = []

                # get shift info from IMOD tilt.com script for tomogram reconstruction, if needed
                imod_tilt_file = os.path.join(rln_path, Path(tilt_series_star_file).parents[1], "external", name, "tilt.com")

                if os.path.exists(imod_tilt_file):
                    with open(imod_tilt_file) as f:
                        try:
                            tomogram_shifts = [line for line in f.read().split("\n") if "SHIFT" in line][0]
                            shiftx, shiftz = tomogram_shifts.split()[1:]
                            tomograms[name].append([float(shiftx), float(shiftz)]) 
                        except:
                            logger.warning(f"SHIFT not found in {name}/tomo.com, assuming no shifts were applied for this tomogram")
                            tomograms[name].append([0.0, 0.0])
                else:
                    tomograms[name].append([0.0, 0.0]) 
                    logger.warning(f"{imod_tilt_file} not found, assuming no shifts were applied for this tomogram")

                # link tilt-series to mrc/ folder
                symlink_force(file_path, f"{Path('mrc') / f'{name}.mrc'}")

                # keep track of used tilts for later
                included_tilts[name] = tilt_names

                pbar.update(1)

        ##############################
        # corrected_tilt_series.star #
        ##############################
        if motion_star_file != None:
            assert (os.path.exists(motion_star_file)), f"{motion_star_file} does not exist"
            corrected_tilt_series_star = parse_star_tables(motion_star_file)
 
            tilt_angles = []
            
            logger.info(f"Parse frame data and generate symlinks to raw data for {corrected_tilt_series_star['data_global'].shape[0]:,} files")
            with tqdm(desc="Progress", total=corrected_tilt_series_star["data_global"].shape[0], file=TQDMLogger()) as pbar:
                for _, tilt_series_row in corrected_tilt_series_star["data_global"].iterrows():

                    tilt_series_name = tilt_series_row[Relion.TOMONAME]
                    
                    # star file for this tilt-series, e.g.: MotionCorr/job002/tilt_series/TS_01.star
                    tilt_series_star_file = Path(rln_path) / tilt_series_row[Relion.TOMOTILTSERIESSTARFILE]
                    assert (os.path.exists(tilt_series_star_file)), f"{tilt_series_star_file} does not exist"
                    
                    tilt_series_star = parse_star_tables(tilt_series_star_file)
                    
                    frame_names = []
                    tilt_index = 0
                    for _, tilt_row in tilt_series_star[f"data_{tilt_series_name}"].iterrows():
                        
                        # e.g., frames/TS_01_000_0.0.mrc
                        tilt_name = tilt_row[Relion.MICROGRAPHMOVIENAME]
                        
                        if tilt_name not in included_tilts[tilt_series_name]:
                            logger.warning(f"Skipping {tilt_name} that has no alignment information")
                            continue
                        
                        tilt_angle = tilt_row[Relion.TOMONOMINALSTAGETILTANGLE]
                        tilt_angles.append(tilt_angle)
                        
                        frame_names.append(Path(tilt_name).name)
                        
                        # e.g., MotionCorr/job002/frames/TS_43_000_0_0.star
                        tilt_star_file = Path(rln_path) / tilt_row[Relion.MICROGRAPH_META]                
                        assert (os.path.exists(tilt_star_file)), f"{tilt_star_file} does not exist"

                        tilt_star = parse_star_tables(tilt_star_file)
                        
                        self.scope_data["dose_rate"] = [parameters["scope_dose_rate"]]
                        
                        arr = np.empty((0,6))
                        for _, frame_row in tilt_star["data_global_shift"].iterrows():
                            ## TODO: Troubleshoot application of frame alignments, using no translations for now ##
                            new_arr = np.array( [ 1.0, 0.0, 0.0, 1.0, frame_row[Relion.MICROGRAPH_SHIFTX], frame_row[Relion.MICROGRAPH_SHIFTY] ] )
                            # overide with null translations
                            new_arr = np.array( [ 1.0, 0.0, 0.0, 1.0, 0.0, 0.0 ] )
                            new_arr[-2:] /= parameters["scope_pixel"]
                            arr = np.vstack([arr, new_arr])

                        # link raw movie frames to raw/ folder
                        symlink_force( os.path.join( rln_path, tilt_name ), Path('raw') / Path(tilt_name).name )

                        if "drift" not in self.data[tilt_series_name]:
                            self.data[tilt_series_name]["drift"] = {} 
                        self.data[tilt_series_name]["drift"][tilt_index] = pd.DataFrame(arr, index=FILES_TOMO["drift"]["index"], columns=FILES_TOMO["drift"]["header"])
                        
                        tilt_index += 1
                    
                    # populate frames metadata
                    self.data[tilt_series_name]["frames"] = [x for _, x in sorted(zip(tilt_angles, frame_names))]

                    # re-assign image dimensions based on values extracted from raw frames
                    from pyp.inout.image.core import get_image_dimensions
                    x, y, _ = get_image_dimensions(os.path.join(rln_path,tilt_name))
                    arr = np.array([[x, y, z]])
                    self.data[tilt_series_name]["image"] = pd.DataFrame(arr, columns=FILES_TOMO["image"]["header"])

                pbar.update(1)

        ##################
        # particles.star #
        ##################
        particle_star = parse_star_tables(refine_star_file)

        counter = 1
        tomo_spike_counter = {}
        refinement_header = """number  lwedge  uwedge  posX    posY    posZ    geomX   geomY   geomZ   normalX normalY normalZ matrix[0]       matrix[1]       matrix[2]        matrix[3]       matrix[4]       matrix[5]       matrix[6]       matrix[7]       matrix[8]       matrix[9]       matrix[10]       matrix[11]      matrix[12]      matrix[13]      matrix[14]      matrix[15]      magnification[0]       magnification[1]      magnification[2]        cutOffset       filename\n"""
        refinement = ["" for _ in range(len(particle_star["data_particles"].index))]

        # pixel size from tomograms
        binned_pixel_size = float(self.scope_data["pixel_size"].values[0]) * tomogram_binning
        
        logger.info(f"Importing particle metadata from {particle_star['data_particles'].shape[0]:,} particle projections")
        with tqdm(desc="Progress", total=particle_star["data_particles"].shape[0], file=TQDMLogger()) as pbar:
            name = None
            for _, row in particle_star["data_particles"].iterrows():
                name = row[Relion.TOMONAME]

                # Determine rotation matrix from normal orientations, if any
                rot, tilt, psi = row[Relion.TOMOSUBTOMOGRAMROT], row[Relion.TOMOSUBTOMOGRAMTILT], row[Relion.TOMOSUBTOMOGRAMPSI]
                
                # first compile left-handedness matrix
                mrot = vtk.rotation_matrix(np.radians(-rot), [0, 0, 1])
                mtilt = vtk.rotation_matrix(np.radians(-tilt), [0, 1, 0])
                mpsi = vtk.rotation_matrix(np.radians(-psi), [0, 0, 1])
                
                # translate right-handed ZYZ to left-handed ZXZ
                zyz = np.dot(mpsi, np.dot(mtilt, mrot))

                if True:
                    # straightforward approximation that doesn't use the ORIGIN and TOMOSUBTOMOGRAM orientation variables
                    shiftx = tomograms[name][-1][0]
                    shiftz = tomograms[name][-1][-1]
                    coord_x = binned_tomogram_size[0][0] / 2.0 + ( row[Relion.CENTEREDCOORDINATEXANGST] + shiftx ) / binned_pixel_size
                    coord_y = binned_tomogram_size[0][1] / 2.0 + row[Relion.CENTEREDCOORDINATEYANGST] / binned_pixel_size
                    coord_z = binned_tomogram_size[0][2] / 2.0 - ( row[Relion.CENTEREDCOORDINATEZANGST] + shiftz ) / binned_pixel_size
                else:
                    # this calculation takes into account the ORIGIN coordinates and should be more accurate?
                    # https://github.com/3dem/relion/blob/33b2b096510d5b1d6c901d82b5ac9f8acded118e/src/tomography_python_programs/get_particle_poses/particles.py#L154
                    angles_subtomo = np.array([ row[Relion.TOMOSUBTOMOGRAMROT], row[Relion.TOMOSUBTOMOGRAMTILT], row[Relion.TOMOSUBTOMOGRAMPSI] ])
                    from scipy.spatial.transform import Rotation
                    A_subtomo = Rotation.from_euler(
                        seq='ZYZ', angles=angles_subtomo, degrees=True
                    ).as_matrix()
                    coords = np.array([ row[Relion.CENTEREDCOORDINATEXANGST], row[Relion.CENTEREDCOORDINATEYANGST], row[Relion.CENTEREDCOORDINATEZANGST] ])
                    offset = np.array([ row[Relion.ORIGINXANGST], row[Relion.ORIGINYANGST], row[Relion.ORIGINZANGST] ])
                    coord = ( coords - A_subtomo.T @ offset ) / binned_pixel_size
                    coord_x = binned_tomogram_size[0][0] / 2 + coord[0] 
                    coord_y = binned_tomogram_size[0][1] / 2 + coord[1]
                    coord_z = binned_tomogram_size[0][2] / 2 - coord[2]
                # logger.warning(f"pyp coordinates = {coord_x}, {coord_y}, {coord_z}")

                # save particle coordinates
                self.data[name]["box"].append([coord_x, coord_y, coord_z])

                # rotations from refinement
                rot, tilt, psi = row[Relion.ANGLEROT], row[Relion.ANGLETILT], row[Relion.ANGLEPSI]
                
                if name not in tomo_spike_counter:
                    tomo_spike_counter[name] = 0

                # first compile left-handedness matrix 
                mrot = vtk.rotation_matrix(np.radians(-rot), [0, 0, 1])
                mtilt = vtk.rotation_matrix(np.radians(-tilt), [0, 1, 0])
                mpsi = vtk.rotation_matrix(np.radians(-psi), [0, 0, 1])
                
                # compose with normal orientations
                overall_zyz = np.dot( zyz, np.dot(mpsi, np.dot(mtilt, mrot)))
                
                # translate right-handed ZYZ to left-handed ZXZ
                zxz = eulerZYZtoZXZ(overall_zyz)

                # compile refinement_volumes.txt
                refinement[counter-1] = getTomoRefinement(name, zxz, self.data[name]["tlt"].values, tomo_spike_counter[name], counter)

                # increment global counter and local spike counter
                counter += 1
                tomo_spike_counter[name] += 1

                pbar.update(1)

        # wrap box coordinate in DataFrame
        logger.info(f"Converting particle metadata from {len(self.data.keys())} tilt-series")
        with tqdm(desc="Progress", total=len(self.data), file=TQDMLogger()) as pbar:
            first = True
            for tomo in self.data.keys():
                if first:
                    logger.trace(f"Image = {self.data[tomo]['image'].to_numpy()[0]}")
                    logger.trace(f"Binning = {tomogram_binning}")
                    if "frames" in self.data[tomo]:
                        logger.trace(f"Frames = {self.data[tomo]['frames']}")
                arr = np.asarray(self.data[tomo]["box"])
                if arr.size == 0:
                    arr = np.empty((0, len(FILES_TOMO["box"]["header"])), dtype=float)
                if arr.shape[1] == 3:
                    arr = np.hstack([arr, np.ones([arr.shape[0],1])])
                self.data[tomo]["box"] = pd.DataFrame(arr, index=FILES_TOMO["box"]["index"], columns=FILES_TOMO["box"]["header"])
                first = False
                pbar.update(1)

        volumes_file = os.path.join( os.getcwd(), 'frealign', parameters["data_set"] + '_from_star_volumes.txt' )
        with open(volumes_file, "w") as f:
            f.write(refinement_header)
            f.write("\n".join(refinement))
        logger.info(f"Saved particle alignments to {volumes_file}")

        # reset data binning parameter
        parameters["data_bin"] = 1

        return list(self.data.keys()), parameters

    def star2par(self, starfile, image_list, path="."):
        """
        star 2 cistem binary
        """

        dataset = os.path.basename(starfile).replace(".star", "")
        saved_path = os.path.join(path, dataset + "_r01_01")

        if not os.path.exists(saved_path):
            os.makedirs(saved_path, exist_ok=True)

        pardata = refinestar2pardata(starfile)

        # film from 0
        par_obj = cistem_star_file.Parameters()
        film_col = par_obj.get_index_of_column(cistem_star_file.IMAGE_IS_ACTIVE)
        ptl_col = par_obj.get_index_of_column(cistem_star_file.PIND)
        x_col = par_obj.get_index_of_column(cistem_star_file.ORIGINAL_X_POSITION)
        y_col = par_obj.get_index_of_column(cistem_star_file.ORIGINAL_Y_POSITION)

        for film in image_list:
            # get the par data 
            filmid = image_list.index(film)
            this_image_data = pardata[pardata[:, film_col] == filmid].astype(float)
            this_image_data[:, film_col] = 1 # reset the film id as 1
            # reset pid
            ptl_num = this_image_data.shape[0]
            this_image_data[:, 0] = np.arange(1, ptl_num + 1)
            this_image_data[:, ptl_col] = np.arange(1, ptl_num + 1)
 
            saved_binary = os.path.join(saved_path, film + "_r01.cistem")
            saved_extended = os.path.join(saved_path, film + "_r01_extended.cistem")
            
            particle_parameters = {}
            # generate extended data, spr tilt index just 0
            tilt_parameters = {}
            tilt_parameters[0] = {}
            tilt_parameters[0][0] = cistem_star_file.Tilt(tilt_index=0, 
                                                            region_index=0, 
                                                            shift_x=0.0, 
                                                            shift_y=0.0, 
                                                            angle=0, 
                                                            axis=-0)
            
            for this_row in this_image_data:
                particle_index = this_row[ptl_col]
                ppsi = this_row[1]
                ptheta = this_row[2]
                pphi = this_row[3]
                shift_x = this_row[4]
                shift_y = this_row[5]
                x_coord = this_row[x_col]
                y_coord = this_row[y_col]

                if particle_index not in particle_parameters:            
                    particle_parameters[particle_index] = cistem_star_file.Particle(particle_index=particle_index, 
                                                                shift_x = -shift_x, 
                                                                shift_y= -shift_y, 
                                                                shift_z= 0, 
                                                                psi = -ppsi, 
                                                                theta = -ptheta, 
                                                                phi = -pphi, 
                                                                x_position_3d= x_coord, 
                                                                y_position_3d= y_coord, 
                                                                z_position_3d= 1, 
                                                                score=20, 
                                                                occ=100)
            
            parameters_obj = cistem_star_file.Parameters()
            extended_parameters = cistem_star_file.ExtendedParameters()
            extended_parameters.set_data(particles=particle_parameters,
                                            tilts=tilt_parameters)
            parameters_obj.set_data(data=this_image_data, extended_parameters=extended_parameters)

            parameters_obj.to_binary(saved_binary, saved_extended)
        
        # compress the dir
        compressed_file = dataset + "_r01_01.bz2"
        current_dir = os.getcwd()
        os.chdir(path)
        frealign_parfile.Parameters.compress_parameter_file(
                os.path.basename(saved_path), compressed_file,
            )
        os.chdir(current_dir)
        shutil.rmtree(Path(saved_path))
            
        # self.refinement = pd.DataFrame(pardata, columns=cistem_star_file.Parameters.HEADER_STRS)
        # self.extended = [tilt_dict, particle_dict]
        self.mode = "spr"


def _ctf_array_from_star(starfile, ptl_num):
    """Load per-particle CTF columns from a Relion STAR file."""
    ctf_cols = [
        Relion.DEFOCUSU,
        Relion.DEFOCUSV,
        Relion.DEFOCUSANGLE,
        Relion.PHASESHIFT,
    ]
    star_metadata = parse_star_tables(starfile)
    refinemeta = _particle_table_from_star_tables(star_metadata)
    if all(col in refinemeta.columns for col in ctf_cols):
        return refinemeta[ctf_cols].to_numpy()[:ptl_num, :]
    logger.warning("CTF columns missing from %s", starfile)
    return None


def _particle_table_from_star_tables(star_tables):
    """Return the particle metadata table from parsed Relion STAR tables."""
    if Relion.PARTICLEDATA in star_tables:
        return star_tables[Relion.PARTICLEDATA]
    for table in star_tables.values():
        if Relion.ANGLEROT in table.columns or Relion.ANGLEPSI in table.columns:
            return table
    raise ValueError("No particle table found in Relion STAR metadata")


def _particle_table_from_starfile(starfile):
    return _particle_table_from_star_tables(parse_star_tables(starfile))


def _ctf_from_tomograms_star(tomograms_star, refinemeta):
    """Assign per-particle CTF using mean defocus per tomogram block."""
    if not tomograms_star or not Path(tomograms_star).is_file():
        return None

    ptl_num = refinemeta.shape[0]
    if Relion.TOMONAME not in refinemeta.columns:
        return None

    tables = parse_star_tables(tomograms_star)
    tomo_stats = {}
    for key, table in tables.items():
        if not str(key).startswith("data_"):
            continue
        if Relion.DEFOCUSU not in table.columns:
            continue
        tomo_name = str(key).replace("data_", "")
        tomo_stats[tomo_name] = (
            float(table[Relion.DEFOCUSU].mean()),
            float(table[Relion.DEFOCUSV].mean()),
            float(table[Relion.DEFOCUSANGLE].mean()),
            float(table[Relion.PHASESHIFT].mean())
            if Relion.PHASESHIFT in table.columns
            else 0.0,
        )

    if not tomo_stats:
        return None

    ctf = np.zeros((ptl_num, 4), dtype=float)
    for index, tomo_name in enumerate(refinemeta[Relion.TOMONAME].apply(os.path.basename)):
        stats = tomo_stats.get(str(tomo_name))
        if stats is None:
            stem = str(tomo_name).split(".")[0]
            for key, value in tomo_stats.items():
                if key.startswith(stem):
                    stats = value
                    break
        if stats is not None:
            ctf[index] = stats
    return ctf


def _optics_array_for_star(starfile, ptl_num, optics_fallback=None):
    """Build repeated optics rows for cistem par data."""
    star_metadata = parse_star_tables(starfile)
    if Relion.OPTICDATA in star_metadata and not star_metadata[Relion.OPTICDATA].empty:
        opt = star_metadata[Relion.OPTICDATA][
            [Relion.IMAGEPIXELSIZE, Relion.VOLTAGE, Relion.CS, Relion.AC]
        ].to_numpy()
        if opt.shape[0] > 0:
            return np.tile(opt[0:1], (ptl_num, 1))
    if optics_fallback is not None:
        return np.tile(
            np.asarray(optics_fallback, dtype=float).reshape(1, 4), (ptl_num, 1)
        )
    return np.tile([1.0, 300.0, 2.7, 0.07], (ptl_num, 1))


def _film_ids_from_names(refinemeta, name_column):
    """Map micrograph or tomogram names to integer film ids."""
    ptl_num = refinemeta.shape[0]
    if name_column not in refinemeta.columns:
        return np.zeros((ptl_num, 1), dtype=float)

    names = refinemeta[name_column].apply(os.path.basename).astype(str).to_numpy()
    imagelist = np.unique(names)
    if len(imagelist) <= 1:
        return np.zeros((ptl_num, 1), dtype=float)

    name_to_id = {name: float(film_id) for film_id, name in enumerate(imagelist)}
    return np.array([name_to_id.get(name, 0.0) for name in names], dtype=float).reshape(-1, 1)


def _relion_stats_array(refinemeta, ptl_num):
    """Build occ/logp/sigma/score columns from Relion refinement STAR fields."""
    initials = [100, -500, 1, 20]
    stats = np.tile(initials, (ptl_num, 1)).astype(float)
    if "rlnLogLikeliContribution" in refinemeta.columns:
        stats[:, 1] = pd.to_numeric(
            refinemeta["rlnLogLikeliContribution"], errors="coerce"
        ).fillna(-500).to_numpy(dtype=float)
    if "rlnMaxValueProbDistribution" in refinemeta.columns:
        stats[:, -1] = pd.to_numeric(
            refinemeta["rlnMaxValueProbDistribution"], errors="coerce"
        ).fillna(20).to_numpy(dtype=float)
    return stats


def refinestar2pardata(
    starfile, ctf_starfile=None, tomograms_starfile=None, optics_fallback=None
):
    """
    Convert RELION refine3d star file to standard parfile, return np array
    """

    star_metadata = parse_star_tables(starfile)
    refinemeta = _particle_table_from_star_tables(star_metadata)
    ptl_num = refinemeta.shape[0]
    stats = _relion_stats_array(refinemeta, ptl_num)

    if Relion.TOMONAME in refinemeta.columns:
        newfilm = _film_ids_from_names(refinemeta, Relion.TOMONAME)
    elif Relion.MICROGRAPH_NAME in refinemeta.columns:
        newfilm = _film_ids_from_names(refinemeta, Relion.MICROGRAPH_NAME)
    else:
        newfilm = np.zeros((ptl_num, 1), dtype=float)

    ctf_cols = [
        Relion.DEFOCUSU,
        Relion.DEFOCUSV,
        Relion.DEFOCUSANGLE,
        Relion.PHASESHIFT,
    ]
    ctf = None
    if all(col in refinemeta.columns for col in ctf_cols):
        ctf = refinemeta[ctf_cols].to_numpy()
    if ctf is None and tomograms_starfile:
        ctf = _ctf_from_tomograms_star(tomograms_starfile, refinemeta)
    if ctf is None and ctf_starfile:
        ctf = _ctf_array_from_star(ctf_starfile, ptl_num)
    if ctf is None:
        logger.warning(
            "Missing CTF information in %s; using zero defocus for plot bins",
            starfile,
        )
        ctf = np.zeros((ptl_num, 4), dtype=float)

    alignment = Relion.ANGLES + Relion.ORIGINSANGST
    for align in alignment:
        if align not in refinemeta.columns:
            refinemeta[[align]] = pd.DataFrame(np.array([0] * ptl_num).reshape(-1, 1))

    angles = refinemeta[[Relion.ANGLEPSI, Relion.ANGLETILT, Relion.ANGLEROT]].to_numpy(dtype=float)
    shifts = refinemeta[[Relion.ORIGINXANGST, Relion.ORIGINYANGST]].to_numpy(dtype=float)
    shifts = -shifts

    pid = np.arange(1, ptl_num + 1).reshape(-1, 1)
    optics_data = _optics_array_for_star(
        starfile, ptl_num, optics_fallback=optics_fallback
    )

    if Relion.BEAMTILTX in refinemeta.columns:
        beam_tilt = refinemeta[[Relion.BEAMTILTX, Relion.BEAMTILTY]].to_numpy()
    else:
        beam_tilt = np.tile([0, 0], (ptl_num, 1))

    for coord in (Relion.COORDX, Relion.COORDY):
        if coord not in refinemeta.columns:
            refinemeta[[coord]] = pd.DataFrame(np.zeros((ptl_num, 1)))
    coords = refinemeta[[Relion.COORDX, Relion.COORDY]].to_numpy(dtype=float)

    image_shifts = np.tile([0, 0], (ptl_num, 1))
    image_id = np.zeros((ptl_num, 1), dtype=float)
    all_zeros = np.tile([0, 0, 0, 0, 0], (ptl_num, 1))

    pardata = np.hstack(
        (
            pid,
            angles,
            shifts,
            ctf,
            newfilm,
            stats,
            optics_data,
            beam_tilt,
            image_shifts,
            coords,
            image_id,
            pid,
            all_zeros,
        )
    )

    return np.asarray(pardata, dtype=np.float64)


def _mcore_warp_particle_table(tables):
    """Locate M-core Warp particle table; normalize column names to _wrp* form."""
    marker_cols = ("_wrpCoordinateX1", "wrpCoordinateX1")
    for table in tables.values():
        cols = set(table.columns)
        if not any(marker in cols for marker in marker_cols):
            continue
        rename = {
            col: f"_{col}"
            for col in table.columns
            if col.startswith("wrp") and not col.startswith("_")
        }
        if rename:
            table = table.rename(columns=rename)
        return table
    return None


def mcorestar2pardata(starfile, ctf_starfile=None, tomograms_starfile=None, optics_fallback=None):
    """Convert M-core Warp-format particles STAR to cistem par array."""
    tables = parse_star_tables(starfile)
    warp_df = _mcore_warp_particle_table(tables)

    if warp_df is None:
        if Relion.PARTICLEDATA in tables:
            return refinestar2pardata(
                starfile,
                ctf_starfile=ctf_starfile,
                tomograms_starfile=tomograms_starfile,
                optics_fallback=optics_fallback,
            )
        raise ValueError(f"No particle table found in {starfile}")

    ptl_num = warp_df.shape[0]
    pid = np.arange(1, ptl_num + 1).reshape(-1, 1)
    angles = warp_df[
        ["_wrpAnglePsi1", "_wrpAngleTilt1", "_wrpAngleRot1"]
    ].to_numpy(dtype=float)
    shifts = np.zeros((ptl_num, 2), dtype=float)

    ctf = None
    if tomograms_starfile and "_wrpSourceName" in warp_df.columns:
        film_names = pd.DataFrame(
            {Relion.TOMONAME: warp_df["_wrpSourceName"].astype(str).values}
        )
        ctf = _ctf_from_tomograms_star(tomograms_starfile, film_names)
    if ctf is None and ctf_starfile:
        ctf = _ctf_array_from_star(ctf_starfile, ptl_num)
    if ctf is None:
        ctf = np.zeros((ptl_num, 4), dtype=float)

    if "_wrpSourceName" in warp_df.columns:
        film_names = pd.DataFrame(
            {Relion.TOMONAME: warp_df["_wrpSourceName"].astype(str).values}
        )
        newfilm = _film_ids_from_names(film_names, Relion.TOMONAME)
    else:
        newfilm = np.zeros((ptl_num, 1), dtype=float)

    stats = np.tile([100, -500, 1, 20], (ptl_num, 1))
    if ctf_starfile:
        try:
            ctf_meta = parse_star_tables(ctf_starfile)[Relion.PARTICLEDATA]
            stats = _relion_stats_array(ctf_meta.iloc[:ptl_num], ptl_num)
        except Exception:
            pass

    if ctf_starfile:
        optics_data = _optics_array_for_star(
            ctf_starfile, ptl_num, optics_fallback=optics_fallback
        )
    else:
        optics_data = _optics_array_for_star(
            starfile, ptl_num, optics_fallback=optics_fallback
        )

    beam_tilt = np.tile([0, 0], (ptl_num, 1))
    coords = warp_df[["_wrpCoordinateX1", "_wrpCoordinateY1"]].to_numpy(dtype=float)
    image_shifts = np.tile([0, 0], (ptl_num, 1))
    image_id = np.zeros((ptl_num, 1), dtype=float)
    all_zeros = np.tile([0, 0, 0, 0, 0], (ptl_num, 1))

    return np.asarray(
        np.hstack(
            (
                pid,
                angles,
                shifts,
                ctf,
                newfilm,
                stats,
                optics_data,
                beam_tilt,
                image_shifts,
                coords,
                image_id,
                pid,
                all_zeros,
            )
        ),
        dtype=np.float64,
    )


def Read_MotionCorr(metastar):
    """
    Read micrograph metadata star from relion MotionCorrection job
    FOR special motion meta star, no loop_ in the table
    """
    with open(metastar, mode='r') as f:
        data0 = {}
        lines = f.read()
        tables = lines.split("data_")
        for t in tables:
            if "general" in t:
                content =[s for s in t.splitlines() if s]
                for item in content: 
                    if "_rln" in item:
                        data0.update({item.strip().split()[0].replace("_rln", "rln"): item.strip().split()[1]})
            elif "global_shift" in t:
                realdata = []
                columns = []
                content =[s.strip() for s in t.splitlines() if s]
                content.remove("global_shift")
                for item in content:
                    if "loop_" in item:
                        pass
                    elif "_rln" in item:
                        columns.append(item.strip().split()[0].replace("_rln", "rln"))
                    elif item and not "#" in item:
                        realdata.append(item.strip().split())  
            else:
                pass

        image_general = pd.DataFrame(data0, columns=data0.keys(), index=[0])
        fdata = pd.DataFrame(np.array(realdata), columns=columns)
        frame_motions = fdata[[Relion.MICROGRAPH_SHIFTX, Relion.MICROGRAPH_SHIFTY]].to_numpy()

    return image_general, frame_motions


def merge_par_selection(input_folder, output_folder, films, selected, parameters):
    """
    Merge different classes after classification ready for tomoedit.
    selected: list that has the class numers 
    mergealign: whether merge selected alignment parameters or not
    """
    all_zero_list = []

    ipnut_1 = re.sub("_r[0-9][0-9]_", "_r%02d_" % selected[0], input_folder)
    # check decompress
    if os.path.exists(ipnut_1) and ipnut_1.endswith(".bz2"):
        decompressed_input1 = ipnut_1.replace(".bz2", "")

        frealign_parfile.Parameters.decompress_parameter_file_and_move(file=Path(ipnut_1), 
                                                                        new_file=Path(decompressed_input1), 
                                                                        micrograph_list=[],
                                                                        threads=parameters["slurm_tasks"]
                                                                        )
        input_1 = decompressed_input1

    elif not os.path.exists(input_1):
        logger.error(f"Can't find corresponding parfiles: {ipnut_1}")
        sys.exit()
    
    with tqdm(desc="Progress", total=len(films), file=TQDMLogger()) as pbar:
        for image in films:
            parameter_file = os.path.join(input_1, image + "_r%02d.cistem" % selected[0])
            par_obj = cistem_star_file.Parameters.from_file(parameter_file)
            occ_col = par_obj.get_index_of_column(cistem_star_file.OCCUPANCY)
            pardata_keep1 = par_obj.get_data()
            extended_parameter = par_obj.get_extended_data()
        
            n = pardata_keep1.shape[0]

            if len(selected) > 1:

                for k in selected[1:]:
                    input_k = re.sub("_r[0-9][0-9]_", "_r%02d_" % k, input_folder)

                    if os.path.exists(input_k) and input_k.endswith(".bz2"):
                        decompressed_inputk = input_k.replace(".bz2", "")
                        if not os.path.isdir(decompressed_inputk):
                            frealign_parfile.Parameters.decompress_parameter_file_and_move(file=Path(input_k), 
                                                                                        new_file=Path(decompressed_inputk), 
                                                                                        micrograph_list=[],
                                                                                        threads=parameters["slurm_tasks"]
                                                                                        )
                        input_k = decompressed_inputk
                    elif not os.path.exists(input_k):
                        logger.error("Can't find corresponding parfiles")
                        sys.exit()

                    parameter_file = os.path.join(input_k, image + "_r%02d.cistem" % k)
                    par_obj_k = cistem_star_file.Parameters.from_file(parameter_file)
                    pardatak = par_obj_k.get_data()
                    mask = (pardatak[:, occ_col] >= parameters["clean_min_occ"]).reshape(n, 1)
                    pardata_keep1 = np.where(mask, pardatak, pardata_keep1)

            occ_keepmask = pardata_keep1[:, 11] >= parameters["clean_min_occ"]
            
            if np.any(occ_keepmask):

                pardata_keep1[:, occ_col] = np.where(occ_keepmask, 100, 0)

                new_par_obj = cistem_star_file.Parameters()
                output_binary = os.path.join(output_folder, image + "_r01.cistem")
                output_extended = output_binary.replace(".cistem", "_extended.cistem")
                new_par_obj.set_data(data=pardata_keep1, extended_parameters=extended_parameter)
                new_par_obj.sync_particle_occ(ptl_to_prj=False)
                new_par_obj.to_binary(output=output_binary, extended_output=output_extended)

            else:
                all_zero_list.append(image)
            pbar.update(1)
    return all_zero_list

##############

# Those functions from pyem by Daniel Asarnow, University of California, San Francisco
def parse_star_table(starfile, offset=0, nrows=None, keep_index=False, dtype=None):
    headers = []
    foundheader = False
    ln = 0
    with open(starfile, 'r') as f:
        f.seek(offset)
        for l in f:
            if l.lstrip().startswith("_"):
                foundheader = True
                lastheader = True
                if keep_index:
                    head = l.strip()
                else:
                    head = l.split('#')[0].strip().lstrip('_')
                headers.append(head)
            else:
                lastheader = False
            if foundheader and not lastheader:
                break
            ln += 1
        f.seek(offset)
        try:
            df = pd.read_csv(f, delimiter='\\s+', header=None, skiprows=ln, nrows=nrows, dtype=dtype)
        except pd.errors.EmptyDataError:
            logger.warning(f"Empty data in {starfile} at offset {offset}. Returning empty DataFrame.")
            df = pd.DataFrame(columns=headers)
    df.columns = headers
    return df


def star_table_offsets(starfile):
    tables = {}
    with open(starfile) as f:
        l = f.readline()  # Current line
        ln = 0  # Current line number.
        offset = 0  # Char offset of current table.
        cnt = 0  # Number of tables.
        in_table = False  # True if file cursor is inside a table.
        in_loop = False
        blank_terminates = False
        while l:
            if l.lstrip().startswith("data") and l.strip() != "data_general":
                table_name = l.strip()
                if in_table and blank_terminates:
                    tables[table_name] = (offset, lineno, ln - 1, ln - data_line - 1)
                in_table = True
                in_loop = False
                blank_terminates = False
                offset = f.tell()  # Record byte offset of table.
                lineno = ln  # Record start line of table.
                cnt += 1  # Increment table count.
            if l.lstrip().startswith("loop"):
                in_loop = True
            elif in_loop and not l.startswith("_"):
                in_loop = False
                blank_terminates = True
                data_line = ln
            if blank_terminates and in_table and l.isspace():  # Allow blankline to terminate table.
                in_table = False
                tables[table_name] = (offset, lineno, ln - 1, ln - data_line)
            l = f.readline()  # Read next line.
            ln += 1  # Increment line number.
        if in_table and blank_terminates and table_name not in tables:
            tables[table_name] = (offset, lineno, ln, ln - data_line)
        return tables


def augment_star_ucsf(df, inplace=True):
    df = df if inplace else df.copy()
    df.reset_index(inplace=True)
    if Relion.IMAGE_NAME in df:
        df[UCSF.IMAGE_INDEX], df[UCSF.IMAGE_PATH] = \
            df[Relion.IMAGE_NAME].str.split("@").str
        df[UCSF.IMAGE_INDEX] = pd.to_numeric(df[UCSF.IMAGE_INDEX]) - 1

        if Relion.IMAGE_ORIGINAL_NAME not in df:
            df[Relion.IMAGE_ORIGINAL_NAME] = df[Relion.IMAGE_NAME]

    if Relion.IMAGE_ORIGINAL_NAME in df:
        df[UCSF.IMAGE_ORIGINAL_INDEX], df[UCSF.IMAGE_ORIGINAL_PATH] = \
            df[Relion.IMAGE_ORIGINAL_NAME].str.split("@").str
        df[UCSF.IMAGE_ORIGINAL_INDEX] = pd.to_numeric(df[UCSF.IMAGE_ORIGINAL_INDEX]) - 1

    if UCSF.IMAGE_PATH in df:
        df[UCSF.IMAGE_BASENAME] = df[UCSF.IMAGE_PATH].apply(os.path.basename)

    if UCSF.IMAGE_ORIGINAL_PATH in df:
        df[UCSF.IMAGE_ORIGINAL_BASENAME] = df[UCSF.IMAGE_ORIGINAL_PATH].apply(os.path.basename)

    if Relion.MICROGRAPH_NAME in df:
        df[UCSF.MICROGRAPH_BASENAME] = df[Relion.MICROGRAPH_NAME].apply(os.path.basename)
    return df


def parse_star(starfile, keep_index=False, augment=True, nrows=sys.maxsize):
    tables = star_table_offsets(starfile)
    try:
        if tables["data_particles"][3] > 0:
            dfs = {t: parse_star_table(starfile, offset=tables[t][0], nrows=min(tables[t][3], nrows), keep_index=keep_index)
                for t in tables}
            if Relion.OPTICDATA in dfs:
                if Relion.PARTICLEDATA in dfs:
                    data_table = Relion.PARTICLEDATA
                elif Relion.MICROGRAPHDATA in dfs:
                    data_table = Relion.MICROGRAPHDATA
                elif Relion.IMAGEDATA in dfs:
                    data_table = Relion.IMAGEDATA
                else:
                    data_table = None
                if data_table is not None:
                    df = pd.merge(dfs[Relion.OPTICDATA], dfs[data_table], on=Relion.OPTICSGROUP)
                else:
                    df = dfs[Relion.OPTICDATA]
            else:
                df = dfs[next(iter(dfs))]
            df = check_defaults(df, inplace=True)
            if augment:
                augment_star_ucsf(df, inplace=True)
        else:
            df = pd.DataFrame()
    except:
        df = pd.DataFrame()

    return df


def check_defaults(df, inplace=False):
    df = df if inplace else df.copy()
    if Relion.PHASESHIFT not in df:
        df[Relion.PHASESHIFT] = 0

    if Relion.IMAGEPIXELSIZE in df:
        if Relion.DETECTORPIXELSIZE not in df and Relion.MAGNIFICATION not in df:
            df[Relion.DETECTORPIXELSIZE] = df[Relion.IMAGEPIXELSIZE]
            df[Relion.MAGNIFICATION] = 10000
        elif Relion.DETECTORPIXELSIZE in df:
            df[Relion.MAGNIFICATION] = df[Relion.DETECTORPIXELSIZE] / df[Relion.IMAGEPIXELSIZE] * 10000
        elif Relion.MAGNIFICATION in df:
            df[Relion.DETECTORPIXELSIZE] = df[Relion.MAGNIFICATION] * df[Relion.IMAGEPIXELSIZE] / 10000
    elif Relion.DETECTORPIXELSIZE in df and Relion.MAGNIFICATION in df:
        df[Relion.IMAGEPIXELSIZE] = df[Relion.DETECTORPIXELSIZE] * df[Relion.MAGNIFICATION] / 10000

    for it in zip(Relion.ORIGINSANGST3D, Relion.ORIGINS3D):
        if it[0] in df:
            df[it[1]] = df[it[0]] / df[Relion.IMAGEPIXELSIZE]
        elif it[1] in df:
            df[it[0]] = df[it[1]] * df[Relion.IMAGEPIXELSIZE]

    if Relion.ORIGINZANGST in df:
        df[Relion.IMAGEDIMENSION] = 3
    else:
        df[Relion.IMAGEDIMENSION] = 2

    if Relion.OPTICSGROUPNAME in df and Relion.OPTICSGROUP not in df:
        df[Relion.OPTICSGROUP] = df[Relion.OPTICSGROUPNAME].astype('category').cat.codes

    if Relion.BEAMTILTCLASS in df and Relion.OPTICSGROUP not in df:
        df[Relion.OPTICSGROUP] = df[Relion.BEAMTILTCLASS]
    return df


def parse_star_tables(starfile, keep_index=False, nrows=sys.maxsize, dtype=None):
    tables = star_table_offsets(starfile)
    dfs = {t: parse_star_table(starfile, offset=tables[t][0], nrows=min(tables[t][3], nrows), keep_index=keep_index, dtype=dtype)
        for t in tables}
    return dfs


# relion class from pyem by Daniel Asarnow, University of California, San Francisco
class Relion:
    # Relion 2+ fields.
    MICROGRAPH_NAME = "rlnMicrographName"
    MICROGRAPH_NAME_NODW = "rlnMicrographNameNoDW"
    IMAGE_NAME = "rlnImageName"
    IMAGE_ORIGINAL_NAME = "rlnImageOriginalName"
    RECONSTRUCT_IMAGE_NAME = "rlnReconstructImageName"
    COORDX = "rlnCoordinateX"
    COORDY = "rlnCoordinateY"
    COORDZ = "rlnCoordinateZ"
    ORIGINX = "rlnOriginX"
    ORIGINY = "rlnOriginY"
    ORIGINZ = "rlnOriginZ"
    ANGLEROT = "rlnAngleRot"
    ANGLETILT = "rlnAngleTilt"
    ANGLEPSI = "rlnAnglePsi"
    CLASS = "rlnClassNumber"
    DEFOCUSU = "rlnDefocusU"
    DEFOCUSV = "rlnDefocusV"
    DEFOCUS = [DEFOCUSU, DEFOCUSV]
    DEFOCUSANGLE = "rlnDefocusAngle"
    CS = "rlnSphericalAberration"
    PHASESHIFT = "rlnPhaseShift"
    AC = "rlnAmplitudeContrast"
    VOLTAGE = "rlnVoltage"
    MAGNIFICATION = "rlnMagnification"
    DETECTORPIXELSIZE = "rlnDetectorPixelSize"
    BEAMTILTX = "rlnBeamTiltX"
    BEAMTILTY = "rlnBeamTiltY"
    BEAMTILTCLASS = "rlnBeamTiltClass"
    CTFSCALEFACTOR = "rlnCtfScalefactor"
    CTFBFACTOR = "rlnCtfBfactor"
    CTFMAXRESOLUTION = "rlnCtfMaxResolution"
    CTFFIGUREOFMERIT = "rlnCtfFigureOfMerit"
    GROUPNUMBER = "rlnGroupNumber"
    RANDOMSUBSET = "rlnRandomSubset"
    AUTOPICKFIGUREOFMERIT = "rlnAutopickFigureOfMerit"

    # Relion 3 fields.
    OPTICSGROUP = "rlnOpticsGroup"
    OPTICSGROUPNAME = "rlnOpticsGroupName"
    ODDZERNIKE = "rlnOddZernike"
    EVENZERNIKE = "rlnEvenZernike"
    MAGMAT00 = "rlnMagMat00"
    MAGMAT01 = "rlnMagMat01"
    MAGMAT10 = "rlnMagMat10"
    MAGMAT11 = "rlnMagMat11"
    IMAGEPIXELSIZE = "rlnImagePixelSize"
    IMAGESIZE = "rlnImageSize"
    IMAGESIZEX = "rlnImageSizeX"
    IMAGESIZEY = "rlnImageSizeY"
    IMAGESIZEZ = "rlnImageSizeZ"
    IMAGEDIMENSION = "rlnImageDimensionality"
    ORIGINXANGST = "rlnOriginXAngst"
    ORIGINYANGST = "rlnOriginYAngst"
    ORIGINZANGST = "rlnOriginZAngst"
    MICROGRAPHPIXELSIZE = "rlnMicrographPixelSize"
    MICROGRAPHORIGINALPIXELSIZE = "rlnMicrographOriginalPixelSize"
    MICROGRAPHBIN = "rlnMicrographBinning"
    MICROGRAPHDOSERATE = "rlnMicrographDoseRate"
    MICROGRAPHPREEXPOSURE = "rlnMicrographPreExposure"
    MICROGRAPHSTARTFRAME = "rlnMicrographStartFrame"
    MTFFILENAME = "rlnMtfFileName"
    MICROGRAPH_META = "rlnMicrographMetadata"
    MICROGRAPH_FRAMENUMBER = "rlnMicrographFrameNumber"
    MICROGRAPH_SHIFTX = "rlnMicrographShiftX"
    MICROGRAPH_SHIFTY = "rlnMicrographShiftY"

    # Relion 5 fields.
    MICROGRAPHMOVIENAME = "rlnMicrographMovieName"
    CENTEREDCOORDINATEXANGST = "rlnCenteredCoordinateXAngst"
    CENTEREDCOORDINATEYANGST = "rlnCenteredCoordinateYAngst"
    CENTEREDCOORDINATEZANGST = "rlnCenteredCoordinateZAngst"
    
    TOMOSUBTOMOGRAMROT = "rlnTomoSubtomogramRot"
    TOMOSUBTOMOGRAMTILT = "rlnTomoSubtomogramTilt"
    TOMOSUBTOMOGRAMPSI = "rlnTomoSubtomogramPsi"
    TOMOTILTSERIESPIXELSIZE = "rlnTomoTiltSeriesPixelSize"    
    TOMOTOMOGRAMBINNING = "rlnTomoTomogramBinning"

    # Tomo 
    TOMONAME = "rlnTomoName"
    TILTSERIESPATH = "rlnTomoTiltSeriesName"
    TOMOTILTSERIESSTARFILE = "rlnTomoTiltSeriesStarFile"
    TILT = "rlnTomoFrameCount"
    TOMOX = "rlnTomoSizeX"
    TOMOY = "rlnTomoSizeY"
    TOMOZ = "rlnTomoSizeZ"
    HAND = "rlnTomoHand"
    TOMOPIXELSIZE = "rlnTomoTiltSeriesPixelSize"
    TOMODOSE = "rlnTomoImportFractionalDose"
    TOMONOMINALSTAGETILTANGLE = "rlnTomoNominalStageTiltAngle"
    TOMOXSHIFTANGST = "rlnTomoXShiftAngst"
    TOMOYSHIFTANGST = "rlnTomoYShiftAngst"

    # Field lists.
    COORDS = [COORDX, COORDY]
    ORIGINS = [ORIGINX, ORIGINY]
    ORIGINS3D = [ORIGINX, ORIGINY, ORIGINZ]
    ORIGINSANGST = [ORIGINXANGST, ORIGINYANGST]
    ORIGINSANGST3D = [ORIGINXANGST, ORIGINYANGST, ORIGINZANGST]
    ANGLES = [ANGLEROT, ANGLETILT, ANGLEPSI]
    ALIGNMENTS = ANGLES + ORIGINS3D + ORIGINSANGST3D
    CTF_PARAMS = [DEFOCUSU, DEFOCUSV, DEFOCUSANGLE, CS, PHASESHIFT, AC,
                  BEAMTILTX, BEAMTILTY, BEAMTILTCLASS, CTFSCALEFACTOR, CTFBFACTOR,
                  CTFMAXRESOLUTION, CTFFIGUREOFMERIT]
    MICROSCOPE_PARAMS = [VOLTAGE, MAGNIFICATION, DETECTORPIXELSIZE]
    MICROGRAPH_COORDS = [MICROGRAPH_NAME] + COORDS
    PICK_PARAMS = MICROGRAPH_COORDS + [ANGLEPSI, CLASS, AUTOPICKFIGUREOFMERIT]

    FIELD_ORDER = [IMAGE_NAME, IMAGE_ORIGINAL_NAME, MICROGRAPH_NAME, MICROGRAPH_NAME_NODW] + \
                   COORDS + ALIGNMENTS + MICROSCOPE_PARAMS + CTF_PARAMS + \
                  [CLASS + GROUPNUMBER + RANDOMSUBSET + OPTICSGROUP]

    RELION2 = ORIGINS3D + [MAGNIFICATION, DETECTORPIXELSIZE]

    RELION30 = [BEAMTILTCLASS]

    RELION31 = ORIGINSANGST3D + [BEAMTILTX, BEAMTILTY, OPTICSGROUP, OPTICSGROUPNAME,
                ODDZERNIKE, EVENZERNIKE, MAGMAT00, MAGMAT01, MAGMAT10, MAGMAT11,
                IMAGEPIXELSIZE, IMAGESIZE, IMAGEDIMENSION]

    OPTICSGROUPTABLE = [AC, CS, VOLTAGE, BEAMTILTX, BEAMTILTY, OPTICSGROUPNAME, ODDZERNIKE, EVENZERNIKE,
                        MAGMAT00, MAGMAT01, MAGMAT10, MAGMAT11, IMAGEPIXELSIZE, IMAGESIZE, IMAGEDIMENSION]

    # Data tables.
    OPTICDATA = "data_optics"
    MICROGRAPHDATA = "data_micrographs"
    PARTICLEDATA = "data_particles"
    IMAGEDATA = "data_images"
    SHIFTDATA = "data_global_shift"
    MICROGRAPH_GENERAL = "data_general"

    # Data type specification.
    DATATYPES = {OPTICSGROUP: int}


class UCSF:
    IMAGE_PATH = "ucsfImagePath"
    IMAGE_BASENAME = "ucsfImageBasename"
    IMAGE_INDEX = "ucsfImageIndex"
    IMAGE_ORIGINAL_PATH = "ucsfImageOriginalPath"
    IMAGE_ORIGINAL_BASENAME = "ucsfImageOriginalBasename"
    IMAGE_ORIGINAL_INDEX = "ucsfImageOriginalIndex"
    MICROGRAPH_BASENAME = "ucsfMicrographBasename"
    UID = "ucsfUid"
    PARTICLE_UID = "ucsfParticleUid"
    MICROGRAPH_UID = "ucsfMicrographUid"
