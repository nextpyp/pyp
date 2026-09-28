import numpy as np
import numpy.lib.recfunctions as rf
import pandas as pd
from tqdm import tqdm

import sys, os
from pathlib import Path

from pyp.analysis.geometry import csp_euler_angles
from pyp.streampyp.logging import TQDMLogger

from pyp.system.logging import logger

"""
Constants goes here
"""
# data types (from cistem2/src/core/defines.h)
NONE = 0
TEXT = 1
INTEGER = 2
FLOAT = 3
BOOL = 4
LONG = 5
DOUBLE = 6
CHAR = 7
VARIABLE_LENGTH = 8
INTEGER_UNSIGNED = 9

# data parameter (from cistem2/src/core/cistem_parameters.h)
POSITION_IN_STACK = 1
IMAGE_IS_ACTIVE = 2
PSI = 4
X_SHIFT = 8
Y_SHIFT = 16
DEFOCUS_1 = 32
DEFOCUS_2 = 64
DEFOCUS_ANGLE = 128
PHASE_SHIFT = 256
OCCUPANCY = 512
LOGP = 1024
SIGMA = 2048
SCORE = 4096
SCORE_CHANGE = 8192
PIXEL_SIZE = 16384
MICROSCOPE_VOLTAGE = 32768
MICROSCOPE_CS = 65536
AMPLITUDE_CONTRAST = 131072
BEAM_TILT_X = 262144
BEAM_TILT_Y = 524288
IMAGE_SHIFT_X = 1048576
IMAGE_SHIFT_Y = 2097152
THETA = 4194304
PHI = 8388608
STACK_FILENAME = 16777216
ORIGINAL_IMAGE_FILENAME = 33554432
REFERENCE_3D_FILENAME = 67108864
BEST_2D_CLASS = 134217728
BEAM_TILT_GROUP = 268435456
PARTICLE_GROUP = 536870912
PRE_EXPOSURE = 1073741824
TOTAL_EXPOSURE = 2147483648
ASSIGNED_SUBSET = 4294967296
ORIGINAL_X_POSITION = 8589934592
ORIGINAL_Y_POSITION = 17179869184

IMIND = 20
PIND = 15
TIND = 35
RIND = 70
FIND = 55

PSHIFT_X = 3
PSHIFT_Y = 9
PSHIFT_Z = 27
PPSI = 81
PTHETA = 273
PPHI = 819
ORIGINAL_X_POSITION_3D = 2457
ORIGINAL_Y_POSITION_3D = 7371
ORIGINAL_Z_POSITION_3D = 22113
PSCORE = 66339
POCC = 199017

TSHIFT_X = 7
TSHIFT_Y = 49
TILTANG = 343
TILTAXIS = 2401

FSHIFT_X = 11
FSHIFT_Y = 121


# byte size of xxx in c++ in 64-bit arch
SIZE_INT = 4
SIZE_UINT = 4
SIZE_LONG = 8 # 4 in 32-bit
SIZE_FLOAT = 4
SIZE_CHAR = 1

# https://numpy.org/devdocs/reference/arrays.dtypes.html
# only used by from_binary()
MAPPING = {
    INTEGER: (SIZE_INT, 'i'),
    FLOAT: (SIZE_FLOAT, 'f'),
    LONG: (SIZE_LONG, 'i'),
    CHAR: (SIZE_CHAR, 'i'),
    INTEGER_UNSIGNED: (SIZE_UINT, 'u')
}

#####################
# Byte read pattern #
#####################
# 1. Rows and columns
DT_DIMS = np.dtype([('num_columns', f'<i{SIZE_INT}'), ('num_rows', f'<i{SIZE_INT}')])

# 2. Headers
DT_COLUMN = np.dtype([
    ('column_order', f'<i{SIZE_LONG}'),
    ('column_data', f'<i{SIZE_CHAR}'),
])

# 3. Block type 
DT_BLOCK = np.dtype([('block_type', f'<i{SIZE_LONG}')])

# Column name and corresponding size of data (in bytes) 
# from WriteTocisTEMBinaryFile of cistem2/src/core/cistem_parameters.cpp 
HEADER_LIST = {
    POSITION_IN_STACK: INTEGER_UNSIGNED,
    PSI: FLOAT,
    THETA: FLOAT, 
    PHI: FLOAT, 
    X_SHIFT: FLOAT, 
    Y_SHIFT: FLOAT, 
    DEFOCUS_1: FLOAT, 
    DEFOCUS_2: FLOAT, 
    DEFOCUS_ANGLE: FLOAT, 
    PHASE_SHIFT: FLOAT, 
    IMAGE_IS_ACTIVE: INTEGER, 
    OCCUPANCY: FLOAT, 
    LOGP: FLOAT, 
    SIGMA: FLOAT, 
    SCORE: FLOAT, 
    SCORE_CHANGE: FLOAT, 
    PIXEL_SIZE: FLOAT, 
    MICROSCOPE_VOLTAGE: FLOAT, 
    MICROSCOPE_CS: FLOAT, 
    AMPLITUDE_CONTRAST: FLOAT, 
    BEAM_TILT_X: FLOAT, 
    BEAM_TILT_Y: FLOAT, 
    IMAGE_SHIFT_X: FLOAT, 
    IMAGE_SHIFT_Y: FLOAT, 
    BEST_2D_CLASS: INTEGER, 
    BEAM_TILT_GROUP: INTEGER, 
    STACK_FILENAME: FLOAT, # wxString (not supported)
    ORIGINAL_IMAGE_FILENAME: FLOAT, # wxString (not supported)
    REFERENCE_3D_FILENAME: FLOAT, # wxString (not supported)
    PARTICLE_GROUP: INTEGER, 
    ASSIGNED_SUBSET: INTEGER, 
    PRE_EXPOSURE: FLOAT, 
    TOTAL_EXPOSURE: FLOAT, 
    ORIGINAL_X_POSITION: FLOAT, 
    ORIGINAL_Y_POSITION: FLOAT, 
    IMIND: INTEGER, 
    PIND: INTEGER, 
    TIND: INTEGER, 
    RIND: INTEGER, 
    FIND: INTEGER, 
    PSHIFT_X: FLOAT, 
    PSHIFT_Y: FLOAT, 
    PSHIFT_Z: FLOAT, 
    PPSI: FLOAT, 
    PTHETA: FLOAT, 
    PPHI: FLOAT, 
    ORIGINAL_X_POSITION_3D: FLOAT, 
    ORIGINAL_Y_POSITION_3D: FLOAT, 
    ORIGINAL_Z_POSITION_3D: FLOAT, 
    PSCORE: FLOAT, 
    POCC: FLOAT, 
    TSHIFT_X: FLOAT, 
    TSHIFT_Y: FLOAT, 
    TILTANG: FLOAT, 
    TILTAXIS: FLOAT, 
    FSHIFT_X: FLOAT, 
    FSHIFT_Y: FLOAT, 
}

BLOCKS_EXTENDED = [PIND, TIND]

def read_byte_str(f, size: int = 0):
    byte_str = f.read(size) if size > 0 else f.read()
    check_valid(byte_string=byte_str)
    return byte_str

def check_valid(byte_string: str):
    if not byte_string:
        raise Exception("Binary file is broken.") 
    

class Particle:

    """ Class storing particle data (3D sub-volumes)
    """

    def __init__(self, particle_index, shift_x, shift_y, shift_z, psi, theta, phi, x_position_3d, y_position_3d, z_position_3d, score, occ):
        self.particle_index = particle_index
        self.shift_x = shift_x
        self.shift_y = shift_y
        self.shift_z = shift_z
        self.psi = psi
        self.theta = theta
        self.phi = phi
        self.x_position_3d = x_position_3d
        self.y_position_3d = y_position_3d
        self.z_position_3d = z_position_3d
        self.score = score 
        self.occ = occ

    def __str__(self):
        return f"Particle index {self.particle_index}\n\
            Shift = ({self.shift_x}, {self.shift_y}, {self.shift_z})\n\
            Rotation = ({self.psi}, {self.theta}, {self.phi})\n\
            Position = ({self.x_position_3d}, {self.y_position_3d}, {self.z_position_3d})\n\
            Score = {self.score}\n\
            Occ = {self.occ}"
class Tilt:

    """ Class storing tilt data (tilt geometry)
    """
    def __init__(self, tilt_index, region_index, shift_x, shift_y, angle, axis):
        self.tilt_index = tilt_index
        self.region_index = region_index
        self.shift_x = shift_x
        self.shift_y = shift_y
        self.angle = angle
        self.axis = axis

    def __str__(self):
        return f"Tilt index {self.tilt_index}\n\
            Region index = {self.region_index}\n\
            Shift = ({self.shift_x}, {self.shift_y})\n\
            Angle = {self.angle}\n\
            Axis = {self.axis}"

class ExtendedParameters():

    # Headers
    HEADERS_PARTICLES = [PIND, PSHIFT_X, PSHIFT_Y, PSHIFT_Z, PPSI, PTHETA, PPHI, ORIGINAL_X_POSITION_3D, ORIGINAL_Y_POSITION_3D, ORIGINAL_Z_POSITION_3D, PSCORE, POCC]
    HEADERS_TILTS = [TIND, RIND, TSHIFT_X, TSHIFT_Y, TILTANG, TILTAXIS]

    def __init__(self, input_file: str = ""):
        self._input_file: Path = None
        self._particles: dict = {}
        self._tilts: dict = {}
        self._num_columns_particles: int = 0
        self._num_rows_particles: int = 0
        self._num_columns_tilts: int = 0
        self._num_rows_tilts: int = 0
        self._active_columns_particles = []
        self._active_columns_tilts = []

        if input_file.endswith(".cistem"):
            self.from_binary(input_binary=input_file)
        elif input_file.endswith(".star"):
            self.from_star(input_star=input_file)
        else:
            # create the class from scratch (given array and header)
            pass

        self._input_file = Path(input_file).absolute()

    @classmethod
    def from_file(cls, input_file: str): 
        return cls(input_file=input_file)
    

    def from_binary(self, input_binary):
        
        with open(input_binary, "rb") as f:

            for _ in BLOCKS_EXTENDED:

                # 1. read the block type (either particles or tilts data)
                byte_str = read_byte_str(f, size=SIZE_LONG)
                block_type = np.frombuffer(byte_str, dtype=DT_BLOCK)[0][0]

                # 2. read number of columns and rows            
                byte_str = read_byte_str(f, size=SIZE_INT+SIZE_INT)
                num_columns, num_rows = np.frombuffer(byte_str, dtype=DT_DIMS)[0]
            
                # 3. read headers to see which columns are active 
                active_columns = []
                bytes_per_line = 0
                for _ in range(num_columns):
                
                    byte_str = read_byte_str(f, size=SIZE_LONG+SIZE_CHAR)
                    byte_str_order, byte_str_data = np.frombuffer(byte_str, dtype=DT_COLUMN)[0]

                    if byte_str_order in HEADER_LIST:
                        data_type = MAPPING[HEADER_LIST[byte_str_order]]
                        size_data_type, str_data_type = data_type[0], data_type[1]
                        active_columns.append((str(byte_str_order), f'<{str_data_type}{size_data_type}'))
                        bytes_per_line += size_data_type
                    else:
                        raise Exception(f"Binary file contains unrecognized header. Column code = {byte_str_order}")
                    
                assert len(active_columns) > 0, f"No column detected. Binary file might be broken."


                # 4. read the data and parse them into numpy array
                if num_rows > 0:
                    bytes_to_read = num_rows * (bytes_per_line)
                    byte_str = read_byte_str(f, size=bytes_to_read)
                    dt_data = np.dtype(active_columns)
                    data = np.frombuffer(byte_str, 
                                        dtype=dt_data, 
                                        count=num_rows)
                    data = np.array(data.tolist())

                    assert data.ndim == 2, "Data is not 2D" 
                    assert (data.shape[0] == num_rows), f"Number of rows does not match between data and header: {self.data.shape[0]} v.s. {num_rows}"
                    assert (data.shape[1] == num_columns), f"Number of columns does not match between data and header: {self.data.shape[1]} v.s. {num_columns}"
                else:
                    # it is possible that either particle or tilt parameter is missing in the file
                    data = None


                if block_type == PIND:
                    self._num_columns_particles = num_columns
                    self._num_rows_particles = num_rows
                    self._active_columns_particles = active_columns
                    self._particles = self.convert_particles_array_to_dict(data) if data is not None else self._particles

                elif block_type == TIND:
                    self._num_columns_tilts = num_columns
                    self._num_rows_tilts = num_rows
                    self._active_columns_tilts = active_columns
                    self._tilts = self.convert_tilts_array_to_dict(data) if data is not None else self._tilts
        

    def to_binary(self, filename):

        assert filename.endswith(".cistem"), f"Filename of output ({filename}) better has .cistem extension."

        with open(filename, "wb") as f:

            for block_identifier in BLOCKS_EXTENDED:
                    
                # 1. Write block identifier
                byte_str = np.array([(block_identifier)], dtype=DT_BLOCK).tobytes()
                f.write(byte_str)

                if block_identifier == PIND:
                    num_columns = self._num_columns_particles
                    num_rows = self._num_rows_particles
                    active_columns = self._active_columns_particles 
                    data = self.convert_particles_dict_to_array(self._particles)
                    
                elif block_identifier == TIND:
                    num_columns = self._num_columns_tilts
                    num_rows = self._num_rows_tilts
                    active_columns = self._active_columns_tilts
                    data = self.convert_tilts_dict_to_array(self._tilts)

                assert len(active_columns) == data.shape[1], f"Number of columns does not match in the header ({len(active_columns)}) and data ({data.shape[1]})"

                # 2. Write number of columns and rows
                byte_str = np.array([(num_columns, num_rows)], dtype=DT_DIMS).tobytes()
                f.write(byte_str)

                # 3. Write headers
                for col in active_columns:
                    str_data_order, str_data_type = col[0], col[1]
                    bitmask_identifier = int(str_data_order)
                    data_type = HEADER_LIST[bitmask_identifier]
                    byte_str = np.array([(bitmask_identifier, data_type)], dtype=DT_COLUMN).tobytes()
                    f.write(byte_str)
                
                # 4. Write data
                dt_data = np.dtype(active_columns)
                data_with_type = rf.unstructured_to_structured(data, dtype=dt_data)
                f.write(data_with_type.tobytes())
    
    def get_particles(self) -> dict:
        return self._particles
    def get_tilts(self) -> dict:
        return self._tilts

    def get_particle_by_pind(self, pind: int) -> Particle:
        """get_particle_by_pind Get particle parameters by particle index

        Parameters
        ----------
        pind : int
            Particle index

        Returns
        -------
        Particle
            Object containing particle information
        """
        if pind not in self._particles:
            return None
        return self._particles[pind]
    
    def get_tilt_by_tind_rind(self, tind: int, rind: int = 0) -> Tilt:
        """get_tilt_by_tind_rind Get tilt parameters by tilt index and region index

        Parameters
        ----------
        tind : int
            Tilt index
        rind : int
            Region index

        Returns
        -------
        Tilt
            Object containing tilt parameters
        """
        if tind not in self._tilts or rind not in self._tilts[tind]:
            return None
        return self._tilts[tind][rind]

    def get_num_particles(self) -> int:
        return len(self._particles.keys())
    def get_num_tilts(self) -> int:
        return len(self._tilts.keys())
    def get_num_rows_tilts(self) -> int:
        return self._num_rows_tilts
    def get_particle_list(self) -> list:
        particle_list = list(self._particles.keys())
        particle_list.sort()
        return particle_list
    def get_tilt_list(self) -> list:
        tilt_list = list(self._tilts.keys())
        tilt_list.sort()
        return tilt_list
    
    def get_num_clean_particles(self) -> int:
        clean_particles = 0
        for pind in self.get_particle_list():
            particle = self.get_particle_by_pind(pind)
            if particle.occ > 0.0:
                clean_particles += 1
        return clean_particles
    
    def get_input_file(self): 
        # return the filename of input file
        return self._input_file

    def get_index_of_column_particle(self, column_code: int):
        return self.HEADERS_PARTICLES.index(column_code)

    def get_index_of_column_tilt(self, column_code: int):
        return self.HEADERS_TILTS.index(column_code)

    def convert_particles_array_to_dict(self, particles_data: np.ndarray) -> dict:

        assert type(particles_data) == np.ndarray, f"Tilt data type is not Numpy array, it is {type(particles_data)}"

        particles = {}
        
        def build_particle(row):
            particle_index = row[0]
            particle = Particle(particle_index=particle_index, 
                                shift_x=row[1], 
                                shift_y=row[2], 
                                shift_z=row[3], 
                                psi=row[4], 
                                theta=row[5], 
                                phi=row[6], 
                                x_position_3d=row[7], 
                                y_position_3d=row[8], 
                                z_position_3d=row[9], 
                                score=row[10], 
                                occ=row[11])
            
            assert particle_index not in particles, f"Particle index ({int(particle_index)}) appears twice in particle metadata"
            particles[particle_index] = particle

        [build_particle(row) for row in particles_data]

        return particles 
    
    def convert_particles_dict_to_array(self, particles: dict) -> np.ndarray:
        
        assert type(particles), f"Input is not a dictionary. It is {type(particles)}"
        assert len(particles.keys()) == self._num_rows_particles, f"Dictionary does not have the same number of particle. {len(particles.keys())} v.s. {self._num_rows_particles}"

        num_rows = self._num_rows_particles
        num_cols = self._num_columns_particles

        particles_arr = np.zeros((num_rows, num_cols))

        for line_counter, particle_index in enumerate(particles):
            particle = particles[particle_index]
            particles_arr[line_counter, :] = np.array([particle.particle_index,
                                                       particle.shift_x,
                                                       particle.shift_y,
                                                       particle.shift_z,
                                                       particle.psi,
                                                       particle.theta,
                                                       particle.phi,
                                                       particle.x_position_3d,
                                                       particle.y_position_3d,
                                                       particle.z_position_3d,
                                                       particle.score,
                                                       particle.occ])
                                                       


        return particles_arr
    
    def convert_tilts_array_to_dict(self, tilts_data: np.ndarray) -> dict:

        assert type(tilts_data) == np.ndarray, f"Tilt data type is not Numpy array, it is {type(tilts_data)}"

        tilts = {}

        def build_tilt(row):
            tilt_index = row[0]
            region_index = row[1]
            tilt = Tilt(tilt_index=tilt_index, 
                        region_index=region_index, 
                        shift_x=row[2], 
                        shift_y=row[3], 
                        angle=row[4],
                        axis=row[5])
            
            if tilt_index not in tilts:
                tilts[tilt_index] = {}

            assert region_index not in tilts[tilt_index], f"Region index ({int(region_index)}) appears twice in tilt metadata"            
            tilts[tilt_index][region_index] = tilt

        [build_tilt(row) for row in tilts_data]
        
        return tilts
    
    def convert_tilts_dict_to_array(self, tilts: dict) -> np.ndarray:

        assert type(tilts), f"Input is not a dictionary. It is {type(tilts)}"

        num_rows = self._num_rows_tilts
        num_cols = self._num_columns_tilts

        tilts_arr = np.zeros((num_rows, num_cols))

        line_counter = 0
        for tilt_index in tilts:
            for region_index in tilts[tilt_index]:

                tilt = tilts[tilt_index][region_index]
                tilts_arr[line_counter, :] = np.array([tilt.tilt_index,
                                                       tilt.region_index, 
                                                       tilt.shift_x,
                                                       tilt.shift_y,
                                                       tilt.angle,
                                                       tilt.axis])
                                                       
                line_counter += 1

        return tilts_arr

    def set_data(self, particles: dict, tilts: dict):

        assert type(particles), f"Input particles ({type(particles)}) needs to be a dictionary. "
        assert type(tilts), f"Input particles ({type(tilts)}) needs to be a dictionary. "

        # reset the columns 
        self._active_columns_particles.clear()
        self._active_columns_tilts.clear()

        for headers in [self.HEADERS_PARTICLES, self.HEADERS_TILTS]:
            active_columns = []
            for byte_str_order in headers:
                data_type = MAPPING[HEADER_LIST[byte_str_order]]
                size_data_type, str_data_type = data_type[0], data_type[1]
                active_columns.append((str(byte_str_order), f'<{str_data_type}{size_data_type}'))

            if headers[0] == PIND:
                self._active_columns_particles = active_columns.copy()
            elif headers[0] == TIND:
                self._active_columns_tilts = active_columns.copy()

        self._particles = particles
        self._tilts = tilts
        self._num_rows_particles = len(particles.keys())
        self._num_columns_particles = len(self.HEADERS_PARTICLES)
        self._num_rows_tilts = len([True for tilt_index in tilts for region_index in tilts[tilt_index]])
        self._num_columns_tilts = len(self.HEADERS_TILTS)


class Parameters:

    HEADERS = [POSITION_IN_STACK, 
               PSI, 
               THETA, 
               PHI, 
               X_SHIFT, 
               Y_SHIFT, 
               DEFOCUS_1, 
               DEFOCUS_2, 
               DEFOCUS_ANGLE, 
               PHASE_SHIFT, 
               IMAGE_IS_ACTIVE, 
               OCCUPANCY,   # 11
               LOGP, 
               SIGMA, 
               SCORE,   # 14            
               PIXEL_SIZE, 
               MICROSCOPE_VOLTAGE, 
               MICROSCOPE_CS, 
               AMPLITUDE_CONTRAST, 
               BEAM_TILT_X, 
               BEAM_TILT_Y, 
               IMAGE_SHIFT_X, 
               IMAGE_SHIFT_Y, 
               ORIGINAL_X_POSITION,
               ORIGINAL_Y_POSITION,
               IMIND, 
               PIND,    # 26
               TIND, 
               RIND, 
               FIND, 
               FSHIFT_X, 
               FSHIFT_Y
               ]
    
    HEADER_STRS = ["POSITION_IN_STACK", "PSI", "THETA", "PHI", "X_SHIFT", "Y_SHIFT", "DEFOCUS_1", "DEFOCUS_2", "DEFOCUS_ANGLE", "PHASE_SHIFT", "IMAGE_IS_ACTIVE", "OCCUPANCY", "LOGP", "SIGMA", "SCORE", "PIXEL_SIZE", "MICROSCOPE_VOLTAGE", "MICROSCOPE_CS", "APLITUDE_CONTRAST", "BEAM_TILT_X", "BEAM_TILT_Y", "IMAGE_SHIFT_X", "IMAGE_SHIFT_Y", "ORIGINAL_X_POSITION", "ORIGINAL_Y_POSITION", "IMIND", "PIND", "TIND", "RIND", "FIND", "FSHIFT_X", "FSHIFT_Y"]

    def __init__(self, input_file: str = "", extended_input_file: str = ""):
        
        self._input_file: str = ""
        self._data: np.ndarray = None
        self._num_columns: int = -1
        self._num_rows: int = -1
        self._active_columns = []
        self._extended: ExtendedParameters = None

        if input_file.endswith(".cistem"):
            self.from_binary(input_binary=input_file, 
                             extended_binary=extended_input_file)
        else:
            # create the class from scratch (given array and header)
            pass
        
        # TODO this Path object could cause some problem for the string operation
        self._input_file = Path(input_file).absolute().as_posix()

    @classmethod
    def from_file(cls, input_file: str): 
        return cls(input_file=input_file)

    @classmethod
    def merge(cls, input_files: list, input_extended_files: list):
        assert (len(input_files) > 0), "No cistem binary file to merge. " 
        # assert (len(input_extended_files) > 0), "No cistem extended binary file to merge. " 

        merged_parameters = Parameters()

        # Convert binary files into objects 
        parameters = [Parameters.from_file(input_file=file) for file in input_files]
        params = [p.get_data() for p in parameters]
        extended_parameters = [ExtendedParameters.from_file(input_file=file) for file in input_extended_files] if len(input_extended_files) > 0 else []
        params_particles = [p.get_particles() for p in extended_parameters]
        params_tilts = [p.get_tilts() for p in extended_parameters]
        
        # Merge data in array and sort based on the first column
        merged_array = np.vstack(params)
        merged_array = merged_array[np.argsort(merged_array[:, merged_parameters.get_index_of_column(POSITION_IN_STACK)])]

        # Merge extended data in dictionary (particle and tilt parameters)
        merged_extended_parameters = None
        if len(input_extended_files) > 0:
            merged_extended_parameters = ExtendedParameters() 
            particles = dict()
            tilts = dict()
            for particle in params_particles:
                particles.update(particle)
            for tilt in params_tilts:
                for tilt_index in tilt.keys():
                    if tilt_index not in tilts:
                        tilts[tilt_index] = dict()
                    tilts[tilt_index].update(tilt[tilt_index])
 
            merged_extended_parameters.set_data(particles=particles, tilts=tilts)
        
        merged_parameters.set_data(data=merged_array,
                                   extended_parameters=merged_extended_parameters)

        return merged_parameters

    def from_binary(self, input_binary: str, extended_binary: str = ""):
        
        with open(input_binary, "rb") as f:

            # 1. read number of columns and rows            
            byte_str = read_byte_str(f, size=SIZE_INT+SIZE_INT)
            self._num_columns, self._num_rows = np.frombuffer(byte_str, dtype=DT_DIMS)[0]

            # 2. read headers to see which columns are active 
            for _ in range(self._num_columns):
                
                byte_str = read_byte_str(f, size=SIZE_LONG+SIZE_CHAR)
                byte_str_order, byte_str_data = np.frombuffer(byte_str, dtype=DT_COLUMN)[0]

                if byte_str_order in HEADER_LIST:
                    data_type = MAPPING[HEADER_LIST[byte_str_order]]
                    size_data_type, str_data_type = data_type[0], data_type[1]
                    self._active_columns.append((str(byte_str_order), f'<{str_data_type}{size_data_type}'))
                else:
                    raise Exception(f"Binary file contains unrecognized header. Column code = {byte_str_order}")
         
            assert len(self._active_columns) > 0, f"No column detected. Binary file might be broken."

            # 3. read the data and parse them into numpy array
            byte_str = read_byte_str(f)
            dt_data = np.dtype(self._active_columns)
            data = np.frombuffer(byte_str, 
                                 dtype=dt_data, 
                                 count=self.get_num_rows())
            data = np.array(data.tolist())

            # sanity check
            assert data.ndim == 2, "Data is not 2D" 
            assert (data.shape[0] == self.get_num_rows()), f"Number of rows does not match between data and header: {self.data.shape[0]} v.s. {self.get_num_rows()}"
            assert (data.shape[1] == self.get_num_cols()), f"Number of columns does not match between data and header: {self.data.shape[1]} v.s. {self.get_num_cols()}"

            self._data = data

        # 4. Get exteneded data 
        possible_extended = input_binary.replace(".cistem", "_extended.cistem")
        if len(extended_binary) > 0 and Path(extended_binary).exists():
            self._extended = ExtendedParameters.from_file(extended_binary)
        elif Path(possible_extended).exists():
            self._extended = ExtendedParameters.from_file(possible_extended)
 
 
    def to_binary(self, output: str = "", extended_output: str = ""):

        assert (self.get_num_cols() > 0 and self.get_num_rows() > 0), f"Number of columns ({self.get_num_cols()}) and rows ({self.get_num_rows()}) should be larger than 0"
        assert len(self._active_columns) > 0, f"No column detected."
        assert len(self._active_columns) == self.get_data().shape[1], f"Number of columns does not match in the header ({len(self._active_columns)}) and data ({self.get_data().shape[1]})"
        
        if output=="" and self._input_file is not None:
            output = self._input_file

        assert output.endswith(".cistem"), f"Filename of output ({output}) better has .cistem extension."

        with open(output, "wb") as f:
            
            # 1. Write number of columns and rows
            byte_str = np.array([(self.get_num_cols(), self.get_num_rows())], dtype=DT_DIMS).tobytes()
            f.write(byte_str)

            # 2. Write headers
            for col in self._active_columns:
                str_data_order, str_data_type = col[0], col[1]
                bitmask_identifier = int(str_data_order)
                data_type = HEADER_LIST[bitmask_identifier]
                byte_str = np.array([(bitmask_identifier, data_type)], dtype=DT_COLUMN).tobytes()
                f.write(byte_str)
            
            # 3. Write data
            dt_data = np.dtype(self._active_columns)
            data_with_type = rf.unstructured_to_structured(self.get_data(), dtype=dt_data)
            f.write(data_with_type.tobytes())
        
        # 4. generate exteneded data file 
        if self._extended is not None:
            if len(extended_output) > 0:
                self._extended.to_binary(extended_output)
            else:
                possible_extended = output.replace(".cistem", "_extended.cistem")
                self._extended.to_binary(possible_extended)


    def to_star(self, imagesize, image_binning, micrograph_path, filename, global_imagelist, doseRate):
        # convert cistem2 binary to relion conventions star
        OPTICS_HEADER = """
data_optics

loop_ 
_rlnOpticsGroupName #1 
_rlnOpticsGroup #2 
_rlnMicrographOriginalPixelSize #3 
_rlnVoltage #4 
_rlnSphericalAberration #5 
_rlnAmplitudeContrast #6 
_rlnImagePixelSize #7 
_rlnImageSize #8 
_rlnImageDimensionality #9 
"""

        # create optics 
        sample_data = self._data[0]
        image_pixelsize = sample_data[self.get_index_of_column(PIXEL_SIZE)]
        micrograph_pixelsize = image_pixelsize / image_binning
        voltage = sample_data[self.get_index_of_column(MICROSCOPE_VOLTAGE)]
        cs = sample_data[self.get_index_of_column(MICROSCOPE_CS)]
        AC = sample_data[self.get_index_of_column(AMPLITUDE_CONTRAST)]

        PARTICLES_HEADER = """
data_particles

loop_ 
_rlnImageName #1 
_rlnMicrographName #2 
_rlnCoordinateX #3 
_rlnCoordinateY #4 
_rlnAnglePsi #5
_rlnAngleTilt #6 
_rlnAngleRot #7 
_rlnOriginXAngst #8
_rlnOriginYAngst #9 
_rlnDefocusU #10 
_rlnDefocusV #11
_rlnDefocusAngle #12 
_rlnPhaseShift #13 
_rlnOpticsGroup #14 
_rlnGroupNumber #15 
_rlnCtfBfactor #16
_rlnCtfScalefactor #17
_rlnLogLikeliContribution #18 
_rlnRandomSubset #19 
_rlnTiltIndex #20
_rlnGroupName #21"""         
        
        binary_data = pd.DataFrame(self._data, columns=self.HEADER_STRS)
        ptl_index = np.unique(binary_data[["PIND"]].to_numpy().ravel())

        total_ptl = self._data.shape[0]
        length = len(str(total_ptl))
       
        dataset_name = Path(micrograph_path).stem
        image_name = pd.DataFrame([f"{i:0{length}d}@{dataset_name}_stack.mrcs" for i in range(1, total_ptl + 1)], columns=["ImageName"])
        micrograph_name = pd.DataFrame([micrograph_path] * total_ptl, columns=["MicrographName"])
        coords = binary_data[["ORIGINAL_X_POSITION", "ORIGINAL_Y_POSITION"]]
        alignment = binary_data[["PSI", "THETA", "PHI", "X_SHIFT", "Y_SHIFT"]].copy()
        alignment.loc[:, ["X_SHIFT", "Y_SHIFT"]] = -alignment[["X_SHIFT", "Y_SHIFT"]]
        CTF_info = binary_data[["DEFOCUS_1", "DEFOCUS_2", "DEFOCUS_ANGLE", "PHASE_SHIFT"]]
        
        # parse group number
        micrograph_id = np.argwhere(global_imagelist == str(dataset_name).replace(".mrc", ""))[0][0]
        total_micrographs = global_imagelist.shape[0]
        length_m = len(str(total_micrographs))
        length_p = len(str(ptl_index.shape[0]))
        groupdict = { i : f"{micrograph_id:0{length_m}d}_{int(i):0{length_p}d}" for i in ptl_index }
        binary_data["Group"] = binary_data["PIND"].map(groupdict)
        
        # parse the ctf b factor (dose weighting)
        ctf_bfac = np.array( [ (i * doseRate)*(-4) for i in binary_data[["TIND"]].to_numpy().ravel() ] )

        # parse ctfScalefactor
        tilts_dict = self.get_extended_data().get_tilts()
        tind_angle_dict = {int(t): tilts_dict[t][0].angle for t in tilts_dict.keys()} 
        binary_data["Angle"] = binary_data["TIND"].map(tind_angle_dict)
        ctf_scaleFactor = np.array( [ np.cos(np.radians(angle)) for angle in binary_data[["Angle"]].to_numpy().ravel() ] )

        all_other = pd.DataFrame(
            {
                "OpticsGroup": np.array([1] * total_ptl),
                "GroupNumber": binary_data[["Group"]].to_numpy().ravel(), 
                "CtfBfactor": ctf_bfac, 
                "CtfScalefactor": ctf_scaleFactor, 
                "LOGP": -binary_data[["LOGP"]].to_numpy().ravel(),
                "RandomSubset": np.random.randint(1, high=3, size=total_ptl, dtype=int), 
                "TiltIndex": binary_data[["TIND"]].to_numpy().ravel(),
                "GroupName": binary_data[["PIND"]].to_numpy().ravel()
            }
        )

        columns = [image_name, micrograph_name, coords, alignment, CTF_info, all_other]
        star_columns = pd.concat(columns, axis=1)

        star_values = star_columns.to_numpy(dtype=str, copy=True)
        optics_values = f"opticsGroup1     1    {micrograph_pixelsize:0.1f}  {voltage}   {cs:.1f}    {AC:0.2f}  {image_pixelsize:0.2f}   {imagesize} 2 \n"
        star_header = OPTICS_HEADER + optics_values + PARTICLES_HEADER
        np.savetxt(filename, star_values, fmt='%s', header=star_header, delimiter="\t", comments='')
    

    def get_data(self) -> np.ndarray:
        return self._data
    def get_extended_data(self) -> ExtendedParameters:
        return self._extended
    def get_num_rows(self):
        return self._num_rows
    def get_num_cols(self):
        return self._num_columns
    def get_num_frames(self):
        assert (self.get_data() is not None), "No data in Parameters"
        return int(max(self.get_data()[:, self.get_index_of_column(FIND)]) + 1)
    def get_input_file(self): 
        # return the filename of input file
        return self._input_file
    
    def get_index_of_column(self, column_code: int):
        return self.HEADERS.index(column_code)
    
    def set_data(self, data: np.ndarray, extended_parameters: ExtendedParameters = None):

        assert type(data) == np.ndarray, f"Input data type is not Numpy array, it is {type(data)}"
        assert data.ndim == 2, "Input data is not 2D"
        assert type(data[0]) == np.ndarray, f"First row of input data type is not Numpy array, it is {type(data[0])}"
        assert (self.get_data() is None or data.shape[1] == self.get_data().shape[1]), "Input data must have the same number of columns as original data." 
        
        headers = self.HEADERS

        if len(headers) > 0:
            assert len(headers) == data.shape[1], f"Headers ({len(headers)}) do not have the same number of columns in the data ({data.shape[1]}). "
            # check if all the columns exist 
            for column_code in headers:
                assert (column_code in HEADER_LIST), f"{column_code} not in the Header List. "

            # reset the columns 
            self._active_columns.clear()

            for byte_str_order in headers:
                data_type = MAPPING[HEADER_LIST[byte_str_order]]
                size_data_type, str_data_type = data_type[0], data_type[1]
                self._active_columns.append((str(byte_str_order), f'<{str_data_type}{size_data_type}'))

        self._data = data
        self._num_rows = data.shape[0]
        self._num_columns = data.shape[1]
        
        if extended_parameters is not None:
            assert type(extended_parameters) == ExtendedParameters, f"Extended data must be ExtendedParameter class. It is now {type(extended_parameters)}."
            self._extended = extended_parameters
        

    def update_pixel_size(self, pixel_size):
        self.get_data()[:, self.get_index_of_column(PIXEL_SIZE)] = pixel_size

    def update_particle_score(self, tind_range=[0,-1], tiltang_range=[-90, 90]):
        assert (self.get_extended_data()), f"Extended data is not included in the Parameters data structure."
        use_tind: bool = len(tind_range) > 0
        use_tiltang: bool = len(tiltang_range) > 0
        assert (use_tind or use_tiltang), "To compute particle score, you need to either provide range for TIND or TILT_ANGLE"

        if use_tiltang:
            min_angle, max_angle = tiltang_range[0], tiltang_range[1]
            assert (min_angle <= max_angle), f"Min angle ({min_angle}) should be smaller than max angle ({max_angle})."

        particle_parameters = self.get_extended_data().get_particles()
        tilt_parameters = self.get_extended_data().get_tilts()
        data = self.get_data()
        
        col_pind = self.get_index_of_column(PIND)
        col_score = self.get_index_of_column(SCORE)
        col_tind = self.get_index_of_column(TIND)
        col_rind = self.get_index_of_column(RIND)
        particle_scores = dict()
        
        # first build the score list for each particle using array
        def build_particle_scores_from_arr(row):
            pind = row[col_pind]
            score = row[col_score]
            tind = row[col_tind]
            rind = row[col_rind]
            if pind not in particle_scores:
                particle_scores[pind] = list()
            
            # only if the projection falls in the range (first try tind, then tilt angles)
            if use_tind:
                min_tind, max_tind = tind_range[0], tind_range[1]
                if not ((tind < min_tind) or ((tind > max_tind) and (max_tind != -1))):
                    particle_scores[pind].append(score)
            elif use_tiltang:
                tilt_angle = tilt_parameters[tind][rind].angle
                if min_angle <= tilt_angle and tilt_angle <= max_angle:
                    particle_scores[pind].append(score)
        
        [build_particle_scores_from_arr(row) for row in data]

        # update the mean score of particle
        for particle_index in particle_parameters.keys():   
            if particle_index in particle_scores and len(particle_scores[particle_index]) > 0:
                mean_score = np.mean(particle_scores[particle_index])
                particle_parameters[particle_index].score = mean_score 
            else:
                particle_parameters[particle_index].score = -1.0
                particle_parameters[particle_index].occ = 0.0

        self.get_extended_data().set_data(particles=particle_parameters, tilts=tilt_parameters)

    def sync_particle_occ(self, ptl_to_prj=True):
        assert (self.get_extended_data()), "Extended data is not included in the Parameters data structure."
        particle_parameters = self.get_extended_data().get_particles()

        data = self.get_data()

        if ptl_to_prj:
            # update occ of projection with the ones from particle parameters
            def sync_projection_occ(row):
                pind = row[self.get_index_of_column(PIND)]
                if pind in particle_parameters:
                    row[self.get_index_of_column(OCCUPANCY)] = particle_parameters[pind].occ

            [sync_projection_occ(row) for row in data]

            self.set_data(data=data)
        else:
            # update the particles parameters occ from the projection parameters
            df = pd.DataFrame(data, columns=self.HEADER_STRS)
            mean_occ = df.groupby('PIND')['OCCUPANCY'].mean().to_dict()

            for pind, occ in mean_occ.items():
                
                if pind in particle_parameters:
                    particle_parameters[pind].occ = occ

            # Update the extended data structure with modified particles
            self.get_extended_data().set_data(particles=particle_parameters, tilts=self.get_extended_data().get_tilts())
    
    
    def sync_particle_ptlid(self):
        # update the particle ids from projection data after particle cleaning
        assert (self.get_extended_data()), "Extended data is not included in the Parameters data structure."
        extended_parameters = self.get_extended_data()
        particle_parameters = extended_parameters.get_particles()

        data = self.get_data()
        pids = np.unique(data[:, self.get_index_of_column(PIND)])

        for pind in extended_parameters.get_particle_list():
            if not pind in pids:
                del particle_parameters[pind]

        # Update the extended data structure with modified particles
        self.get_extended_data().set_data(particles=particle_parameters, tilts=self.get_extended_data().get_tilts())


    def modify_projdata_by_column(self, col_index, new_value):
        # modify the column values 
        proj_data = self.get_data()
        proj_data[:, col_index] = new_value
        self.set_data(proj_data)
        self.to_binary()
    

    def modify_outliers_in_column(self, col_index, min=None, max=None):
        # modify the column values so that the outliers be min/max

        proj_data = self.get_data()
        if not min is None:
            proj_data[proj_data[:, col_index] <= min, col_index] = min
        if not max is None:
            proj_data[proj_data[:, col_index] >= max, col_index] = max
        
        self.set_data(proj_data)
        self.to_binary()



    def has_frames(self) -> bool:
        assert self.get_data() is not None, "No data in the Parameters data structure."
        frame_indexes = np.unique(self.get_data()[:, self.get_index_of_column(FIND)].astype(int))
        if len(frame_indexes) == 1 and frame_indexes[0] == 0:
            return False
        return True

    def convert_data_to_frames(self, image_alignment: list, parameters: dict, is_spr: bool = True):
        assert (self.get_data() is not None), "Parameters data structure does not have data."
        assert (len(image_alignment) > 0), "Image alignment is not provided."

        num_frames_per_image = -1
        for image in image_alignment:
            num_frames = image.shape[0]
            num_frames_per_image = max(num_frames, num_frames_per_image)
            assert (num_frames == num_frames_per_image), f"Tilted images do not have the same number of frames. "


        prealloc_data = np.zeros((num_frames_per_image * self.get_num_rows(), self.get_num_cols()))
        
        X_SHIFT_COL = self.get_index_of_column(X_SHIFT)
        Y_SHIFT_COL = self.get_index_of_column(Y_SHIFT)
        FSHIFT_X_COL = self.get_index_of_column(FSHIFT_X)
        FSHIFT_Y_COL = self.get_index_of_column(FSHIFT_Y)

        X_POSITION_COL = self.get_index_of_column(ORIGINAL_X_POSITION)
        Y_POSITION_COL = self.get_index_of_column(ORIGINAL_Y_POSITION)

        IMIND_COL = self.get_index_of_column(IMIND)
        PTL_COL = self.get_index_of_column(PIND)
        TIND_COL = self.get_index_of_column(TIND)
        FIND_COL = self.get_index_of_column(FIND)
        
        frame_idxs = np.reshape(
            np.array([i for i in range(num_frames_per_image)]), (1, num_frames_per_image)
        )
    
        ctr = 0

        if is_spr:
            
            PSI_COL = self.get_index_of_column(PSI)
            THEAT_COL = self.get_index_of_column(THETA)
            PHI_COL = self.get_index_of_column(PHI)

            tilt_obj = self.get_extended_data().get_tilts()
            ptl_obj = self.get_extended_data().get_particles()

            """
            for i in frame_idxs[0]:
                if i not in tilt_obj:
                    tilt_obj[i] = {}
                    tilt_obj[i][0] = Tilt(tilt_index= i, 
                                    region_index = 0, 
                                    shift_x = image_alignment[0][:, 4], 
                                    shift_y = image_alignment[0][:, 5], 
                                    angle = 0, 
                                    axis = 0)
            """
                    
        for row in self.get_data():
            
            imind = int(row[IMIND_COL])
            expanded_line = np.tile(row, (num_frames_per_image, 1))
            expanded_line[:, FIND_COL] = frame_idxs[0]
            if is_spr:
                pid = int(row[PTL_COL])
                expanded_line[:, IMIND_COL] = 0
                expanded_line[:, TIND_COL] = 0
                x_err = image_alignment[0][:, 4] - np.round_(image_alignment[0][:, 4])
                y_err = image_alignment[0][:, 5] - np.round_(image_alignment[0][:, 5])
                
                expanded_line[:, X_SHIFT_COL] -= x_err * parameters["scope_pixel"]
                expanded_line[:, Y_SHIFT_COL] -= y_err * parameters["scope_pixel"]
                expanded_line[:, FSHIFT_X_COL] -= x_err * parameters["scope_pixel"]
                expanded_line[:, FSHIFT_Y_COL] -= y_err * parameters["scope_pixel"]

                expanded_line[:, X_POSITION_COL] = expanded_line[:, X_POSITION_COL] - np.round_(image_alignment[0][:, 4])
                expanded_line[:, Y_POSITION_COL] = expanded_line[:, Y_POSITION_COL] - np.round_(image_alignment[0][:, 5])
                
                # TODO: modify extended data
                # # preserve original shift x/y (obtained using normal refine3d) 
                # parlines[:, MICROGRAPH_X_COL] = parlines[:, SHIFTX_COL] 
                # parlines[:, MICROGRAPH_Y_COL] = parlines[:, SHIFTY_COL] 
                
                # # preserve original rotation (obtained using normal refine3d) 
                # parlines[:, PPSI_COL] = - parlines[:, PSI_COL]
                # parlines[:, PTHETA_COL] = - parlines[:, THETA_COL]
                # parlines[:, PPHI_COL] = - parlines[:, PHI_COL]

                ptl_obj[pid].shift_x = - row[X_SHIFT_COL]
                ptl_obj[pid].shift_y = - row[Y_SHIFT_COL]
                ptl_obj[pid].psi = - row[PSI_COL]
                ptl_obj[pid].theta = - row[THEAT_COL]
                ptl_obj[pid].phi = - row[PHI_COL]
                
            else:
                x_err = image_alignment[imind][:, 4] - np.round_(image_alignment[imind][:, 4])
                y_err = image_alignment[imind][:, 5] - np.round_(image_alignment[imind][:, 5])
                
                expanded_line[:, X_SHIFT_COL] -= x_err * parameters["scope_pixel"]
                expanded_line[:, Y_SHIFT_COL] -= y_err * parameters["scope_pixel"]
                expanded_line[:, FSHIFT_X_COL] -= x_err * parameters["scope_pixel"]
                expanded_line[:, FSHIFT_Y_COL] -= y_err * parameters["scope_pixel"]

                expanded_line[:, X_POSITION_COL] = expanded_line[:, X_POSITION_COL] - np.round_(image_alignment[imind][:, 4])
                expanded_line[:, Y_POSITION_COL] = expanded_line[:, Y_POSITION_COL] - np.round_(image_alignment[imind][:, 5])

            prealloc_data[ctr : ctr + num_frames_per_image, :] = expanded_line
            ctr += num_frames_per_image
        
        prealloc_data[:, self.get_index_of_column(POSITION_IN_STACK)] = np.arange(start=1, stop=prealloc_data.shape[0]+1)

        if is_spr:
            self.get_extended_data().set_data(particles=ptl_obj, tilts=tilt_obj)
            ext_parameters = self.get_extended_data()
        else:
            ext_parameters = None

        self.set_data(data=prealloc_data, extended_parameters=ext_parameters)


    def from_parfile(self, parameters, extracted_rows, allboxes, image_name, parfile_name, input_csp_dir, output_dir=".", save_binary=True):

        tilt_parameters = {}
        particle_parameters = {}
        rows = allboxes.shape[0]
        cistem_parameters = np.zeros((rows, 32), dtype='float')

        actual_pixel = float(parameters["scope_pixel"]) * float(parameters["data_bin"])
        voltage = parameters["scope_voltage"]
        cs = parameters["scope_cs"]
        wgh = parameters["scope_wgh"]

        # asign nonzeors:
        cistem_parameters[:, self.get_index_of_column(PIXEL_SIZE)] = actual_pixel
        cistem_parameters[:, self.get_index_of_column(MICROSCOPE_VOLTAGE)] = voltage
        cistem_parameters[:, self.get_index_of_column(MICROSCOPE_CS)] = cs
        cistem_parameters[:, self.get_index_of_column(AMPLITUDE_CONTRAST)] = wgh
        cistem_parameters[:, [self.get_index_of_column(ORIGINAL_X_POSITION), self.get_index_of_column(ORIGINAL_Y_POSITION)]] = allboxes[:, [0, 1]]

        id = np.arange(1, rows + 1)
        
        alignment = extracted_rows[:, 1:6]
        ctf_info = extracted_rows[:, 8:11]

        # image_activity = extracted_rows[:, 7]

        stats = extracted_rows[:, 11:15]
        # imind = (extracted_rows[:, 19]).astype(int) # TODO confirm this is correct
        imind = allboxes[:, 2]
        tilt_index = (extracted_rows[:, 19]).astype(int) # scanord
        particle_index = (extracted_rows[:,  16]).astype(int) # ptlind
        frame_index = (extracted_rows[:, 20]).astype(int)
        # image_shifts = extracted_rows[:, [38, 39]]

        # cistem_parameters[:, self.get_index_of_column(IMAGE_IS_ACTIVE)] = image_activity
        cistem_parameters[:, self.get_index_of_column(IMIND)] = imind
        cistem_parameters[:, self.get_index_of_column(PIND)] = particle_index
        cistem_parameters[:, self.get_index_of_column(TIND)] = tilt_index
        cistem_parameters[:, self.get_index_of_column(FIND)] = frame_index

        cistem_parameters[:, self.get_index_of_column(POSITION_IN_STACK)] = id
        cistem_parameters[:, self.get_index_of_column(PSI) : self.get_index_of_column(DEFOCUS_1)] = alignment
        cistem_parameters[:, self.get_index_of_column(DEFOCUS_1) : self.get_index_of_column(PHASE_SHIFT)] = ctf_info
        cistem_parameters[:, self.get_index_of_column(OCCUPANCY) : self.get_index_of_column(PIXEL_SIZE)] = stats
        # cistem_parameters[:, [self.get_index_of_column(IMAGE_SHIFT_X), self.get_index_of_column(IMAGE_SHIFT_Y)]] =0 # ctf related?

        # parse the tilt dictionary 
        tilt_data = extracted_rows[:, [17, 19, 22, 38, 39]]
        df = pd.DataFrame(tilt_data, columns=["TILTANG", "SCANORD", "AXIS", "M12", "M13"])
        tilt_group = df.groupby('SCANORD')['TILTANG'].mean().to_dict()
        axis = df.groupby('SCANORD')['AXIS'].mean().to_dict()
        image_shifts = df.groupby('SCANORD')[['M12', 'M13']].mean().to_dict()

        for index, angles in tilt_group.items():
            tilt_parameters[int(index)] = {}
            tilt_parameters[int(index)][0] = Tilt(tilt_index=int(index), 
                                                            region_index=0, 
                                                            shift_x=image_shifts['M12'][index], 
                                                            shift_y=image_shifts['M13'][index], 
                                                            angle=angles, 
                                                            axis=axis[index])
            
        if "tomo" in parameters["data_mode"]:

            box3dfile = os.path.join(input_csp_dir, f"{image_name}_boxes3d.txt")
            box3d = np.loadtxt(box3dfile, dtype='str', skiprows=1)
            box3d_clean = box3d[box3d[:, -1] == "Yes"][:, :-1]

            assert box3d_clean.shape[0] >= np.unique(extracted_rows[:, 16]).shape[0], f"boxes {box3d_clean.shape[0]}  not equal to the particle number {np.unique(extracted_rows[:, 16]).shape[0]}"

            for particle_index in np.unique(extracted_rows[:, 16]):
            # for box_info in box3d_clean:
                # particle_index = int(box_info[0])
                box_info = box3d[int(particle_index)]
                this_ptl = extracted_rows[extracted_rows[:, 16]==particle_index]
                if this_ptl.ndim == 1:
                    ppsi = this_ptl[42]
                    ptheta = this_ptl[43]
                    pphi = this_ptl[44]

                    norm0, norm1, norm2 = this_ptl[23:26]
                    axis = this_ptl[22]
                
                    (
                        m00,
                        m01,
                        m02,
                        m03,
                        m04,
                        m05,
                        m06,
                        m07,
                        m08,
                        m09,
                        m10,
                        m11,
                        m12,
                        m13,
                        m14,
                        m15,
                    ) = this_ptl[26:42]

                else:
                    ppsi = this_ptl[0,  42]
                    ptheta = this_ptl[0,  43]
                    pphi = this_ptl[0,  44]

                    norm0, norm1, norm2 = this_ptl[0, 23:26]
                    axis = this_ptl[0, 22]
                    (
                        m00,
                        m01,
                        m02,
                        m03,
                        m04,
                        m05,
                        m06,
                        m07,
                        m08,
                        m09,
                        m10,
                        m11,
                        m12,
                        m13,
                        m14,
                        m15,
                    ) = this_ptl[0, 26:42]

                fp, nm = csp_euler_angles(
                            0,
                            axis,
                            [norm0, norm1, norm2],
                            [
                                m00,
                                m01,
                                m02,
                                m03,
                                m04,
                                m05,
                                m06,
                                m07,
                                m08,
                                m09,
                                m10,
                                m11,
                                0,
                                0,
                                0,
                                1,
                            ],
                            0,
                            [
                                ppsi,
                                ptheta,
                                pphi,
                            ],
                        )
                
                if particle_index not in particle_parameters:            
                    particle_parameters[particle_index] = Particle(particle_index=particle_index, 
                                                                shift_x=nm[3], 
                                                                shift_y=nm[4], 
                                                                shift_z=nm[5], 
                                                                psi=nm[0], 
                                                                theta=nm[1], 
                                                                phi=nm[2], 
                                                                x_position_3d=float(box_info[1]), 
                                                                y_position_3d=float(box_info[2]), 
                                                                z_position_3d=float(box_info[3]), 
                                                                score=float(box_info[4]), 
                                                                occ=100.0)
        else:
            ptl_idx = extracted_rows[:, 16]

            for i, ptlidx in enumerate(ptl_idx):
                particle_index = int(ptlidx)

                # TODO: should use the spa_eular_angles() to get the 3d alignment parameters
                this_row = extracted_rows[i]
                ppsi = this_row[1]
                ptheta = this_row[2]
                pphi = this_row[3]
                shift_x = this_row[4]
                shift_y = this_row[5]
                score = this_row[14]
                occ = this_row[11]

                if particle_index not in particle_parameters:            
                    particle_parameters[particle_index] = Particle(particle_index=particle_index, 
                                                                shift_x = -shift_x, 
                                                                shift_y= -shift_y, 
                                                                shift_z= 0, 
                                                                psi = -ppsi, 
                                                                theta = -ptheta, 
                                                                phi = -pphi, 
                                                                x_position_3d=allboxes[i][0], 
                                                                y_position_3d=allboxes[i][0], 
                                                                z_position_3d= 1, 
                                                                score=score, 
                                                                occ=occ)
    
        self._data = cistem_parameters
        self._extended = ExtendedParameters()
        self._extended.set_data(particles=particle_parameters,
                                tilts=tilt_parameters)
        extended_parameters = self._extended
        self.set_data(data=cistem_parameters, extended_parameters=extended_parameters)
        self.update_particle_score()
        
        if save_binary:
            binary_file = os.path.join(output_dir, image_name + "_" + os.path.basename(parfile_name).split("_")[-2] + ".cistem")
            extended_binary = binary_file.replace(".cistem", "_extended.cistem")
            self.to_binary(binary_file, extended_output=extended_binary)


def merge_star(star_list):

    data_frames = []
    
    # Iterate over each file path in the list
    for file in star_list:
        df = read_star(file)
        data_frames.append(df)

    combined_data = pd.concat(data_frames, ignore_index=True)

    conventional_header = [
    "cisTEMPositionInStack", 
    "cisTEMAnglePsi",
    "cisTEMAngleTheta", 
    "cisTEMAnglePhi",
    "cisTEMXShift", 
    "cisTEMYShift", 
    "cisTEMDefocus1", 
    "cisTEMDefocus2", 
    "cisTEMDefocusAngle",
    "cisTEMPhaseShift", 
    "cisTEMImageActivity", 
    "cisTEMOccupancy", 
    "cisTEMLogP", 
    "cisTEMSigma",
    "cisTEMScore",  
    "cisTEMPixelSize", 
    "cisTEMMicroscopeVoltagekV",
    "cisTEMMicroscopeCsMM", 
    "cisTEMAmplitudeContrast", 
    "cisTEMBeamTiltX", 
    "cisTEMBeamTiltY",
    "cisTEMImageShiftX", 
    "cisTEMImageShiftY", 
    "cisTEMOriginalXPosition", 
    "cisTEMOriginalYPosition", 
    "cisTEMImageIndex", 
    "cisTEMParticleIndex",
    "cisTEMTiltIndex", 
    "cisTEMRegionIndex", 
    "cisTEMFrameIndex", 
    "cisTEMFrameShiftX", 
    "cisTEMFrameShiftY"]

    data = combined_data[conventional_header].to_numpy()

    return data
        
def read_star(star_file):     
    # Open the file and skip all comment lines starting with '#'
    with open(star_file, 'r') as file:
        # Skip lines until the header
        for line in file:
            if line.strip().lower() == 'data_':
                break
        # Skip 'loop_' line
        next(file)
        
        # Read header columns
        columns = []
        for line in file:
            if line.startswith('#'):
                break
            if line.startswith('_'):
                columns.append(line.split()[0][1:])

        data = pd.read_csv(file, sep=r'\s+', names=columns, comment='#')

    return data


def initialize_parameters_binary(): 

    data = np.ones((100, 32))
    # data = np.random.rand(100, 30)

    new = Parameters()
    new.set_data(data=data)
    new.to_binary(filename="fresh.cistem")

    return 

def initialize_extended_parameters_binary():

    new = ExtendedParameters()    
    particles_arr = np.random.rand(10, 12)
    particles_arr[:, 0] = np.array([i for i in range(10)])
    tilts_arr = np.random.rand(100, 6)
    tilts_arr[:, 0] = np.array([i for i in range(100)])
    tilts_arr[:, 1] = np.array([i for i in range(100)])

    particles = new.convert_particles_array_to_dict(particles_arr)
    tilts = new.convert_tilts_array_to_dict(tilts_arr)
    
    new.set_data(particles=particles, tilts=tilts)
    new.to_binary(filename="extended.cistem")

    return 


def merge_all_binary_with_filmid(binary_list, read_extend=False, intact=False, imagelist=None):

    # merge all the projection binary to generate single array updating film id
    film_ind = 0
    dataset_array_list = []
    tiltangle_dict = {}
    particle_dict = {}
    
    if len(binary_list) < 100:
        disable = True
    else:
        logger.info(f"Merging {len(binary_list):,} parameter files")
        disable = False
    with tqdm(desc="Progress", total=len(binary_list), file=TQDMLogger(), disable=disable) as pbar:
        for par_binary in binary_list:
            # ext_binary = par_binary.replace(".cistem", "_extend.cistem")

            # read parameters from file
            all_parameters = Parameters.from_file(par_binary)

            # figure out column numbers
            col_film = all_parameters.get_index_of_column(IMAGE_IS_ACTIVE)
            col_score = all_parameters.get_index_of_column(SCORE)
            col_index = all_parameters.get_index_of_column(POSITION_IN_STACK)

            # get data as numpy array
            image_para_array = all_parameters.get_data()

            image_name = Path(par_binary).name.split("_r0")[0]
            if imagelist is not None and image_name not in imagelist:
                logger.warning(
                    f"Micrograph {image_name} from {par_binary} not in imagelist; skipping"
                )
                pbar.update(1)
                continue
            if imagelist is not None:
                film_ind = imagelist.index(image_name)
            
            # set new film number
            image_para_array[:, col_film] = film_ind

            # add modified data for merging later
            dataset_array_list.append(image_para_array)
            
            if read_extend:
                ext_obj = all_parameters.get_extended_data()
                if not intact:
                    # only save unique tilt index id keys
                    tilts_dict = ext_obj.get_tilts()
                    tiltangle_dict.update(tilts_dict)
                else:
                    tiltangle_dict[image_name] = ext_obj.get_tilts()

                ptl_dict = ext_obj.get_particles()
                particle_dict[image_name] = ptl_dict

            if imagelist is None:
                film_ind += 1
            pbar.update(1)

    if not dataset_array_list:
        raise Exception("No cistem parameter files matched the imagelist")

    par_data = np.vstack(dataset_array_list)

    if read_extend:
        return par_data, tiltangle_dict, particle_dict
    else:
        return par_data