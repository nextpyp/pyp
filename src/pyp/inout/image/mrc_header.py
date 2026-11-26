"""MRC header parsing and section reads, with no dependencies beyond numpy.

This is the part of mrc.py that tools needing a fast start can load on its own:
importing mrc.py itself pulls in the rest of pyp. mrc.py re-exports everything
here, so `mrc.parseHeader` and friends are unchanged.

The parsing code came from tiltpicker/pyami/mrc.py (Leginon, The Scripps
Research Institute); see mrc.py for the license notice.
"""

import sys

import numpy

TIFF_MAGICS = (b"II*\x00", b"MM\x00*")


def looks_like_tiff(headerbytes):
    """True when the first bytes are a classic TIFF little- or big-endian magic."""
    return headerbytes[:4] in TIFF_MAGICS


## mapping of MRC mode to numpy type
mrc2numpy = {
    0: numpy.uint8,
    1: numpy.int16,
    2: numpy.float32,
    # 	3:  complex made of two int16.  No such thing in numpy
    #     however, we could manually build a complex array by reading two
    #     int16 arrays somehow.
    4: numpy.complex64,
    6: numpy.uint16,  # according to UCSF
    12: numpy.float16,  # MRC2014 / RELION --float16
    101: numpy.uint8,  # s4-bit format support
}

## structure of the image 2000 MRC header
## This is a sequence of fields where each field is defined by a sequence:
##  (name, type, default, length)
##    length is only necessary for strings
##    type can be one of: 'int32', 'float32', 'string'
header_fields = (
    ("nx", "int32"),
    ("ny", "int32"),
    ("nz", "int32"),
    ("mode", "int32"),
    ("nxstart", "int32"),
    ("nystart", "int32"),
    ("nzstart", "int32"),
    ("mx", "int32"),
    ("my", "int32"),
    ("mz", "int32"),
    ("xlen", "float32"),
    ("ylen", "float32"),
    ("zlen", "float32"),
    ("alpha", "float32"),
    ("beta", "float32"),
    ("gamma", "float32"),
    ("mapc", "int32"),
    ("mapr", "int32"),
    ("maps", "int32"),
    ("amin", "float32"),
    ("amax", "float32"),
    ("amean", "float32"),
    ("ispg", "int32"),
    ("nsymbt", "int32"),
    ("extra", "string", 100),
    ("xorigin", "float32"),
    ("yorigin", "float32"),
    ("zorigin", "float32"),
    ("map", "string", 4),
    ("byteorder", "int32"),
    ("rms", "float32"),
    ("nlabels", "int32"),
    ("label0", "string", 80),
    ("label1", "string", 80),
    ("label2", "string", 80),
    ("label3", "string", 80),
    ("label4", "string", 80),
    ("label5", "string", 80),
    ("label6", "string", 80),
    ("label7", "string", 80),
    ("label8", "string", 80),
    ("label9", "string", 80),
)


def isSwapped(headerbytes):
    """
Detect byte order (endianness) of MRC file based on one or more tests on
the header data.
	"""
    # The stamp is a byte sequence, not an integer in the file's byte order.
    stamp = headerbytes[212:216]
    if stamp[:2] in (b"\x44\x44", b"\x44\x41"):
        stampswapped = sys.byteorder != "little"
    elif stamp[:2] == b"\x11\x11":
        stampswapped = sys.byteorder != "big"
    elif stamp == b"\x00\x00\x44\x44":
        # Files written by older little-endian versions of this module.
        stampswapped = sys.byteorder != "little"
    else:
        stampswapped = None

    mode = numpy.frombuffer(headerbytes[12:16], dtype="int32", count=1)
    native_valid = mode[0] in mrc2numpy
    swapped_valid = mode.byteswap()[0] in mrc2numpy
    if native_valid and swapped_valid:
        # Mode 0 has the same bytes in either order; use a recognized stamp.
        return stampswapped if stampswapped is not None else False
    if native_valid:
        modeswapped = False
    elif swapped_valid:
        modeswapped = True
    else:
        modeswapped = None

    if stampswapped is None:
        return modeswapped
    if modeswapped is None or modeswapped == stampswapped:
        return stampswapped
    return None


def parseHeader(headerbytes):
    """
Parse the 1024 byte MRC header into a header dictionary.
	"""
    if looks_like_tiff(headerbytes):
        raise ValueError(
            "File is TIFF, not MRC. Convert with IMOD newstack before calling mrc.read()."
        )

    ## header is comprised of int32, float32, and text labels.
    itype = numpy.dtype("int32")
    ftype = numpy.dtype("float32")

    ## check if data needs to be byte swapped
    swapped = isSwapped(headerbytes)
    if swapped:
        itype = itype.newbyteorder()
        ftype = ftype.newbyteorder()

    ## Convert 1k header into both floats and ints to make it easy
    ## to extract all the info.
    ## Only convert first 224 bytes into numbers because the
    ## remainder of data are text labels
    headerarray = {}
    headerarray["float32"] = numpy.fromstring(headerbytes, dtype=ftype, count=224)
    headerarray["int32"] = numpy.fromstring(headerbytes, dtype=itype, count=224)

    ## fill in header dictionary with all the info
    newheader = {}
    pos = 0

    for field in header_fields:
        name = field[0]
        type = field[1]
        if type == "string":
            length = field[2]
            newheader[name] = headerbytes[pos : pos + length]
        else:
            length = 4
            word = int(pos / 4)
            newheader[name] = headerarray[type][word]
        pos += length

    ## Save some numpy specific info (not directly related to MRC).
    ## numpy dtype added to header dict because it includes both the
    ## basic type (from MRC "mode") and also the byte order, which has
    ## been determined independent from the byte order designation in the
    ## header, which may be invalid.  This allows the data to be read
    ## properly.  Also figure out the numpy shape of the data from dimensions.
    mode = newheader["mode"]
    if mode not in mrc2numpy:
        raise ValueError(
            f"Unrecognized MRC mode {mode}. Convert non-MRC images with IMOD newstack before calling mrc.read()."
        )
    dtype = numpy.dtype(mrc2numpy[mode])
    if swapped:
        dtype = dtype.newbyteorder()
    newheader["dtype"] = dtype
    if newheader["nz"] > 1:
        ## 3D data
        shape = (newheader["nz"], newheader["ny"], newheader["nx"])
    elif newheader["ny"] > 1:
        ## 2D data
        shape = (newheader["ny"], newheader["nx"])
    else:
        ## 1D data
        shape = (newheader["nx"],)
    newheader["shape"] = shape

    return newheader


# IMOD marks its files with this value at byte 152, followed by a flags word
# whose lowest bit says the bytes of a mode 0 file are signed.
_IMOD_STAMP = 1146047817


def data_offset(header):
    """Where the first section starts: past the header and any extended header."""
    return 1024 + int(header["nsymbt"])


def section_dtype(header):
    """The numpy dtype to read sections with, byte order included.

    parseHeader reports mode 0 as unsigned, which is how the rest of pyp reads
    it. A mode 0 file can hold signed bytes instead: IMOD writes them that way
    and says so in its flags, and MRC2014 defines the mode as signed. Reading
    those as unsigned wraps every negative value to the top of the range, so
    this returns int8 when the file says, or its recorded minimum shows, that
    the bytes are signed.
    """
    mode = int(header["mode"])
    if mode == 101:
        raise ValueError("4-bit MRC data (mode 101) is not supported")
    dtype = numpy.dtype(header["dtype"])
    if mode == 0:
        extra = header["extra"]
        stamp, flags = extra[56:60], extra[60:64]
        for order in ("little", "big"):
            if int.from_bytes(stamp, order) == _IMOD_STAMP:
                signed = bool(int.from_bytes(flags, order) & 1)
                return numpy.dtype(numpy.int8 if signed else numpy.uint8)
        if float(header["amin"]) < 0:
            return numpy.dtype(numpy.int8)
    return dtype


def read_section(f, header, index, row_start=0, row_count=None):
    """Read rows of one section from an open MRC file, without touching the rest.

    `f` is a file opened in binary mode and `header` is what parseHeader
    returned for it. Returns a (rows, nx) array in the file's own data type;
    all of the section's rows unless `row_start` and `row_count` say otherwise.
    Raises ValueError when the request is outside the file or the file ends early.
    """
    nx, ny, nz = int(header["nx"]), int(header["ny"]), max(1, int(header["nz"]))
    if nx <= 0 or ny <= 0:
        raise ValueError(f"MRC header has no image data ({nx} x {ny})")
    if not 0 <= index < nz:
        raise ValueError(f"section {index} is outside the file's {nz} sections")
    if row_count is None:
        row_count = ny - row_start
    if row_start < 0 or row_count < 0 or row_start + row_count > ny:
        raise ValueError(f"rows {row_start}..{row_start + row_count} are outside the image's {ny} rows")

    dtype = section_dtype(header)
    f.seek(data_offset(header) + (index * ny + row_start) * nx * dtype.itemsize)
    data = numpy.fromfile(f, dtype, row_count * nx)
    if data.size != row_count * nx:
        raise ValueError("MRC file ends before the data its header describes")
    return data.reshape(row_count, nx)
