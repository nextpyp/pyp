"""Physical geometry for fresh NextPYP tomography exports and first M import.

Column vectors use the native tomogram/reference basis and Angstrom. RELION
and converted first-M cameras are P = H W H, H = diag(1, 1, -1), where W is
the original Warp camera. Original Warp 2D crops receive H r instead of r.
This adapter does not convert learned M corrections or native CSP geometry.
"""

import xml.etree.ElementTree as ET

import numpy as np

from pyp.analysis.geometry import relion_rotation_matrix


def centered_native_position(pick, pick_angpix, dimensions, coordinate_angpix):
    """Center a fractional native pick using its own grid extent (XYZ)."""
    return (np.asarray(pick, dtype=float) * float(pick_angpix)
            - np.asarray(dimensions, dtype=float) * float(coordinate_angpix) / 2)


WARP_REFLECTION = np.diag([1.0, 1.0, -1.0])
# Mirror of a template along X, as WarpTools --template_flip applies it.
WARP_TEMPLATE_FLIP = np.diag([-1.0, 1.0, 1.0])
# pyp box/spk XYZ is (x, y, thickness); the .rec file (and pytom) index frame is
# (x, thickness, y): file = SWAP_YZ @ box (IMOD ``imodtrans -Y``).
SWAP_YZ = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])

# Two candidate Warp frames, chosen per tilt-series by correlating volumes:
#   mirrored=True:  warp = H box (the convention of the Warp particle export);
#                   file = SWAP_YZ @ H @ warp is a rotation, so hands agree.
#   mirrored=False: warp = box; file = SWAP_YZ @ warp is a reflection, so Warp's
#                   tomogram has the opposite hand and the template must be flipped.


def warp_to_rec_file_matrix(mirrored=True):
    """Map centered Warp volume XYZ to centered pyp .rec file XYZ."""
    return SWAP_YZ @ WARP_REFLECTION if mirrored else SWAP_YZ.copy()


def warp_hand_matches_rec(mirrored=True):
    """True when Warp's tomogram has the same hand as pyp's .rec."""
    return np.linalg.det(warp_to_rec_file_matrix(mirrored)) > 0


def warp_matching_to_native_pick(coords, warp_dimensions, warp_pixel, tomo_dimensions,
                                 pick_angpix, coords_angpix=None, mirrored=True):
    """Warp matching XYZ -> pyp box voxels (inverse of the export transform when mirrored).

    ``coords`` are Warp matching STAR coordinates, normalized to [0, 1] of the
    Warp volume when ``coords_angpix`` is None, otherwise in pixels of that size.
    ``tomo_dimensions`` is the native binned tomogram (pkl ``tomo``) in which pyp
    box/spk picks live, sampled at ``pick_angpix``. Both volumes share a centre.
    """
    coords = np.atleast_2d(np.asarray(coords, dtype=float))
    extent = np.asarray(warp_dimensions, dtype=float) * float(warp_pixel)
    if coords_angpix is None:
        angstrom = coords * extent
    else:
        angstrom = coords * float(coords_angpix)
    sign = np.diag(WARP_REFLECTION) if mirrored else np.ones(3)
    centered = (angstrom - extent / 2) * sign
    return np.asarray(tomo_dimensions, dtype=float) / 2 + centered / float(pick_angpix)


def warp_matching_coords_are_normalized(coords):
    """Warp template matching writes coordinates as fractions of the volume."""
    coords = np.asarray(coords, dtype=float)
    return coords.size > 0 and bool(np.all((coords >= -1e-6) & (coords <= 1 + 1e-6)))


def warp_matching_to_rec_file_angles(angles, mirrored=True):
    """Map Warp-frame RELION Eulers to the .rec file frame pytom normals use.

    RELION/Warp Euler matrices rotate the reference into the particle. With M
    the Warp->file map: same hand, pose M R; opposite hand, Warp matched the
    X-flipped template F, and the pose of the original template is M R F.
    Poses refer to the user's template (or its mirror if they asked to flip).
    """
    from pyp.analysis.geometry import relion_angles_from_matrix

    matrix = warp_to_rec_file_matrix(mirrored)
    right = np.eye(3) if warp_hand_matches_rec(mirrored) else WARP_TEMPLATE_FLIP
    angles = np.atleast_2d(np.asarray(angles, dtype=float))
    out = np.empty((len(angles), 3), dtype=float)
    for index, (rot, tilt, psi) in enumerate(angles[:, :3]):
        out[index] = relion_angles_from_matrix(
            matrix @ relion_rotation_matrix(rot, tilt, psi) @ right
        )
    return out


def warp_volume_to_rec_file(volume, mirrored=True):
    """Resample a Warp (wz, wy, wx) array into pyp's .rec file (y, thickness, x) order.

    mirrored: file[fz, fy, fx] = warp[nz - 1 - fy, fz, fx]; otherwise warp[fy, fz, fx].
    """
    volume = np.asarray(volume)
    return np.ascontiguousarray(np.transpose(volume[::-1] if mirrored else volume, (1, 0, 2)))


def rec_file_to_warp_volume(volume, mirrored=True):
    """Inverse of ``warp_volume_to_rec_file``: pyp .rec array -> Warp (wz, wy, wx) array."""
    volume = np.transpose(np.asarray(volume), (1, 0, 2))
    return np.ascontiguousarray(volume[::-1] if mirrored else volume)


def warp_coordinate_grid(settings_path):
    """Return the common Warp volume dimensions (pixels) and sampling (Å)."""
    root = ET.parse(settings_path).getroot()
    names = ("DimensionsX", "DimensionsY", "DimensionsZ", "PixelSize")
    values = [float(root.find(f".//Param[@Name='{name}']").get("Value")) for name in names]
    if not np.all(np.isfinite(values)) or min(values) <= 0:
        raise ValueError(f"Invalid Warp coordinate grid in {settings_path}")
    return np.array(values[:3]), values[3]


def coordinate_grids_match(dimensions, pixel_size, other_dimensions, other_pixel_size):
    """Compare coordinate dimensions (pixels) and sampling (Å) consistently.

    Use absolute tolerances: a large grid must not relax the sampling check.
    """
    return (np.allclose(dimensions, other_dimensions, atol=1e-6, rtol=0)
            and np.isclose(pixel_size, other_pixel_size, atol=1e-7, rtol=0))


def warp_ctf_uv(root):
    """Read serialized central U/V in Å from Warp's mean/full-spread µm grids."""
    mean = np.array([float(n.get("Value")) for n in root.findall("GridCTF/Node")]) * 10000
    spread = np.array([float(n.get("Value")) for n in root.findall("GridCTFDefocusDelta/Node")]) * 10000
    return np.column_stack([mean + spread / 2, mean - spread / 2])


def relion_particle_pose(columns, row):
    """Return refined center r (Å) and full basis Q from a RELION 5 row.

    r = centered_coordinate - S @ origin, Q = S @ A. S is the optional
    subtomogram preorientation; A is the required ordinary particle rotation.
    Pixel origins are ambiguous here and must be converted by their producer.
    """
    values = dict(zip(columns, row))
    ordinary = ["rlnAngle" + axis for axis in ("Rot", "Tilt", "Psi")]
    centered = ["rlnCenteredCoordinate" + axis + "Angst" for axis in "XYZ"]
    missing = [name for name in ordinary + centered if name not in values]
    if missing:
        raise ValueError(f"RELION particle is missing required pose fields: {missing}")
    sub = ["rlnTomoSubtomogram" + axis for axis in ("Rot", "Tilt", "Psi")]
    if any(name in values for name in sub) and not all(name in values for name in sub):
        raise ValueError("Incomplete subtomogram Euler triplet")
    if any("rlnOrigin" + axis in values for axis in "XYZ"):
        raise ValueError("Pixel origin columns require conversion to Angstrom")
    s = relion_rotation_matrix(*[float(values.get(name, 0)) for name in sub])
    a = relion_rotation_matrix(*[float(values[name]) for name in ordinary])
    origin = np.array([float(values.get("rlnOrigin" + axis + "Angst", 0))
                       for axis in "XYZ"])
    r = np.array([float(values[name]) for name in centered]) - s @ origin
    q = s @ a
    if not np.all(np.isfinite(r)) or not np.all(np.isfinite(q)):
        raise ValueError("RELION particle pose must be finite")
    return r, q


def _warp_movement(root, tag, count):
    grid = root.find(tag)
    if grid is None:
        return np.zeros(count)
    if int(grid.get("Width", 1)) != 1 or int(grid.get("Height", 1)) != 1:
        raise ValueError(f"Fresh geometry does not support spatial {tag}")
    depth = int(grid.get("Depth", 1))
    nodes = grid.findall("Node")
    if depth not in (1, count) or len(nodes) != depth:
        raise ValueError(f"{tag} requires unsupported temporal interpolation")
    values = np.empty(depth)
    indices = [int(node.get("Z", 0)) for node in nodes]
    if sorted(indices) != list(range(depth)):
        raise ValueError(f"{tag} has missing or duplicate temporal nodes")
    for index, node in zip(indices, nodes):
        values[index] = float(node.get("Value"))
    return np.repeat(values, count) if depth == 1 else values


def read_warp_geometry(path):
    """Return (P[N,3,3], image_offset[N,2] in Å, inverted) from fresh XML.

    Offsets are relative to the loaded full-image center and include stage
    movement. Only rigid cameras, zero local corrections and constant-spatial
    movement (one node or one per tilt) are supported.
    """
    root = ET.parse(path).getroot()
    for tag in ("GridAngleX", "GridAngleY", "GridAngleZ",
                "GridVolumeWarpX", "GridVolumeWarpY", "GridVolumeWarpZ"):
        if any(float(node.get("Value")) != 0 for node in root.findall(tag + "/Node")):
            raise ValueError(f"Fresh geometry requires zero {tag}: {path}")
    mag = np.fromstring(root.get("MagnificationCorrection", "1,0,0,1"), sep=",")
    if mag.shape != (4,) or not np.allclose(mag, [1, 0, 0, 1], atol=1e-7, rtol=0):
        raise ValueError(f"Fresh geometry requires identity magnification: {path}")

    angles = np.fromstring(root.findtext("Angles", ""), sep=" ")
    if not len(angles):
        raise ValueError(f"No tilt angles in {path}")
    count = len(angles)
    arrays = [np.fromstring(root.findtext(tag, ""), sep=" ")
              for tag in ("AxisAngle", "AxisOffsetX", "AxisOffsetY")]
    if any(len(array) != count for array in arrays):
        raise ValueError(f"Tilt/axis/offset counts disagree in {path}")
    axes, offset_x, offset_y = arrays
    level_x = np.radians(float(root.get("LevelAngleX", 0)))
    level_y = float(root.get("LevelAngleY", 0))
    # Warp's RotateX has the opposite sign to the usual active X rotation.
    rx = np.array([[1, 0, 0], [0, np.cos(level_x), np.sin(level_x)],
                   [0, -np.sin(level_x), np.cos(level_x)]])
    h = np.diag([1., 1., -1.])
    cameras = np.array([h @ relion_rotation_matrix(0, tilt + level_y, -axis) @ rx @ h
                        for tilt, axis in zip(angles, axes)])
    offsets = np.column_stack([offset_x - _warp_movement(root, "GridMovementX", count),
                               offset_y - _warp_movement(root, "GridMovementY", count)])
    if not np.all(np.isfinite(cameras)) or not np.all(np.isfinite(offsets)):
        raise ValueError(f"Nonfinite Warp geometry in {path}")
    inverted = root.get("AreAnglesInverted", "False").lower() == "true"
    return cameras, offsets, inverted


def ctf_at_tomogram_center(fitted_uv, camera, image_offset, specimen_height,
                           depth_sign, fit_image_position):
    """Transfer original fitted U/V (Å) from an image ray to the tomo center.

    The estimated specimen plane is z=specimen_height in centered native Å.
    image_offset and fit_image_position are in the same image frame (Å).
    D(q)=depth_sign*camera[2]@q; depth_sign is RELION hand, -1 or +1.
    Apply once to original fits, before Warp CTF premultiplication.
    """
    camera = np.asarray(camera, dtype=float)
    fitted_uv = np.asarray(fitted_uv, dtype=float)
    offset = np.asarray(image_offset, dtype=float)
    fit = np.asarray(fit_image_position, dtype=float)
    height = float(specimen_height)
    if camera.shape != (3, 3) or fitted_uv.shape != (2,):
        raise ValueError("Expected a 3x3 camera and two fitted U/V values")
    if offset.shape != (2,) or fit.shape != (2,) or depth_sign not in (-1, 1):
        raise ValueError("Expected two image coordinates and depth sign -1 or +1")
    if not all(np.all(np.isfinite(value)) for value in
               (camera, fitted_uv, offset, fit, height)):
        raise ValueError("CTF reference geometry and defocus must be finite")
    if np.linalg.cond(camera[:2, :2]) > 1e12:
        raise ValueError("Fit-center ray does not reliably intersect the specimen plane")
    reference = np.empty(3)
    reference[2] = height
    reference[:2] = np.linalg.solve(camera[:2, :2], fit - offset - camera[:2, 2] * height)
    return fitted_uv - depth_sign * (camera[2] @ reference)


def initial_native_image_positions(original_xy, shifts_angst, pixel, producer_bin):
    """Decode initial-producer floor errors into continuous raw-image pixels.

    Initial coordinates store O=floor(t), shift=(O-t)*pixel*producer_bin.
    This is not the convention of learned cisTEM shifts.
    """
    return np.asarray(original_xy, dtype=float) - np.asarray(shifts_angst) / (pixel * producer_bin)


def initial_native_particle_position(position, shifts_pixels, producer_bin):
    """Decode the initial TXT producer's recentered 3D position, in native pixels.

    That producer stores C=pick+B*t and shift=-t, while its image projections
    use pick+t. Thus the projected center is C+(B-1)*shift. These stored shifts
    are native pixels, unlike learned cisTEM shifts in Angstrom. The initial
    export validator must verify this convention against every image row.
    """
    position = np.asarray(position, dtype=float)
    shifts = np.asarray(shifts_pixels, dtype=float)
    if (position.shape != (3,) or shifts.shape != (3,)
            or not np.isfinite([*position, *shifts, producer_bin]).all()
            or producer_bin < 1):
        raise ValueError("Invalid initial native particle position, shifts or producer bin")
    return position + (producer_bin - 1) * shifts
