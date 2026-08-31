===========
Conventions
===========

Orientations
------------
Orientations (rlnAngleRot, rlnAngleTilt, rlnAnglePsi) in a STAR file rotate the reference into observations (i.e. particle image), while translations (rlnOriginXAngstrom and rlnOriginYAngstrom) shifts observations into the reference projection. For developers, a good starting point for code reading is ObservationModel::predictObservation() in the src/jaz/obs_model.cpp.

In compliance with the Heymann, Chagoyen and Belnap (2005) standard relion uses a right-handed coordinate system with orthogonal axes X, Y and Z, where right-handed rotations are called positive, and Euler angles are defined as:

The first rotation is called normX and is around the Z-axis.

The second rotation is called normY and is around the new Y-axis.

The third rotation is called normZ and is around the new Z axis

As such, nextpyp uses the same Euler angles as XMIPP, SPIDER and FREALIGN.

