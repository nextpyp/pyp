=====================
ArtiaX visualization
=====================

Use this path when you want particles and a map placed back into a tomogram in `ChimeraX <https://www.cgl.ucsf.edu/chimerax/>`_ using the `ArtiaX <https://github.com/FrangakisLab/ArtiaX>`_ plugin.
``nextPYP`` writes the files ChimeraX/ArtiaX needs.

Download files
--------------

First, you need to download the following files to your local computer:

- Tomogram reconstruction (``*.rec``)
- Refined map (``*.mrc``)
- Corresponding particle orientations (``*.star``)

You can get these files from ``nextPYP`` as follows:

- Go to the :bdg-secondary:`Pre-processing` block, open **View** → **Tilt Series**, then the ``Tomogram`` nested tab. The viewer opens on the last tilt-series, so search for the one you want and check that its name is the label above the display. Download the ``.rec`` file by clicking on the gray/green badge
- Go to a refinement block (:bdg-secondary:`3D refinement`, :bdg-secondary:`Particle refinement`, or Relion/M-core as appropriate), open **Reconstruction**, and download the ``Cropped Map``
- In the same block, open **Metadata**, type the name of the tilt-series in the box and click :bdg-primary:`Search`. Download the corresponding ``.star`` file by clicking on the gray/green badge

Display in ChimeraX
-------------------

- Open ChimeraX (we assume the ArtiaX plugin is already installed)
- Open the tomogram file ``tilt_series_name.rec``
- Run the following commands in the ChimeraX shell:
   - ``volume permuteAxes #1 xzy``
   - ``volume flip #2 axis z``
- Go to the ArtiaX tab and ``Launch`` the plugin
- In the **Tomograms** section (main ArtiaX panel on the left), select model #3 (permuted z flip) from the ``Add Model`` dropdown menu and click ``Add!``
- Go to the ArtiaX options panel on the right, and set the ``Pixel Size`` for the **Current Tomogram** to the binned pixel size (10.8 for the EMPIAR-10164 tutorial) and click ``Apply``
- From the **Particles List** section (main ArtiaX panel on the left), select ``Open List ...`` and browse to the location of the ``.star`` file
- Go to the ArtiaX options panel on the right, select the **Select/Manipulate** tab and set the ``Origin`` of the ``Pixelsize Factors`` to the unbinned pixel size of the data (1.35 for the EMPIAR-10164 tutorial). This also sets the marker radius to 4 × that value (about 5 Å here), which is invisible on the tomogram: raise **Marker Radius** (about 40 Å for EMPIAR-10164) and **Axes Size** until the particles are visible
- In the **Volume Viewer** tab, change the display from *tilted slab* to *plane*
- From the **Geometric Models** section (main ArtiaX panel on the left), go to ``Open Geomodel ...`` and select the refined map. You can instead open the cropped map in ChimeraX and attach it, as below
- Go to the ArtiaX options panel on the right, in the **Visualization** tab, set the ``Use Model`` from the dropdown menu to the refined map and click ``Attach Model``
- From the **Color Settings** section, select ``Colormap`` and choose ``rlnLogLikeliContribution``. ``nextPYP`` writes that column; the longer name ``rlnLogLikelihoodContribution`` is not in the file and ArtiaX rejects it

If everything went well, you should obtain a result similar to this:

.. figure:: ../images/guide_artiax_10164.webp
    :alt: ArtiaX visualization of HIV1-Gag

    Tomogram from immature HIV-1 virions from EMPIAR-10164 showing with a high-resolution model of Gag mapped back into the tomogram.

.. tip::

    - Repeating this process for other tilt-series in the dataset is usually a good idea
    - Depending on the dimensions of the refined map and the number of particles in the tomogram, you may need to downsample the map to make ChimeraX more responsive