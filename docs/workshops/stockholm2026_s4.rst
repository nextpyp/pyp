#########################################################
SciLifeLab workshop: high-resolution refinement
#########################################################

In this session we take 19,972 HIV-1 Gag particles to a ~4 Å map using **constrained single-particle tomography (CSPT)**. Refinement from scratch takes too long for one session, so we start from pre-calculated alignments.

.. dropdown:: 🔎 What is constrained single-particle tomography?
  :open:

  Sub-tomogram averaging (Session 3) aligns 3D sub-volumes. Those volumes are blurred by the missing wedge and by small errors in tilt-series alignment.

  CSPT instead works on the particles' **2D projections in each tilt image**, like single-particle cryo-EM, but **constrained** by the tomography geometry: the projections of one particle in all tilts must agree with a single 3D position and orientation. This lets ``nextPYP`` also refine the tilt-series geometry, the deformation of each region of the sample, and the motion within each tilt's movie frames, which is what brings the resolution to ~4 Å.

  .. figure:: ../images/workshop/cspt.webp

    Constrained single-particle tomography (CSPT)

Reconstruction and particle filtering (about 5 min compute; allow 45 min)
=========================================================================

.. note::

  The timings below were measured on ``research-03`` with nextPYP 0.7.4, three tilt-series, and 128 split threads where specified. The measured compute time for this section was **4 min 34 s**. Allow about 45 minutes in the workshop for explanations, parameter entry, and inspecting the results. Cluster queue time and storage load can change the wall time.

.. nextpyp:: Step 1: Import particles
  :collapsible: open

  * Click on ``Tomograms`` (output of the :bdg-secondary:`Pre-processing` block from Session 2) and select :bdg-primary:`Particle picking`

  * Set ``Detection method`` to *import* and ``Particle radius (A)`` to 50

  * Set ``Import particle coordinates (*.spk)`` to ``/fastrs/bartesaghi/nextpyp/workshop/10164/particles`` and select :bdg-primary:`Choose Folder`

  * Click :fa:`play` **Run**, then check that the particles sit on the virion surfaces (measured runtime: **33 s**)

.. nextpyp:: Step 2: Import alignments and calculate the reconstruction
  :collapsible: open

  * Click on ``Particles`` (output of the :bdg-secondary:`Particle picking` block) and select :bdg-primary:`Calculate reconstruction`

  * On the **Sample** tab, set ``Molecular weight (kDa)`` to 300, ``Particle radius (A)`` to 150 and ``Particle symmetry`` to C6

  * On the **Particle extraction** tab, set ``Box size (pixels)`` to 128 and ``Image binning`` to 2

  * On the **Alignments** tab, set ``Import from`` to *nextPYP (*.bz2)* and set ``Input parameter file (*.bz2)`` to ``/fastrs/bartesaghi/nextpyp/workshop/10164/particles/tomo-coarse-refinement-fg2v2MJLSY4Ui908_r01_02.bz2``

  * On the **Reconstruction** tab, check ``Apply dose weighting``

  * On the **Resources** tab, set ``Split, Threads`` to 128

  * Click :fa:`play` **Run** (measured runtime: **3 min 39 s**)

  .. list-table::
    :header-rows: 1
    :widths: 22 12 33 33

    * - Parameter
      - Value
      - Why
      - For your own data
    * - ``Symmetry`` :bdg-danger:`critical`
      - C6
      - Immature Gag forms hexamers; symmetry averaging increases the signal six-fold.
      - Use your molecule's symmetry; C1 if unknown.
    * - ``Particle radius (A)`` :bdg-danger:`critical`
      - 150
      - Defines the spherical mask; must contain the whole particle.
      - Slightly larger than your particle's radius.
    * - ``Box size`` / ``Image binning`` :bdg-success:`forgiving`
      - 128 / 2
      - Binning makes early rounds fast; the box must hold the particle with some margin.
      - Bin while resolution is low; go to binning 1 for the final rounds.
    * - ``Apply dose weighting`` :bdg-success:`forgiving`
      - on
      - Later tilts have received more electron dose and carry less high-resolution signal; weighting accounts for this.
      - Keep on.
    * - ``Split, Threads`` :bdg-success:`forgiving`
      - 128
      - Threads used to reconstruct each tilt-series.
      - Use as many as your system allows for this step.

.. nextpyp:: Step 3: Particle filtering
  :collapsible: open

  * Click on ``Particles`` (output of the :bdg-secondary:`Calculate reconstruction` block) and select :bdg-primary:`Particle filtering`

  * On the **Particle filtering** tab:

    - Set ``Score threshold`` to 3.5 and ``Min distance between particles (unbinned pixels/voxels)`` to 54

    - Set ``Input parameter file (*.bz2)`` to the ``*.bz2`` file from the parent block

    - Check ``Permanently remove particles``

  * On the **Resources** tab, set ``Split, Threads`` to 128

  * Click :fa:`play` **Run** (measured runtime: **22 s**)

  .. list-table::
    :header-rows: 1
    :widths: 22 12 33 33

    * - Parameter
      - Value
      - Why
      - For your own data
    * - ``Score threshold`` :bdg-danger:`critical`
      - 3.5
      - Removes particles that agree poorly with the reference (keeps about 5,000).
      - Look at the score histogram and set the threshold at the dip between good and bad particles.
    * - ``Min distance between particles`` :bdg-success:`forgiving`
      - 54
      - Removes duplicates that converged onto the same position.
      - About the particle diameter in unbinned pixels.
    * - ``Split, Threads`` :bdg-success:`forgiving`
      - 128
      - Threads used to score and filter particles in each tilt-series.
      - Use as many as your system allows for this step.

.. admonition:: Session 4 checkpoint 1
  :class: tip

  You should now have about 5,000 filtered particles.

  If not, you have two options:

  * **Import the checkpoint archive** ``/fastrs/bartesaghi/nextpyp/workshop/checkpoints/stockholm2026_s4_checkpoint1_filtered_particles.nextpyp.tbz``: the blocks are added to your project together with their results, so you can continue right away.

  * **Import the Session 4 workflow** ``/fastrs/bartesaghi/micromon/research-bartesaghilab-10/workflows/stockholm2026_s4_hiv_cspt.toml`` and run it: use :bdg-primary:`Import Workflow` to add the pre-configured blocks to your project, then run them yourself.

High-resolution refinement (about 38 min compute; allow 60 min)
===============================================================

.. note::

  The measured compute time for this section was **37 min 45 s**. Together with the first section, the complete Session 4 pipeline took **42 min 19 s** of component runtime. Allow about 60 minutes here for explanations, result inspection, and variable cluster queue time.

.. nextpyp:: Step 4: Region-based and tilt-geometry refinement
  :collapsible: open

  * Click on ``Particles`` (output of the :bdg-secondary:`Particle filtering` block) and select :bdg-primary:`3D refinement`

  * On the **Particle extraction** tab, set ``Box size (pixels)`` to 256 and ``Image binning`` to 1

  * On the **Particle scoring function** tab, set ``Last tilt for refinement`` to 8 and ``Max resolution (A)`` to 4:3.5. Set ``Masking strategy`` to *from file* and ``Shape mask (*.mrc)`` to ``/fastrs/bartesaghi/nextpyp/workshop/10164/EMPIAR-10164_shape_mask.mrc``

  * On the **Refinement** tab, set ``Input parameter file (*.bz2)`` to the ``*_clean.bz2`` file from the parent block (the workshop run produces ``*_r01_01_clean.bz2``), set ``Last iteration`` to 3, check ``Refine tilt-geometry`` and ``Refine particle alignments``, and set ``Number of regions`` to 8,8,2

  * On the **Reconstruction** tab, check ``Apply dose weighting``

  * Click :fa:`play` **Run** (measured runtime: **17 min 39 s**)

  .. figure:: ../images/workshop/regionbased.webp

    Region-based refinement

  .. list-table::
    :header-rows: 1
    :widths: 22 12 33 33

    * - Parameter
      - Value
      - Why
      - For your own data
    * - ``Last tilt for refinement`` :bdg-danger:`critical`
      - 8
      - Only the lowest-dose tilts (collected first) are used for alignment; they carry the most high-resolution signal.
      - Fewer tilts for high resolution; more if your particles are small and need more signal.
    * - ``Max resolution (A)`` :bdg-danger:`critical`
      - 4:3.5
      - Resolution limit per iteration; raising it gradually avoids fitting noise.
      - Start slightly beyond your current resolution.
    * - ``Number of regions`` :bdg-success:`forgiving`
      - 8,8,2
      - Splits each tomogram into regions refined separately, to correct local deformation of the sample.
      - Use fewer regions when there are few particles per tomogram.

.. nextpyp:: Step 5: Movie frame refinement
  :collapsible: open

  * Click on ``Particles`` (output of the :bdg-secondary:`3D refinement` block) and select :bdg-primary:`Movie refinement`

  * On the **Particle scoring function** tab, set ``Last tilt for refinement`` to 4 and ``Max resolution (A)`` to 3.5

  * On the **Frame refinement** tab, set ``Input parameter file (*.bz2)`` to the ``*_r01_03.bz2`` file from the parent block, ``Spatial sigma`` to 400 and ``Time sigma`` to 16

  * On the **Reconstruction** tab, check ``Apply dose weighting``

  * Click :fa:`play` **Run** (measured runtime: **17 min 50 s**: 11 s launch, 15 min 28 s split, 2 min 11 s merge)

  .. figure:: ../images/workshop/movie_refinement.webp

    Refinement of individual tilt-frames

.. nextpyp:: Step 6: Post-processing
  :collapsible: open

  * Click on ``Frames`` (output of the :bdg-secondary:`Movie refinement` block) and select :bdg-primary:`Post-processing`

  * On the **Post-processing** tab:

    - Set ``First half map (*_half1.mrc)`` to the ``*_half1.mrc`` file

    - Set ``Masking method`` to *from file* and ``Mask file (*.mrc)`` to ``/fastrs/bartesaghi/nextpyp/workshop/10164/EMPIAR-10164_shape_mask.mrc``

    - Set ``B-factor method`` to *adhoc* and ``Adhoc value (A^2)`` to -25

  * Click :fa:`play` **Run** and look at the FSC curve and the final map (measured runtime: **2 min 16 s**, including **1 min 35 s** in ResMap)

  * The workshop run reports a final masked resolution of **3.7 Å**. Two ``FutureWarning`` messages from the bundled ResMap/SciPy code are non-fatal.

.. admonition:: Session 4 checkpoint 2
  :class: tip

  The completed high-resolution project is available as ``/fastrs/bartesaghi/nextpyp/workshop/checkpoints/stockholm2026_s4_checkpoint2_high_resolution.nextpyp.tbz``. Import it with :bdg-primary:`Import Blocks` to restore the Session 4 blocks and results on another nextPYP instance.

Getting your results out
========================

.. nextpyp:: Visualize particles in the tomogram with ChimeraX and ArtiaX
  :collapsible: open

  Double-click a block to open it. A single click only selects it. These steps follow the DHVI day-4 visualization. ArtiaX must already be installed; if it is not in the ChimeraX toolbar, install it from **Tools → More Tools** (search for ArtiaX) before you start.

  * Download the files

    - Open the :bdg-secondary:`Pre-processing` block from Session 2, the one connected to particle picking. The demo project has other pre-processing blocks; they are not this one.

    - Go to **View** → **Tilt Series** → **Tomogram**. The viewer opens on the *last* tilt-series (here ``TS_45``), so do not download what is already on screen. Click the search icon, search for ``TS_43``, and check that the label above the display says ``TS_43``.

    - Click the green ``.rec`` badge just above the tomogram. The file is about 128 MiB.

    - Open the :bdg-secondary:`Calculate reconstruction` block and go to the **Metadata** tab. Type ``TS_43`` and click :bdg-primary:`Search`. Click the ``.star`` badge to download the particle alignments.

    - On the **Reconstruction** tab of the same block, open **Select an MRC file to download** and choose **Cropped Map**.

  * Display in ChimeraX

    - Close any models already open (**File → Close**), so the tomogram is model #1.

    - Open ``TS_43.rec`` and run these commands in the ChimeraX shell:

      .. code-block:: bash

        volume permuteAxes #1 xzy
        volume flip #2 axis z
        hide #1-2 models

      Model #3 is the permuted, z-flipped tomogram. ``hide`` leaves #1 and #2 in the session but gets them out of the view.

    - Go to the **ArtiaX** tab and click **Launch**.

    - In the **Tomograms** section on the left, select model #3 (permuted z flip) from the **Add Model** dropdown and click **Add!**

    - On the ArtiaX options panel on the right, set **Pixel Size** for the **Current Tomogram** to 10.8 and click **Apply**.

    - In the **Volume Viewer** tab, change the display from *tilted slab* to *plane*. A plane is much more responsive.

    - On the left, under **Particles List**, choose **Open List ...** and open the ``.star`` file.

    - On the right, open the **Select/Manipulate** tab. Set **Origin**, under **Pixelsize Factors**, to 1.35.

    - Drag **Marker Radius** to about 40 and **Axes Size** until the particles and their orientations are easy to see. Setting **Origin** also sets the radius to about 5 Å (4 × 1.35), which is invisible on this tomogram.

    - Open the **Visualization** tab. Under **Color Settings**, choose **Colormap**, then ``rlnLogLikeliContribution`` from the attribute menu. This file does not contain ``rlnLogLikelihoodContribution``; that name is rejected.

    - Open the cropped map. On the left, under **Add new surface**, select the ``*_crop.mrc`` model from **Use Model** and click **Attach Model**.

  .. list-table::
    :header-rows: 1
    :widths: 22 14 32 32

    * - Parameter
      - Value
      - Why
      - For your own data
    * - ``Pixel Size`` :bdg-danger:`critical`
      - 10.8 Å
      - The pre-processing header shows the unbinned pixel size, 1.35 Å. This tomogram is binned 8×, so its voxels are 1.35 × 8 = 10.8 Å. Typing 1.35 puts the particles in the wrong place.
      - Unbinned pixel size × tomogram binning. The ``.rec`` header cell size divided by the number of voxels is the same number.
    * - ``Origin`` :bdg-danger:`critical`
      - 1.35 Å
      - The ``.star`` coordinates are in unbinned pixels. This converts them into the tomogram.
      - The unbinned pixel size of the tilt images, not the tomogram voxel size.
    * - ``Marker Radius`` :bdg-success:`forgiving`
      - ~40 Å
      - Only a display size. The default after setting **Origin** is about 5 Å.
      - Large enough to see on the tomogram, smaller than the particle.

  .. figure:: ../images/guide_artiax_10164.webp
    :alt: ArtiaX visualization of HIV-1 Gag

    Tomogram of immature HIV-1 virions (EMPIAR-10164) with the Gag map placed back on the particles.

  The same path, for any dataset, is in :doc:`/guide/chimerax_artiax`.

.. nextpyp:: Export to other software
  :collapsible: open

  * Particle alignments are available in ``.star`` format from the **Metadata** tab, so you can continue in RELION, Warp/M or other packages.

  * Projects from other software (e.g., RELION) can also be imported into ``nextPYP``. See :doc:`/guide/import_export`.

Advanced topics (time permitting)
=================================

Demonstration: 3D classification, cryoDRGN, MissAlign, easymode, and other new features.

Applying this to your own data
==============================

* **Start from a good initial model and alignments**, e.g., from sub-tomogram averaging (Session 3).
* **Filter particles using the score distribution** rather than a fixed number.
* **Raise the resolution limit gradually**, and refine geometry (tilts, regions, frames) only once the map is good enough to drive it.
* **Symmetry and masks** must match your molecule.
* **ArtiaX pixel size and origin are different numbers.** The pre-processing header shows the unbinned pixel size. The downloaded tomogram is binned, so **Pixel Size** is unbinned size × binning. **Origin** stays at the unbinned size, because that is the unit of the ``.star`` coordinates.

Day summary
===========

.. nextpyp:: What we covered today
  :collapsible: open

  * On-the-fly processing of single-particle and tomography data
  * Raw data import, pre-processing and tomogram reconstruction
  * Filtering tilt-series
  * Particle picking: geometry-based, size-based, manual, and MiLoPYP-2
  * Denoising (IsoNet2) and segmentation (MemBrain-Seg)
  * Sub-tomogram averaging
  * Constrained single-particle tomography to ~4 Å
  * Visualizing results in ChimeraX/ArtiaX and exporting to other software

Next: :doc:`after the workshop </workshops/stockholm2026_after>`.
