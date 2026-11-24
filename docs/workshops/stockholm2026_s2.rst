#################################################################
SciLifeLab workshop: pre-processing and particle picking
#################################################################

In this session you will turn raw tilt-series of HIV-1 virus-like particles into tomograms, pick particles in three different ways, and launch denoising and segmentation of a second dataset so it runs over lunch.

.. dropdown:: 🔎 What is pre-processing?
  :open:

  A tilt-series is a set of 2D images of the same area recorded at different tilt angles (here −60° to +60° in 3° steps). Before we can compute a 3D tomogram we need to:

  #. **Align the movie frames** of each tilt to undo beam-induced motion (each tilt is recorded as a short movie).
  #. **Estimate the CTF** (the microscope's contrast transfer function), which depends on defocus and changes across a tilted image.
  #. **Align the tilt-series**: find how the images are shifted and rotated relative to each other. Here we use gold fiducial beads as landmarks.
  #. **Reconstruct the tomogram**: back-project the aligned images into a 3D volume.

  ``nextPYP`` runs all four steps in a single :bdg-secondary:`Pre-processing` block.

Data import and pre-processing (30 min)
=======================================

The **HIV-1 dataset** (EMPIAR-10164) was collected on a 300 kV Titan Krios with a Gatan K2 detector at 1.35 Å per pixel. Each tilt-series has 41 images between −60° and 60°, spaced by 3°; each tilt was recorded as 8–10 frames.

.. nextpyp:: Step 1: Create a project
  :collapsible: open

  * Click on :bdg-primary:`Create new project`, give the project a name, and select :bdg-primary:`Create`

  * Select the new project from the **Projects** page and click :bdg-primary:`Open`

.. nextpyp:: Step 2: Import raw tilt-series
  :collapsible: open

  * Go to :bdg-primary:`Import Data` and select the **Tomography** tab, then :bdg-primary:`Raw Data`

  * On the **Sources** tab:

    - Set the ``Location`` of the raw data by clicking on the :fa:`search` icon and browse to ``/nfs/bartesaghilab/nextpyp/workshop/10164/``

    - Type ``*.tif`` into the filter box (lower right), click the :fa:`filter` icon, then click :bdg-primary:`Choose File Pattern`

  * On the **Grouping** tab, leave ``No movie frames`` unchecked (this dataset has movie frames)

  * On the **Microscope Parameters** tab, set the values below

  .. list-table::
    :header-rows: 1
    :widths: 22 12 33 33

    * - Parameter
      - Value
      - Why
      - For your own data
    * - ``Pixel size (A)`` :bdg-danger:`critical`
      - 1.35
      - Every distance and resolution downstream is computed from it.
      - Use the calibrated pixel size from your microscope facility, not the nominal one.
    * - ``Acceleration voltage (kV)`` :bdg-danger:`critical`
      - 300
      - Sets the electron wavelength used in CTF estimation.
      - 300 for Krios/Titan, 200 for Glacios/Talos.
    * - ``Tilt-axis angle (degrees)`` :bdg-danger:`critical`
      - 85.3
      - Initial guess of the tilt-axis direction in the images; alignment refines it.
      - Read it from the acquisition software metadata (e.g., SerialEM/Tomo5).

  * Click :fa:`play` **Run** on the block status bar. Click the thumbnail inside the block to see one tilt image.

.. nextpyp:: Step 3: Pre-processing
  :collapsible: open

  * Click on ``Tilt-series`` (output of the :bdg-secondary:`Tomography (from Raw Data)` block) and select :bdg-primary:`Pre-processing`

  * On the **Frame alignment** tab, keep ``unblur`` as the ``Alignment method``

  * On the **CTF determination** tab, set ``Max resolution`` (see below)

  * On the **Tilt-series alignment** tab, keep *IMOD (fiducials)* as the ``Alignment method`` (the default)

  * On the **Tomogram reconstruction** tab, keep IMOD as the ``Reconstruction method`` and enable ``Erase fiducials``

  * On the **Resources** tab, set ``Split, Threads``

  .. list-table::
    :header-rows: 1
    :widths: 22 12 33 33

    * - Parameter
      - Value
      - Why
      - For your own data
    * - ``Max resolution`` (CTF) :bdg-success:`forgiving`
      - 5
      - Highest resolution used to fit the CTF. Going too far includes noise; too low makes the defocus less accurate.
      - Start around 5–6 Å for good data; use a lower resolution (e.g., 8–10 Å) for thick samples such as lamellae.
    * - ``Alignment method`` :bdg-danger:`critical`
      - IMOD (fiducials)
      - This sample has gold beads, which give the most accurate alignment.
      - Without fiducials (most lamellae), use a fiducial-free method such as AreTomo.
    * - ``Erase fiducials`` :bdg-success:`forgiving`
      - on
      - Gold beads are very dense and create streaks in the tomogram.
      - Turn on whenever your sample has gold beads.
    * - ``Split, Threads`` :bdg-success:`forgiving`
      - 41
      - One thread per tilt processes all tilts at once.
      - Match the number of tilts if your compute allows; fewer threads just take longer.

  .. TODO: adjust Split, Threads after the load test with 24 simultaneous users.

  * Click :fa:`play` **Run** and follow the run in the **Jobs** panel

  * When it finishes, open the block and look at the **Tilt-series**, **Plots**, **Table** and **Gallery** tabs

  .. dropdown:: 🔎 What should I look at?

    * **Plots**: the defocus should be similar for all tilts of a tilt-series; the CTF fit should reach the resolution you set.
    * **Tilt-series**: the aligned tilts should not jump around when you scroll through them; the residual error of the fiducial alignment should be small (a few pixels).
    * **Tomogram**: virions should look round in all three views.

  .. dropdown:: ⚙️ Expert note: CTF handedness

    The sign of the defocus gradient across a tilted image tells you the handedness of the tilt geometry. A wrong handedness produces mirrored maps and limits resolution in CTF-corrected refinement. ``nextPYP`` checks it during CTF estimation; see the **Plots** tab.

.. admonition:: Checkpoint 1
  :class: tip

  You should now have reconstructed tomograms of HIV-1 VLPs. If your pre-processing failed or is still running, clone the **Checkpoint 1** project.

  .. TODO: how to clone the checkpoint projects.

Filtering (15 min)
==================

*Demonstrated on the projector using the SARS-CoV-2 dataset (EMPIAR-10453): 10 tilt-series and about 2,500 particles.*

.. nextpyp:: Filtering tilt-series
  :collapsible: open

  * Open any block's **Table** view. Every column (defocus, resolution of the CTF fit, alignment error, number of particles, …) can be used to filter tilt-series.

  * Create a filter by giving it a name and clicking :bdg-primary:`Save`. Exclude tilt-series manually with the **Exclude** column, or combine conditions on several columns.

  * Downstream blocks can then process only the tilt-series in a filter (``Filter tomograms`` dropdown), which saves time and removes bad data early.

Particle picking (30 min)
=========================

.. dropdown:: 🔎 Which picking method?
  :open:

  ``nextPYP`` has several particle-picking methods because no single method works for every sample:

  * **Geometry-based**: particles sit on a known surface (here, the virion membrane).
  * **Size-based**: particles are blobs of a known size.
  * **Neural-network-based** and **MiLoPYP**: learn what the particles look like from a few examples, or discover them without labels (Session 3).
  * **Template matching**: search with a known 3D reference.
  * **Manual**: add, remove or edit particles by hand.

Geometry-based picking (EMPIAR-10164)
-------------------------------------

.. nextpyp:: Three blocks: virions → membranes → Gag
  :collapsible: open

  * **Block 1: virion detection.** Click on ``Tomograms`` (output of the :bdg-secondary:`Pre-processing` block) and select :bdg-primary:`Particle picking`. On the **Particle detection** tab, set ``Detection method`` to *virions* and set ``Virion radius (A)``. Click :bdg-primary:`Save`

  * **Block 2: virion segmentation.** Click on ``Particles`` (output of the :bdg-secondary:`Particle picking` block) and select :bdg-primary:`Segmentation (closed surfaces)`. Click :bdg-primary:`Save`

  * **Block 3: Gag detection.** Click on ``Segmentation (closed)`` and select :bdg-primary:`Particle picking (closed surfaces)`. On the **Particle detection** tab, set ``Detection method`` to *uniform* and set the values below

  .. list-table::
    :header-rows: 1
    :widths: 22 12 33 33

    * - Parameter
      - Value
      - Why
      - For your own data
    * - ``Virion radius (A)`` :bdg-danger:`critical`
      - 500
      - The VLPs measure about 1000 Å across.
      - Measure a few objects with the measure tool in the **Tomogram** view and use half the diameter.
    * - ``Particle radius (A)`` :bdg-danger:`critical`
      - 50
      - Spacing between picked positions on the surface; about the size of one Gag hexamer.
      - Use about the radius of your particle.
    * - ``Size of equatorial band to restrict spike picking (A)`` :bdg-success:`forgiving`
      - 800
      - The top and bottom of each virion are blurred by the missing wedge, so we pick only around the equator.
      - Larger bands give more particles of lower quality.

  * Open the **Run** tab and click :bdg-primary:`Start Run for 3 blocks`

  * The demo session from Session 1 ran the same picking on the fly; look at its **2D classes** to see the Gag lattice.

Size-based picking (EMPIAR-11306)
---------------------------------

.. nextpyp:: Import a session and pick by size
  :collapsible: open

  * Click :bdg-primary:`Import Data`, select :bdg-primary:`Tomography (from Session)` and search for the session named ``TODO``. Click :bdg-primary:`Save` and run the block

  * Click on ``Tomograms`` and select :bdg-primary:`Particle picking`. Set ``Detection method`` to *size-based* and set ``Particle radius (A)`` to ``TODO``

  * Click :fa:`play` **Run**

  .. TODO: session name, particle radius and any other parameters for EMPIAR-11306, with a parameter table.

.. dropdown:: Manual editing, template matching, and IMOD coordinates

  * **Manual editing:** from a :bdg-secondary:`Particle picking` block menu, choose **Copy**, check **Copy files and data** and **Make automatically-picked particles editable**, then open the new block's **Particles** tab. Left-click adds a particle, right-click removes one.
  * **Template matching** is also available; see :doc:`/guide/picking3d`.
  * Particle coordinates can be exported to and imported from IMOD; see :doc:`/guide/import_export`.

Denoising and segmentation (25 min)
===================================

We will import a workflow that denoises and segments the SARS-CoV-2 tomograms (EMPIAR-10453). Launch it **before lunch** so it is finished for Session 3.

.. nextpyp:: Import and run the workflow
  :collapsible: open

  * Click :bdg-primary:`Import Workflow` and import the workflow named ``TODO``. The parameters are pre-set; click :bdg-primary:`Save`

  * Open the **Run** tab and start all blocks

  .. TODO: name of the workflow on the workshop instance.

  The workflow contains:

  .. list-table::
    :header-rows: 1
    :widths: 22 22 28 28

    * - Block
      - Key setting
      - Why
      - For your own data
    * - :bdg-secondary:`Segmentation (pre-trained models)`
      - MemBrain-Seg pre-trained model
      - Membrane segmentation generalizes well across datasets, so no training is needed.
      - Usually works as is; adjust ``Pixel size rescaling`` and ``Components to keep``.
    * - :bdg-secondary:`Denoising (eval)`
      - IsoNet2, pre-trained on this dataset
      - Denoising makes particles easier to see and helps MiLoPYP-2 in Session 3.
      - Denoising models usually need re-training on your own data (:bdg-primary:`Denoising (train)`).

  ``nextPYP`` also supports Topaz-Denoise, IsoNet, Noise2Map and cryoCARE for denoising, and TARDIS for segmentation.

Stretch goals
=============

* Re-run pre-processing with a fiducial-free alignment method (AreTomo) and compare the tomograms and alignment errors.
* Try template matching on the Gag tomograms.
* Pick ribosomes on lamellae from mouse epithelial cells (EMPIAR-10987), following :doc:`the NYSBC practical </workshops/nysbc_day1>`.

Applying this to your own data
==============================

* **Calibrated pixel size, voltage and tilt-axis angle**: get these right first; everything else depends on them.
* **Fiducials or not**: this decides the tilt-series alignment method.
* **Sample thickness**: thick samples need a lower CTF fit resolution and a thicker tomogram.
* **Particle size and geometry**: decide which picking method fits your sample, and measure sizes in your own tomograms.
* **Filter early**: remove bad tilt-series before running expensive steps.

Next: :doc:`Session 3 </workshops/stockholm2026_s3>`.
