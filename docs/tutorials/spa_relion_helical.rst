##############################################
Relion helical reconstruction
##############################################

This tutorial follows a filament from raw movies through Relion 2D classification, a helical initial model, 3D classification, refinement, Bayesian polishing, and CTF refinement.

The dataset package for this tutorial is not published yet.
Use a directory of TIFF movies and a gain reference.
The microscope settings below match that file layout: pixel size 1.08 Å and 300 kV, with the gain reference flipped vertically.

Helical constants stay the same on every Relion stage unless a step says otherwise: tube diameter 160 Å, 6 asymmetrical units, rise 4.86 Å, and symmetry ``C1``.
The last refinement tightens the rise to 4.84 Å and the twist to about −0.75°.

.. admonition::

  Cluster time dominates this tutorial.
  It will not finish on the schedule of the 20-movie :doc:`T20S tutorial</tutorials/spa_empiar_10025>`.

Open your browser and navigate to the url of your ``nextPYP`` instance (e.g., ``https://nextpyp.myorganization.org``).

When the same block type appears more than once, open Actions :fa:`ellipsis-v` → :fa:`i-cursor` **Rename** and use the display name given in that step.


Step 1: Create a new project
----------------------------

.. nextpyp:: Data processing runs are organized into projects
  :collapsible: open

  * The first time you log into ``nextPYP``, you should see an empty **Projects** page:

    .. figure:: ../images/projects_empty.webp
      :alt: Empty Projects page

  * Click on :bdg-primary:`Create new project`, give the project a name, and select :bdg-primary:`Create`.
    Optionally enable ``Choose folder location (advanced)`` to set the ``Folder`` where project files are stored (otherwise ``nextPYP`` chooses a default location)

    .. figure:: ../images/tutorial_spa_new.webp
      :alt: Create new project

  * Double-click the new project on the **Projects** page to open it, or use :fa:`ellipsis-v` → :fa:`eye` **Open**

    .. figure:: ../images/tutorial_spa_open.webp
      :alt: Select new project

  * The newly created project will be empty and a **Jobs/Run** panel will appear on the right

    .. figure:: ../images/tutorial_spa_empty.webp
      :alt: Empty project


Step 2: Import raw movies
-------------------------

.. nextpyp:: Import TIFF movies and a gain reference
  :collapsible: open

  * Click :bdg-primary:`Import Data`, open the **Single Particle** tab, and choose :bdg-primary:`Raw Data`. The new block appears on the project page

  * Open the **Parameters** tab. Go to the **Sources** tab:

    .. figure:: ../images/tutorial_spa_helical_import.webp
      :alt: Raw-data import parameters

    * Click :bdg-primary:`Add path` and browse to the directory of TIFF movies

    * Click :bdg-primary:`Choose File Pattern` to add the path

    * Set ``Gain reference`` on the path to the gain-reference file

    * On the **Gain reference** tab, check ``Flip vertically``. To find the rotation and flips for another dataset, use the **View** tab after the import runs (:ref:`gain-reference-orientation`)

    * On the **Microscope parameters** tab, set ``Pixel size (A)`` to 1.08 and ``Acceleration voltage (kV)`` to 300

  * Click :fa:`play` **Run**

  * After the run finishes, the **View** tab shows a thumbnail of the imported data


Step 3: Pre-processing
----------------------

.. nextpyp:: Movie frame alignment and CTF estimation
  :collapsible: open

  * Click on ``Movies`` (output of the :bdg-secondary:`Single Particle (from Raw Data)` block) and select :bdg-primary:`Pre-processing`.
    Choose the current pre-processing block, not :bdg-secondary:`Pre-processing (legacy)`

  * Open the **Parameters** tab

    .. figure:: ../images/tutorial_spa_helical_preprocess.webp
      :alt: Pre-processing parameters

    * On **Frame alignment**, check ``Save frame averages``

    * On :fa:`cogs` **Resources**, set ``Split, Threads`` to 7

  * Click :fa:`play` **Run**

  * Open :bdg-secondary:`Pre-processing` and inspect drift and CTF on the **Micrographs** tab


Step 4: Particle picking
------------------------

.. nextpyp:: Amyloid filament detection on the aligned micrographs
  :collapsible: open

  * Click on ``Micrographs`` and select :bdg-primary:`Particle Picking`

  * Open the **Parameters** tab

    .. figure:: ../images/tutorial_spa_helical_picking.webp
      :alt: Particle picking parameters

    * On **Particle detection**, set ``Method`` to ``amyloid (relion)`` and ``Particle radius (A)`` to 50

    * On :fa:`cogs` **Resources**, set ``Split, Threads`` to 16 and ``Merge, Threads`` to 16

  * Click :fa:`play` **Run**

  * Open :bdg-secondary:`Particle Picking` and check the filaments on the **Micrographs** tab


Step 5: Particle extraction
---------------------------

:bdg-secondary:`Particle Picking` cannot connect directly to :bdg-secondary:`2D Classification`.
Extract helical segments first.

.. nextpyp:: Cut the filaments into helical segments
  :collapsible: open

  * Click on ``Particles`` and select :bdg-primary:`Particle Extraction`

  * Open the **Parameters** tab. On **Particle extraction**:

    .. figure:: ../images/tutorial_spa_helical_extract.webp
      :alt: Helical particle extraction parameters

    * Set ``Box size (pixels)`` to 256 and ``Image binning`` to 4

    * Check ``Extract helical segments``

    * Set ``Tube diameter (A)`` to 160, check ``Use bimodal angular priors``, set ``Number of unique asymmetrical units`` to 6, and set ``Helical rise (A)`` to 4.86

    * On :fa:`cogs` **Resources**, set ``Split, Threads`` to 16 and ``Merge, Threads`` to 16

  * Click :fa:`play` **Run**


Step 6: 2D classification (EM)
------------------------------

.. nextpyp:: Helical class averages with the EM optimizer
  :collapsible: open

  * Click on ``Particles`` (output of :bdg-secondary:`Particle Extraction`) and select :bdg-primary:`2D Classification`

  * Rename the block to ``Class2D (helical EM)``

  * Open the **Parameters** tab

    .. figure:: ../images/tutorial_spa_helical_class2d_em.webp
      :alt: Helical EM 2D classification parameters

    * On **Optimization**, leave ``Algorithm`` at ``em``, set ``Number of classes`` to 140, ``Regularization parameter T`` to 20, and ``Mask diameter (A)`` to -1

    * On **Sampling**, set ``In-plane angular sampling`` to 12, ``Offset search step (pixels)`` to 2, and check ``Allow coarser sampling?``

    * On **Helix**, check ``Classify 2D helical segments?``, set ``Tube diameter (A)`` to 160, check ``Restrict helical offset to rise``, and set ``Helical rise (A)`` to 4.86

    * On **Compute**, set ``Number of pooled particles`` to 128, check ``Copy particles to scratch directory``, and check ``Use GPU acceleration?``

    * On :fa:`cogs` **Resources**, set ``Relion, Threads`` to 12

  * Click :fa:`play` **Run**

  * Open the block and review the class averages before selecting


Step 7: Class selection after EM
--------------------------------

.. nextpyp:: Keep classes that show the helical tube
  :collapsible: open

  * Click on ``Particles`` and select :bdg-primary:`Class Selection`

  * Rename the block to ``Class Selection (2D, after EM)``

  * Open the **Parameters** tab and leave these filters off: ``Automatically select 2D classes``, ``Select based on metadata values``, ``Remove duplicates``, and ``Select filaments by dendrogram``

    .. figure:: ../images/tutorial_spa_helical_select_em.webp
      :alt: Class selection after EM classification

  * On the class gallery, include classes that show a clear helical tube and exclude empty or featureless classes.
    You can invert the selection, restore the automatic selection, or use **Select only this class**

  * Click :fa:`play` **Run**


Step 8: 2D classification (VDAM)
--------------------------------

.. nextpyp:: A second helical 2D classification with VDAM
  :collapsible: open

  * Click on ``Particles`` and select :bdg-primary:`2D Classification`

  * Rename the block to ``Class2D (helical VDAM)``

  * Open the **Parameters** tab

    .. figure:: ../images/tutorial_spa_helical_class2d_vdam.webp
      :alt: Helical VDAM 2D classification parameters

    * On **Optimization**, set ``Algorithm`` to ``vdam``, ``Number of classes`` to 100, ``Regularization parameter T`` to 20, and ``Mask diameter (A)`` to -1

    * On **Sampling**, set ``In-plane angular sampling`` to 12, ``Offset search step (pixels)`` to 2, and check ``Allow coarser sampling?``

    * On **Helix**, check ``Classify 2D helical segments?``, set ``Tube diameter (A)`` to 160, check ``Restrict helical offset to rise``, and set ``Helical rise (A)`` to 4.86

    * On **Compute**, set ``Number of pooled particles`` to 32 and check ``Copy particles to scratch directory``.
      Leave ``Use GPU acceleration?`` off

    * On :fa:`cogs` **Resources**, set ``Relion, Threads`` to 28

  * Click :fa:`play` **Run**


Step 9: Class selection after VDAM
----------------------------------

.. nextpyp:: Keep the helical classes from the VDAM job
  :collapsible: open

  * Click on ``Particles`` and select :bdg-primary:`Class Selection`

  * Rename the block to ``Class Selection (2D)``

  * Leave ``Automatically select 2D classes``, ``Select based on metadata values``, ``Remove duplicates``, and ``Select filaments by dendrogram`` off

    .. figure:: ../images/tutorial_spa_helical_select_vdam.webp
      :alt: Class selection after VDAM classification

  * Include classes that show a clear helical tube, and exclude the rest

  * Click :fa:`play` **Run**


Step 10: Relion helical reconstruction
--------------------------------------

This block runs Relion ``helix_inimodel2d`` on the selected 2D class averages.
It is not a Refine3D job.

.. nextpyp:: Build an initial 3D helical model from the 2D classes
  :collapsible: open

  * Click on ``Particles`` and select :bdg-primary:`Relion helical reconstruction`

  * Open the **Parameters** tab. On **Helical reconstruction**, set ``Crossover distance (A)`` to 100

    .. figure:: ../images/tutorial_spa_helical_inimodel.webp
      :alt: Relion helical reconstruction parameters

  * Click :fa:`play` **Run**

  * Open the block and inspect the initial helical map before 3D classification


Step 11: Relion 3D classification
---------------------------------

.. nextpyp:: Helical Class3D with six classes
  :collapsible: open

  * Click on ``Particles`` and select :bdg-primary:`Relion 3D classification`

  * Rename the block to ``Class3D (helical K=6)``

  * Open the **Parameters** tab

    .. figure:: ../images/tutorial_spa_helical_class3d.webp
      :alt: Helical 3D classification parameters

    * On **I/O**, leave ``Reference map`` at ``auto`` so the job uses the helical initial model

    * On **Reference**, check ``Ref. map is on absolute greyscale?``, set ``Initial low-pass filter (A)`` to 30, and set ``Symmetry`` to ``C1``

    * On **CTF**, check ``Do CTF-correction?``

    * On **Optimization**, set ``Number of classes`` to 6, ``Regularisation parameter T`` to 4, ``Number of iterations`` to 25, and check ``Use fast subsets (for large data sets)?``.
      Set ``Mask diameter (A)`` to 200, check ``Mask individual particles with zeros?``, and set ``Limit resolution E-step to (A)`` to 5

    * On **Sampling**, set ``Angular sampling interval`` to 7.5, ``Offset search range (pixels)`` to 8, and ``Initial offset step (pixels)`` to 2

    * On **Helix**, check ``Do helical reconstruction?``.
      Set ``Tube diameter - outer (A)`` to 160, ``Number of unique asymmetrical units`` to 6, ``Initial helical twist (degrees)`` to -0.7, ``Initial helical rise (A)`` to 4.86, and ``Central Z length (%)`` to 10.
      Check ``Do local searches of symmetry?``.
      Set the twist search from -0.9 to -0.4 with step 0.1 (``Helical twist search (degrees) - Min``, ``Max``, and ``Step``).
      Keep the rise search fixed at 4.86 (``Helical rise search (A) - Min``, ``Max``, and ``Step``)

    * On **Compute**, set ``Number of pooled particles`` to 128 and check ``Copy particles to scratch directory``

    * On :fa:`cogs` **Resources**, set ``Relion, Threads per rank (J)`` to 1

  * Click :fa:`play` **Run**

  * Review the six class maps and continue from the class you want to refine


Step 12: Relion refinement
--------------------------

.. nextpyp:: First helical Refine3D
  :collapsible: open

  * Click on ``Particles`` and select :bdg-primary:`Relion refinement`

  * Rename the block to ``Refine3D``

  * Open the **Parameters** tab

    .. figure:: ../images/tutorial_spa_helical_refine.webp
      :alt: First helical refinement parameters

    * On **I/O**, leave ``Reference map`` at ``auto``.
      Set ``Reference mask (optional)`` to a solvent mask for this filament

    * On **Reference**, set ``Initial low-pass filter (A)`` to 10 and ``Symmetry`` to ``C1``

    * On **CTF**, check ``Do CTF-correction?``

    * On **Optimization**, set ``Mask diameter (A)`` to 200, check ``Mask individual particles with zeros?``, and check ``Use solvent-flattened FSCs?``

    * On **Auto-sampling**, set ``Initial angular sampling (degrees)`` to 3.7 and ``Offset search step (pixels)`` to 2

    * On **Helix**, check ``Do helical reconstruction?``.
      Set ``Tube diameter - outer (A)`` to 160, ``Number of unique asymmetrical units`` to 6, ``Initial helical twist (degrees)`` to -0.75, ``Initial helical rise (A)`` to 4.86, and ``Central Z length (%)`` to 10

    * On **Compute**, set ``Number of pooled particles`` to 128, check ``Copy particles to scratch directory``, and check ``Use GPU acceleration?``

    * On :fa:`cogs` **Resources**, set ``Relion, Threads per rank (J)`` to 1

  * Click :fa:`play` **Run**


Step 13: Relion Bayesian polishing
----------------------------------

:bdg-secondary:`Relion Bayesian polishing` is still in the **Preview** section of the add-block menu.

.. nextpyp:: Polish particle motion without training new sigmas
  :collapsible: open

  * Click on ``Particles`` and, under **Preview**, select :bdg-primary:`Relion Bayesian polishing`

  * Open the **Parameters** tab

    .. figure:: ../images/tutorial_spa_helical_polish.webp
      :alt: Bayesian polishing parameters

    * On **Train**, leave ``Train optimal parameters?`` off

    * On **Polish**, check ``Perform particle polishing?``.
      Set ``Sigma for velocity (A/dose)`` to 0.4, ``Sigma for divergence (A)`` to 6000, and ``Sigma for acceleration (A/dose)`` to 2.
      Set ``Minimum resolution for B-factor fit (A)`` to 20 and ``Maximum resolution for B-factor fit (A)`` to -1

    * On **I/O**, set ``First movie frame`` to 1 and ``Last movie frame`` to -1.
      Set ``Extraction size (pix in unbinned movie)`` to 256 and ``Re-scaled size (pixels)`` to 256.
      Check ``Write output in float16?``

    * On :fa:`cogs` **Resources**, set ``Relion, Threads per rank (J)`` to 2

  * Click :fa:`play` **Run**


Step 14: Relion refinement after polishing
------------------------------------------

.. nextpyp:: Refine the polished particles
  :collapsible: open

  * Click on ``Particles`` and select :bdg-primary:`Relion refinement`

  * Rename the block to ``Refine3D (polished)``

  * Open the **Parameters** tab

    .. figure:: ../images/tutorial_spa_helical_refine_polish.webp
      :alt: Refinement after polishing

    * On **I/O**, leave ``Reference map`` at ``auto`` and set ``Reference mask (optional)`` to the same solvent mask

    * On **Reference**, check ``Ref. map is on absolute greyscale?``, set ``Initial low-pass filter (A)`` to 8, and set ``Symmetry`` to ``C1``

    * On **CTF**, check ``Do CTF-correction?``

    * On **Optimization**, set ``Mask diameter (A)`` to 200, check ``Mask individual particles with zeros?``, and check ``Use solvent-flattened FSCs?``

    * On **Auto-sampling**, set ``Initial angular sampling (degrees)`` to 1.8, ``Local searches from auto-sampling (degrees)`` to 1.8, ``Initial offset range (pixels)`` to 5, and ``Offset search step (pixels)`` to 2

    * On **Helix**, check ``Do helical reconstruction?``.
      Set ``Tube diameter - outer (A)`` to 160, ``Number of unique asymmetrical units`` to 6, ``Initial helical twist (degrees)`` to -0.75, ``Initial helical rise (A)`` to 4.86, and ``Central Z length (%)`` to 10

    * On **Compute**, set ``Number of pooled particles`` to 128, check ``Copy particles to scratch directory``, and leave ``Use GPU acceleration?`` off.
      Set ``Additional arguments`` to ``--skip_gridding``

    * On :fa:`cogs` **Resources**, set ``Relion, Threads per rank (J)`` to 1

  * Click :fa:`play` **Run**


Step 15: Relion CTF refinement
------------------------------

:bdg-secondary:`Relion CTF refinement` is still in the **Preview** section of the add-block menu.

.. nextpyp:: Per-particle defocus and per-micrograph phase shift
  :collapsible: open

  * Click on ``Particles`` and, under **Preview**, select :bdg-primary:`Relion CTF refinement`

  * Open the **Parameters** tab. On **Fit**:

    .. figure:: ../images/tutorial_spa_helical_ctfrefine.webp
      :alt: CTF refinement parameters

    * Check ``Perform CTF parameter fitting?``

    * Set ``Fit phase-shift?`` to ``Per-micrograph``, ``Fit defocus?`` to ``Per-particle``, ``Fit astigmatism?`` to ``Per-particle``, and ``Fit B-factor?`` to ``Per-micrograph``

    * Check ``Estimate beamtilt?``

    * Leave ``Also estimate trefoil?``, ``Estimate 4th order aberrations?``, and ``Estimate (anisotropic) magnification?`` off

    * Set ``Minimum resolution for fits (A)`` to 30

    * On :fa:`cogs` **Resources**, set ``Relion, Threads per rank (J)`` to 1

  * Click :fa:`play` **Run**


Step 16: Relion refinement after CTF refinement
-----------------------------------------------

.. nextpyp:: Final helical refinement with a local symmetry search
  :collapsible: open

  * Click on ``Particles`` and select :bdg-primary:`Relion refinement`

  * Rename the block to ``Refine3D (CTF refined)``

  * Open the **Parameters** tab

    .. figure:: ../images/tutorial_spa_helical_refine_ctf.webp
      :alt: Final helical refinement parameters

    * On **I/O**, leave ``Reference map`` at ``auto`` and set ``Reference mask (optional)`` to the same solvent mask

    * On **Reference**, leave ``Ref. map is on absolute greyscale?`` off, set ``Initial low-pass filter (A)`` to 5, and set ``Symmetry`` to ``C1``

    * On **CTF**, check ``Do CTF-correction?``

    * On **Optimization**, set ``Mask diameter (A)`` to 200, check ``Mask individual particles with zeros?``, and check ``Use solvent-flattened FSCs?``

    * On **Auto-sampling**, set ``Initial angular sampling (degrees)`` to 1.8, ``Local searches from auto-sampling (degrees)`` to 1.8, ``Initial offset range (pixels)`` to 5, and ``Offset search step (pixels)`` to 2

    * On **Helix**, check ``Do helical reconstruction?``.
      Set ``Tube diameter - outer (A)`` to 160, ``Number of unique asymmetrical units`` to 6, ``Initial helical twist (degrees)`` to -0.75, ``Initial helical rise (A)`` to 4.84, and ``Central Z length (%)`` to 10.
      Check ``Do local searches of symmetry?`` and ``Keep tilt-prior fixed?``.
      Set the twist search from -0.8 to -0.7 with step 0.1, and keep the rise search fixed at 4.84.
      Set ``Angular search range - tilt (degrees)`` to 15, ``Angular search range - psi (degrees)`` to 10, and ``Angular search range - rot (degrees)`` to -1

    * On **Compute**, set ``Number of pooled particles`` to 128, check ``Copy particles to scratch directory``, and leave ``Use GPU acceleration?`` off.
      Set ``Additional arguments`` to ``--skip_gridding``

    * On :fa:`cogs` **Resources**, set ``Relion, Threads per rank (J)`` to 1

  * Click :fa:`play` **Run**

  * Open the block to review the half-maps and the refined helical parameters


.. tip::

  For how these blocks connect, and which Relion blocks are still marked preview, see :doc:`/guide/relion`.
