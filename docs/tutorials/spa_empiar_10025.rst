##############################################
Single-particle reconstruction (T20S)
##############################################

This tutorial shows how to convert raw movies from `EMPIAR-10025 (T20S proteasome) <https://www.ebi.ac.uk/empiar/EMPIAR-10025/>`_ into a ~3A resolution structure. 

.. admonition::

  * Total running time required to complete this tutorial: **45 min**.

  * Pre-calculated results are available in `the demo instance of nextPYP <https://demo.nextpyp.app/#/project/ab690@duke.edu/EMPIAR-10025-RtQMJrzN90C81PHx>`_.

  * Some screenshots may still show older chrome (for example the former Dashboard label); the steps below match the current UI.

We first use the command line to download and decompress a tbz file containing a subset of 20 movies, the gain reference, and an initial model:

.. code-block:: bash

  # cd to a location in the shared file system and run:

  wget https://nextpyp.app/files/data/nextpyp_spr_tutorial.tbz
  tar xvfz nextpyp_spr_tutorial.tbz

Open your browser and navigate to the url of your ``nextPYP`` instance (e.g., ``https://nextpyp.myorganization.org``).

Step 1: Create a new project
----------------------------

.. nextpyp:: Data processing runs are organized into projects. We will create a new project for this tutorial
  :collapsible: open

  * The first time you log into ``nextPYP``, you should see an empty **Projects** page: 

    .. figure:: ../images/dashboard_empty.webp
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

.. nextpyp:: Import the raw movies downloaded above (:fa:`stopwatch` <1 min)
  :collapsible: open

  * Click :bdg-primary:`Import Data`, open the **Single Particle** tab, and choose :bdg-primary:`Raw Data`. The new block appears on the project page

    .. figure:: ../images/tutorial_spa_import_dialog.webp
      :alt: Import dialog

  * Open the **Parameters** tab (double-click the block on the project page, or use Actions :fa:`ellipsis-v` → :fa:`edit` **Edit**). Go to the **Sources** tab:

    .. figure:: ../images/tutorial_spa_import_data.webp
      :alt: File browser

    .. md-tab-set::

      .. md-tab-item:: Sources

        - Click :bdg-primary:`Add path` and browse to the directory where you downloaded the raw data

        - Type ``14*.tif`` in the filter box (lower right) and click on the icon :fa:`filter` to verify your selection. 20 matches should be displayed

        - Click :bdg-primary:`Choose File Pattern` to add the path

        - Set ``Gain reference`` on the path to ``Gain.mrc``

        - Click on the **Gain reference** tab

        .. figure:: ../images/tutorial_spa_import_browser.webp
          :alt: File browser

      .. md-tab-item:: Gain reference

        - Check ``Flip vertically``

        - Click on the **Microscope parameters** tab

        .. figure:: ../images/tutorial_spa_import_gain.webp
          :alt: File browser

      .. md-tab-item:: Microscope parameters

        - Set ``Pixel size (A)`` to 0.66

        - Set ``Acceleration voltage (kV)`` to 300

        .. figure:: ../images/tutorial_spa_import_scope.webp
          :alt: Project dashboard

  * Click :fa:`play` **Run**

  * After the run finishes, the **View** tab is populated and a thumbnail is displayed inside the block on the project page. Later runs update the **View** tab and block thumbnail the same way

    .. figure:: ../images/tutorial_spa_import_done.webp
      :alt: Gain thumbnail

Step 3: Pre-processing
----------------------

.. nextpyp:: Movie frame alignment and CTF estimation (:fa:`stopwatch` ~1–2 min)
  :collapsible: open

  * Click on ``Movies`` (output of the :bdg-secondary:`Single Particle (from Raw Data)` block) and select :bdg-primary:`Pre-processing`. The new block appears on the project page
    (choose the current pre-processing block, not :bdg-secondary:`Pre-processing (legacy)`, unless you intentionally want picking combined into the same block)

  * Open the **Parameters** tab. Go to the :fa:`cogs` **Resources** tab:

    .. figure:: ../images/tutorial_spa_pre_process_dialog.webp
      :alt: Pre-processing parameters

    .. md-tab-set::

      .. md-tab-item:: :fa:`cogs` Resources

        * Set ``Split, Threads`` to 7

        * Set other runtime parameters as needed (see :doc:`Computing resources</reference/computing>`)

  * Click :fa:`play` **Run**. Monitor progress on the **Jobs** tab. On that tab, open cluster logs with the :fa:`file-alt` control next to a job (tabs such as **Launch**, **Split**, and **Merge**); logs dock at the bottom — maximize with :fa:`chevron-up` and restore with :fa:`chevron-down`

    .. figure:: ../images/tutorial_spa_pre_process_modified.webp
      :alt: Pre-processing block on the project Graph

  * Open the :bdg-secondary:`Pre-processing` block to inspect results (you do not need to wait for the run to finish). Tabs typically include:

    .. md-tab-set::

      .. md-tab-item:: Plots

        .. figure:: ../images/tutorial_spa_pre_process_page.webp
          :alt: Dataset statistics

      .. md-tab-item:: Table

        .. figure:: ../images/tutorial_spa_pre_process_table.webp
          :alt: Table view

      .. md-tab-item:: Gallery

        .. figure:: ../images/tutorial_spa_pre_process_gallery.webp
          :alt: Gallery view

      .. md-tab-item:: Micrographs

        Drift trajectories, CTF profiles, and power spectra for each micrograph.
        Nested tabs under a micrograph include the datum-id view and, when present, ``Amyloid``, ``Half 1``, ``Half 2``, and ``Denoised``.

        .. figure:: ../images/tutorial_spa_pre_process_micrographs.webp
          :alt: Micrograph view

    .. tip::

      On the **Micrographs** tab, use the navigation bar to move between micrographs.
      Enable ``Generate half-micrographs`` on **Parameters** if you want the ``Half 1`` / ``Half 2`` nested tabs (even/odd half-micrographs, not Relion half-maps).
      See :doc:`/guide/picking2d` for picking details used in the next step.

  .. tip::

    You can also click :bdg-primary:`Import Workflow` and choose the Single-particle tutorial workflow to create a full block graph at once.
    Depending on your install, that workflow may still use :bdg-secondary:`Pre-processing (legacy)` with picking inside one block.

Step 4: Particle picking
------------------------

.. nextpyp:: Size-based particle detection on aligned micrographs (:fa:`stopwatch` ~1 min)
  :collapsible: open

  * Click on ``Micrographs`` (output of the :bdg-secondary:`Pre-processing` block) and select :bdg-primary:`Particle Picking`. The new block appears on the project page

  * Open the **Parameters** tab. Go to the **Particle detection** tab:

    .. md-tab-set::

      .. md-tab-item:: Particle detection

        * Set ``Particle radius (A)`` to 65

        * Set ``Detection method`` / ``Method`` to ``all``

        * Set ``Min distance (pixels)`` to 10

        * Set :fa:`cogs` **Resources** (for example ``Split, Threads`` to 7) if the form exposes them

  * Click :fa:`play` **Run**

  * Open :bdg-secondary:`Particle Picking` and check picks on the **Micrographs** tab

Step 5: Reference-based refinement
----------------------------------

.. nextpyp:: Reference-based particle alignment (:fa:`stopwatch` 3 min)
  :collapsible: open

  * Click on ``Particles`` (output of the :bdg-secondary:`Particle Picking` block) and select :bdg-primary:`Particle refinement`. The new block appears on the project page

  * Open the **Parameters** tab. Go to the **Sample** tab:

    .. figure:: ../images/tutorial_spa_coarse_dialog.webp
      :alt: File browser

    .. md-tab-set::
      .. md-tab-item:: Sample

        - Set ``Molecular weight (kDa)`` to 700

        - Set ``Particle radius (A)`` to 80

        - Set ``Particle symmetry`` to D7

        - Click on the **Particle Extraction** tab

        .. figure:: ../images/tutorial_spa_coarse_sample.webp
          :alt: File browser

      .. md-tab-item:: Particle Extraction

        - Set ``Box size (pixels)`` to 128

        - Set ``Image binning`` to 4

        - Click on the **Refinement** tab

        .. figure:: ../images/tutorial_spa_coarse_extract.webp
          :alt: File browser

      .. md-tab-item:: Refinement

        - Set the location of the ``Initial model`` by clicking on the icon :fa:`search`, navigating to the folder where you downloaded the data for the tutorial, selecting the file  `EMPIAR-10025_init_ref.mrc`, and clicking :bdg-primary:`Choose File`

        - Set ``Max resolution (A)`` to 8:7:6

        - Check ``Use signed correlation``

        - Set ``Last iteration`` to 5

        - Uncheck ``Skip refinement``

        - Check ``Use alignment priors``

        - Click on the **Reconstruction** tab

        .. figure:: ../images/tutorial_spa_coarse_refinement.webp
          :alt: File browser

      .. md-tab-item:: Reconstruction

        - Set ``Fraction of particles`` to 0

        .. figure:: ../images/tutorial_spa_coarse_reconstruction.webp
          :alt: File browser

  * Click :fa:`play` **Run**

    .. figure:: ../images/tutorial_spa_coarse_modified.webp
      :alt: File browser

    This process executes four rounds of global orientation search (iterations 2-5). The fraction of good particles at each iteration will be determined automatically (``Fraction of particles`` = 0) and used for reconstruction

  * Open the **View** tab of the :bdg-secondary:`Particle refinement` block to inspect the results:

    .. figure:: ../images/tutorial_spa_coarse_iter5.webp
      :alt: Iteration 5

Step 6: Filter bad particles
----------------------------

.. nextpyp:: Identify particles with low alignment scores (:fa:`stopwatch` 1 min)
  :collapsible: open

  * Click on ``Particles`` (output of :bdg-secondary:`Particle refinement` block) and select :bdg-primary:`Particle filtering`. The new block appears on the project page

  * Open the **Parameters** tab. Go to the **Particle filtering** tab:

    .. figure:: ../images/tutorial_spa_fine_dialog.webp
      :alt: File browser

    .. md-tab-set::
      .. md-tab-item:: Particle filtering

        - Check ``Automatic score threshold``

        - Set ``Min distance between particles (unbinned pixels/voxels)`` to 20

        - Select the ``Input parameter file`` by clicking on the icon :fa:`search` and selecting the file `sp-coarse-refinement-*_r01_05.par.bz2`

        - Check ``Generate reconstruction after filtering``

        - Check ``Permanently remove particles``

        - Click on the **Refinement** tab

      .. md-tab-item:: Refinement

        - Select the ``Initial model`` by clicking on the icon :fa:`search` and selecting the file `sp-coarse-refinement-*_r01_05.mrc`

  * Click :fa:`play` **Run** to execute particle cleaning and produce a reconstruction with only the clean particles

  * Open the **View** tab of the :bdg-secondary:`Particle filtering` block to look at the reconstruction after cleaning:

    .. figure:: ../images/tutorial_spa_cleaning_iter2.webp
      :alt: Iteration 2

Step 7: Particle refinement
---------------------------

.. nextpyp:: Reconstruction and additional refinement using 2x binned particles (:fa:`stopwatch` 9 min)
  :collapsible: open

  * Click on ``Particles`` (output of :bdg-secondary:`Particle filtering` block) and select :bdg-primary:`Particle refinement`. The new block appears on the project page

  * Open the **Parameters** tab. Go to the **Particle Extraction** tab:

    .. figure:: ../images/tutorial_spa_fine_dialog.webp
      :alt: File browser

    .. md-tab-set::

      .. md-tab-item:: Particle Extraction

        - Set ``Box size (pixels)`` to 256

        - Set ``Image binning`` to 2

        - Click on the **Refinement** tab

      .. md-tab-item:: Refinement

        - Select the ``Initial model`` by clicking on the icon :fa:`search` and selecting the file `sp-fine-refinement-*_r01_02.mrc`

        - Select the ``Input parameter file`` by clicking on the icon :fa:`search` and selecting the file `sp-fine-refinement-*_r01_02_clean.par.bz2`

        - Set ``Max resolution (A)`` to 6:4:3

        - Check ``Use signed correlation``

        - Set ``Last iteration`` to 6

        - Uncheck ``Skip refinement``

        - Set ``Search mode`` to local

  * Click :fa:`play` **Run** to launch the job

  * Open the **View** tab of the :bdg-secondary:`Particle refinement` block to inspect the results:

    .. figure:: ../images/tutorial_spa_fine_iter2.webp
      :alt: Iteration 2

    .. tip::

      Use the navigation bar at the top left of the page to look at the results for different iterations

Step 8: Create shape mask
-------------------------

.. nextpyp:: Use most recent reconstruction to build a shape mask (:fa:`stopwatch` <1 min)
  :collapsible: open

  * Click on ``Particles`` (output of :bdg-secondary:`Particle refinement` block) and select :bdg-primary:`Masking`. The new block appears on the project page

  * Open the **Parameters** tab. Enter parameter values for the **Masking** tab:

    .. md-tab-set::

      .. md-tab-item:: Masking

        - Select the ``Input map`` by clicking on the icon :fa:`search` and selecting the file `sp-coarse-refinement-*_r01_06.mrc`

        - Set ``Threshold for binarization`` to 0.3

  * Click :fa:`play` **Run** to launch the job

  * On the :bdg-secondary:`Masking` block, open :fa:`ellipsis-v`, choose :fa:`location-arrow` Show filesystem location (or the copy-path action), and copy the path for the next step

  * Open the **View** tab of the :bdg-secondary:`Masking` block to inspect the results of masking

Step 9: Local refinement
------------------------

.. nextpyp:: Additional refinement iterations using 2x binned data (:fa:`stopwatch` 2 min)
  :collapsible: open

  * Go one block upstream to the :bdg-secondary:`Particle refinement` block and open the **Parameters** tab (double-click). Go to the **Refinement** tab:

    .. md-tab-set::

      .. md-tab-item:: Refinement

        - Set ``Last iteration`` to 7

        - Select the ``Shape mask`` by clicking on the icon :fa:`search`, navigating to the path of the :bdg-secondary:`Masking` block copied above, and selecting the file `frealign/maps/mask.mrc`

  * Click :fa:`play` **Run**

  * Open the **View** tab of the :bdg-secondary:`Particle refinement` block to inspect the results:

    .. figure:: ../images/tutorial_spa_fine_iter7.webp
      :alt: Iteration 7

Step 10: Particle-based CTF refinement
--------------------------------------

.. nextpyp:: Per-particle CTF refinement using most recent reconstruction (:fa:`stopwatch` 9 min)
  :collapsible: open

  * Open the **Parameters** tab of the :bdg-secondary:`Particle refinement` block (double-click). Go to the **Refinement** tab:

  .. md-tab-set::

    .. md-tab-item:: Refinement

      - Set ``Last iteration`` to 8

      - Click on the **Constrained refinement** tab

    .. md-tab-item:: Constrained refinement

      - Set ``Number of regions`` to 8,8

      - Check ``Refine CTF per-particle``

  * Click :fa:`play` **Run**

  * Open the **View** tab of the :bdg-secondary:`Particle refinement` block to inspect the results

Step 11: Movie frame refinement
-------------------------------

.. nextpyp:: Particle-based movie-frame alignment and data-driven exposure weighting (:fa:`stopwatch` 8 min)
  :collapsible: open

  * Click ``Particles`` (output of :bdg-secondary:`Particle refinement` block) and select :bdg-primary:`Movie refinement`. The new block appears on the project page

  * Open the **Parameters** tab. Go to the **Refinement** tab:

    .. md-tab-set::

      .. md-tab-item:: Refinement

        - Select the ``Initial model`` by clicking on the icon :fa:`search` and selecting the file `sp-coarse-refinement-*_r01_08.mrc`

        - Select the ``Input parameter file`` by clicking on the icon :fa:`search` and selecting the file `sp-coarse-refinement-*_r01_08.par.bz2`

        - Set ``Max resolution (A)`` to 3

        - Set ``Last iteration`` to 3

        - Check ``Skip refinement``

        - Go to the **Constrained refinement** tab

      .. md-tab-item:: Constrained refinement

        - Set ``Last exposure for refinement`` to 60

        - Check ``Movie frame refinement``

        - Check ``Regularize translations``

        - Set ``Spatial sigma`` to 15

        - Go to the **Reconstruction** tab

      .. md-tab-item:: Reconstruction

        - Check ``Apply dose weighting``

  * Click :fa:`play` **Run** to launch Movie refinement

  * Open the **View** tab of the :bdg-secondary:`Movie refinement` block to inspect the results:

    .. figure:: ../images/tutorial_spa_movie_iter3.webp
      :alt: Iteration 3

Step 12: Refinement after movie frame refinement
------------------------------------------------

.. nextpyp:: Additional refinement using new frame alignment parameters (:fa:`stopwatch` 8 min)
  :collapsible: open

  * Open the **Parameters** tab of the :bdg-secondary:`Movie refinement` block (double-click). Go to the **Refinement** tab:

    .. md-tab-set::

      .. md-tab-item:: Refinement

        - Set ``Last iteration`` to 4

        - Uncheck ``Skip refinement``

        - Click on the **Constrained refinement** tab

      .. md-tab-item:: Constrained refinement

        - Uncheck ``Movie frame refinement``

  * Click :fa:`play` **Run**

  * Open the **View** tab of the :bdg-secondary:`Movie refinement` block to inspect the results:

    .. figure:: ../images/tutorial_spa_final_map.webp
      :alt: Final map

Step 13: Map sharpening
-----------------------

.. nextpyp:: Apply B-factor weighting in frequency space (:fa:`stopwatch` <1 min)
  :collapsible: open

  * Click ``Frames`` (output of :bdg-secondary:`Movie refinement` block) and select :bdg-primary:`Post-processing`. The new block appears on the project page

  * Open the **Parameters** tab. Go to the **Post-processing** tab:

    .. md-tab-set::

      .. md-tab-item:: Post-processing

        - Select the ``First half map`` by clicking on the icon :fa:`search` and selecting the file `sp-flexible-refinement-*_r01_half1.mrc`

        - Set ``Threshold value`` to 0.5

        - Set ``B-factor method`` to adhoc

        - Set ``Adhoc value (A^2)`` to -50

  * Click :fa:`play` **Run**

  * Open the **View** tab of the :bdg-secondary:`Post-processing` block to inspect the results:

    .. figure:: ../images/tutorial_spa_post_processing.webp
      :alt: Post processing

.. info::

  Running times were measured running micrographs in parallel on nodes with 124 vCPUs, 720GB RAM, and 3TB of local SSDs
