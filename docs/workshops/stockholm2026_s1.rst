#######################################################
SciLifeLab workshop: on-the-fly data processing (demo)
#######################################################

In this session you **watch** a live demo. We stream data into ``nextPYP`` as if it were coming off the microscope, and watch it being processed automatically, from raw movies to particles and 2D classes.

Use this time to log in and look around: the demo sessions are shared with the ``Workshop`` group, so you can open them in your own browser.

.. dropdown:: 🔎 Why process on the fly?
  :open:

  Collecting a tomography dataset takes hours to days of microscope time. Processing data as it arrives tells you *during* the session whether the ice is too thick, the tilt-series are misaligned, or there are particles where you expected them, so you can change the targeting or stop early instead of finding out a week later.

Log in and orient yourself (5 min)
==================================

.. nextpyp:: Your account
  :collapsible: open

  * Open the workshop instance and log in with the username and password you set up.

  * The **Projects** page lists your projects (empty for now). The :bdg-primary:`Go to Sessions` button opens on-the-fly sessions.

  * Open **Sessions** and find the sessions shared with the ``Workshop`` group.

What to watch for in the demo (25 min)
======================================

.. admonition:: Demo cheat sheet
  :class: tip

  **EMPIAR-10025** (single-particle). Start a single-particle session and set:

  .. list-table::
    :header-rows: 1
    :widths: 55 45

    * - Parameter
      - Value
    * - Raw data ``Location``
      - ``/fastrs/bartesaghi/nextpyp/workshop/10025/*.tif``
    * - Gain reference ``Location``
      - ``/fastrs/bartesaghi/nextpyp/workshop/10025/Gain.mrc``
    * - ``Flip vertically``
      - on
    * - ``Pixel size (A)``
      - 0.66
    * - ``Acceleration voltage (kV)``
      - 300
    * - ``Particle radius (A)``
      - 75
    * - ``Method``
      - all
    * - ``Min distance (pixels)``
      - 40
    * - ``Run 2D classification``
      - on
    * - ``Minimum number of particles``
      - 2000
    * - ``Incremental number of particles``
      - 500
    * - ``Number of classes``
      - 40
    * - ``Box size (pixels)``
      - 256
    * - ``Image binning``
      - 2
    * - ``Mask radius (A)``
      - 90
    * - Data pre-processing ``Threads``
      - 4
    * - 2D classification ``Threads``
      - 128
    * - Processing ``Threads``
      - 7

  **EMPIAR-10164** (tomography). Start a tomography session **without particle picking** and leave ``Generate half-tomograms`` off. The 2D classification settings are ready for when picking is added in Session 2:

  .. list-table::
    :header-rows: 1
    :widths: 55 45

    * - Parameter
      - Value
    * - Raw data ``Location``
      - ``/fastrs/bartesaghi/nextpyp/workshop/10164/TS_*.tif``
    * - ``Pixel size (A)``
      - 1.35
    * - ``Acceleration voltage (kV)``
      - 300
    * - ``Tilt-axis angle (degrees)``
      - 85.3
    * - ``Number of tilts``
      - 41
    * - ``Frame pattern``
      - ``TILTSERIES_SCANORD_ANGLE.tif``
    * - ``Max resolution (A)`` (CTF)
      - 5
    * - ``Erase fiducials``
      - on
    * - ``Run 2D classification``
      - on
    * - ``Minimum number of particles``
      - 5000
    * - ``Incremental number of particles``
      - 2500
    * - ``Box size (pixels)``
      - 94
    * - ``Mask radius (A)``
      - 300
    * - ``Fraction of particles to use``
      - 1
    * - ``Starting high-resolution``
      - 80
    * - ``Max resolution (A)``
      - 22
    * - Data pre-processing ``Threads``
      - default
    * - Processing ``Threads``
      - 11
    * - 2D classification ``Threads``
      - 128

.. nextpyp:: Groups and sharing
  :collapsible: open

  * Sessions and projects belong to users and can be shared with **groups**, so a facility can give a user group access to their own data only.

.. nextpyp:: Single-particle session (EMPIAR-10025)
  :collapsible: open

  * The same application processes single-particle data: motion correction, CTF estimation, particle picking and 2D classification run as movies arrive.

  * Note the **Plots**, **Table** and **Gallery** views, which update as new data comes in.

  * Under **View**, look at **Scatter** (plot any two table columns and lasso micrographs), **Micrographs** (step through micrographs one at a time) and **2D Classes** (class averages from the session).

.. nextpyp:: Tomography sessions (EMPIAR-10164, EMPIAR-11306)
  :collapsible: open

  * Each tilt-series is processed as soon as all its tilts have arrived: frame alignment, tilt-series alignment, CTF estimation and tomogram reconstruction. Particle picking can also be added.

  * The HIV-1 VLP session (EMPIAR-10164) starts **without particle picking**. We'll come back to it in :doc:`Session 2 </workshops/stockholm2026_s2>`, after geometry-based picking, to add picking to the running session.

  * Raw data can be **linked**, **copied** or **moved** from the microscope into the session folder.

  .. warning::

    Deleting a session whose raw data transfer was set to ``Move`` deletes the raw data too.

.. nextpyp:: Monitoring, resources and storage
  :collapsible: open

  * The **Daemons** panel shows each step of the pipeline and its status.

  * Resource limits (threads, memory, GPUs) are set per session.

  * ``nextPYP`` does not store frame averages or particle stacks permanently, which keeps the storage footprint small. The demo shows how much disk space these sessions take.

.. dropdown:: 🏭 Facility note
  :color: info

  The number of sessions that can run concurrently is only limited by the available compute resources.

  Sessions can be exported in ``.star`` format for downstream processing in other software (the status of each export shows up in the **Exports** card of the **Data I/O** tab), or imported into a project to continue towards structure determination. Importing a session into a project avoids unnecessary re-calculation: processing continues from where the session left off. From a project, you can import either just the micrographs/tilt-series, or the micrographs/tilt-series together with their particles. We demonstrate this in Session 2 with an imported session (EMPIAR-11306).

  For a step-by-step version you can follow on your own, see the :doc:`tomography session tutorial </tutorials/stream_tomo>`.

Next: :doc:`Session 2 </workshops/stockholm2026_s2>`.
