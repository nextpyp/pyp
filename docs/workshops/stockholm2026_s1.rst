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

.. nextpyp:: Groups and sharing
  :collapsible: open

  * Sessions and projects belong to users and can be shared with **groups**, so a facility can give a user group access to their own data only.

.. nextpyp:: Single-particle session (EMPIAR-10025)
  :collapsible: open

  * The same application processes single-particle data: motion correction, CTF estimation, particle picking and 2D classification run as movies arrive.

  * Note the **Plots**, **Table** and **Gallery** views, which update as new data comes in.

.. nextpyp:: Tomography sessions (EMPIAR-10164, EMPIAR-11306)
  :collapsible: open

  * Each tilt-series is processed as soon as all its tilts have arrived: frame alignment, tilt-series alignment, CTF estimation, tomogram reconstruction and particle picking.

  * For the HIV-1 VLPs (EMPIAR-10164), virions are detected and Gag is picked on their surface automatically; 2D classes are updated as particles accumulate.

  * :bdg-primary:`Restart` re-runs only what is needed after you change a parameter; :bdg-primary:`Clear` starts from scratch.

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

  Sessions can be exported in ``.star`` format for downstream processing in other software, or imported into a project to continue towards structure determination. Session 2 uses an imported session (EMPIAR-11306).

  For a step-by-step version you can follow on your own, see the :doc:`tomography session tutorial </tutorials/stream_tomo>` and the :doc:`NYSBC on-the-fly practical </workshops/nysbc_day2>`.

Next: :doc:`Session 2 </workshops/stockholm2026_s2>`.
