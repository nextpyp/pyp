#######################
Single-particle session
#######################

This tutorial shows how to process micrographs on-the-fly during data collection.

.. admonition::

  * A sample session is available in `the demo instance of nextPYP <https://demo.nextpyp.app/#/session/singleParticle/ezhDW8jzkdLCAzWP>`_.

``nextPYP`` streaming sessions use three parallel daemon tracks (shown in the **Daemons** panel):

* **File transfer** — copy, move, or link movies from the microscope computer into the session folder

* **Data pre-processing** — frame alignment, CTF estimation, and particle picking

* **2D Classification** — monitor particle quality while data arrives

Use :fa:`play` **Start** / :fa:`ban` **Cancel** (which becomes **Canceling…**) on the session status bar to start the session or cancel all daemons. **File transfer** exposes :bdg-danger:`Stop` for that track only. The other tracks expose :bdg-info:`Restart`, :bdg-warning:`Clear`, and :bdg-danger:`Stop`. Each track also has a **Logs** control.

A session page has three top-level tabs: **View**, **Parameters**, and **Data I/O**.

Step 1: Create a new session
----------------------------

.. nextpyp:: Streaming is organized in **Sessions** (reachable from **Projects** via :bdg-primary:`Go to Sessions`). Create a new session for each data collection run
  :collapsible: open

  * Go to **Projects** and click :bdg-primary:`Go to Sessions`

    .. figure:: ../images/tutorial_stream_spa_sessions_list.webp
      :alt: Sessions list

  * Start a single-particle session with :bdg-primary:`Start Single-Particle`

  * Open the **Parameters** tab. On the ``Session`` tab, set ``Name`` and ``Group`` (see :doc:`Administration</reference/admin>` to create and manage user groups). *Optional*: change ``Location`` and ``Folder name`` for where session files are stored (these cannot be changed after the session is created)

    .. figure:: ../images/tutorial_stream_spa_parameters.webp
      :alt: Session parameters

  * Configure processing under the remaining parameter tabs:

    .. md-tab-set::

      .. md-tab-item:: Raw data

        * Set ``Location`` of the raw movies by clicking the icon :fa:`search` and navigating to the folder (or file pattern) where movies are written

        * Continue to the **Gain reference** tab

      .. md-tab-item:: Gain reference

        * Specify the path and parameters for the gain reference as needed

        * Continue to the **Microscope parameters** tab

      .. md-tab-item:: Microscope parameters

        * Set ``Pixel size (A)`` and ``Acceleration voltage (kV)``

        * Continue to the **Session settings** tab

      .. md-tab-item:: Session settings

        * Choose a ``Raw data transfer`` method: ``move``, ``copy``, or ``link``. **Warning**: ``move`` transfers raw data into the session folder and deletes it from the original location

        * Continue to the **Particle detection** tab

      .. md-tab-item:: Particle detection

        * Set ``Particle radius (A)``

        * Select ``auto`` or ``all`` as the ``Method``

        * Continue to the :fa:`cogs` **Resources** tab

      .. md-tab-item:: :fa:`cogs` Resources

        * Set ``Split, Threads`` and other resources as needed (see :doc:`Computing resources</reference/computing>`)

  * Click :bdg-primary:`Save`


Step 2: Launch the session
--------------------------

.. nextpyp:: Start data transfer and pre-processing
  :collapsible: open

  * On the session status bar, click :fa:`play` **Start**. This starts **File transfer** and also **Data pre-processing** and **2D Classification** unless you enabled ``Skip pre-processing (data transfer only)`` under **Session settings**

  * Use :fa:`ban` **Cancel** on the status bar to cancel all daemons (the chip shows **Canceling…** until they finish). Use :bdg-danger:`Stop` on a **Daemons** track to stop that track only

    .. figure:: ../images/tutorial_stream_spa_daemons_view.webp
      :alt: View tab with Daemons panel

  * Open the **Data I/O** tab to monitor **Storage**, **File Transfers**, **Transfer Speeds**, and **Exports**

    .. figure:: ../images/tutorial_stream_spa_data_io.webp
      :alt: Data I/O tab

  * Inspect results under **View** using the **Plots**, **Table**, **Gallery**, **Micrographs**, and **2D Classes** tabs.
    On **Micrographs**, open nested tabs such as ``Half 1`` / ``Half 2`` (if ``Generate half-micrographs`` is on) or ``Denoised`` when those products exist

    .. md-tab-set::

      .. md-tab-item:: Plots

        .. figure:: ../images/tutorial_stream_spa_plots.webp
          :alt: Plots view

      .. md-tab-item:: Table

        .. figure:: ../images/tutorial_stream_spa_table.webp
          :alt: Table view

      .. md-tab-item:: Gallery

        .. figure:: ../images/tutorial_stream_spa_gallery.webp
          :alt: Gallery view

      .. md-tab-item:: Micrographs

        .. figure:: ../images/tutorial_stream_spa_detail.webp
          :alt: Micrographs view

      .. md-tab-item:: 2D Classes

        .. figure:: ../images/tutorial_stream_spa_classes2d.webp
          :alt: 2D Classes view

Step 3 (optional): Change processing parameters
-----------------------------------------------

.. nextpyp:: Change data processing parameters during a session
  :collapsible: open

  * Open **Parameters**, adjust settings, and click :bdg-primary:`Save`

  * In the **Daemons** panel, :bdg-info:`Restart` the **Data pre-processing** and/or **2D Classification** tracks so the new settings take effect

Step 4: Copy or delete a session
--------------------------------

.. nextpyp:: Copy settings from an existing session or delete a session
  :collapsible: open

  * From the **Sessions** list, open the row menu (:fa:`ellipsis-v`) and choose **Copy settings**, or open a session and click the copy icon :fa:`clone` in the session toolbar

  * To delete a session, use **Delete** in the row menu or the trash icon :fa:`trash` in the session toolbar. This permanently removes the session and associated files. Running sessions must be canceled before they can be deleted

  * To remove processed files while keeping the session configuration, use the eraser icon :fa:`eraser` in the session toolbar

Step 5 (optional): Filter and export micrographs
------------------------------------------------

.. nextpyp:: Filter micrographs and export in star format
  :collapsible: open

  * Under **View** → **Table**, build a filter with :bdg-primary:`Add filter` (live match; see :doc:`/guide/filters`). Type a filter name and click :bdg-primary:`Save`. Use the **Status** column or **Detail** pane to include/exclude rows as needed, then :bdg-primary:`Save` again

    .. figure:: ../images/tutorial_stream_spa_filter_export.webp
      :alt: Table filters and export

  * Click :bdg-primary:`Export` to export in ``star`` format. A dialog asks for resource parameters for the export job. After you confirm with :bdg-primary:`Export`, the job appears under **Data I/O** → **Exports**. Use the location icon :fa:`location-arrow` to open the exported path
