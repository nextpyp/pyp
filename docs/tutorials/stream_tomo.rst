##################
Tomography session
##################

This tutorial shows how to process tilt-series on-the-fly during data collection.

.. admonition::

  * A sample session is available in `the demo instance of nextPYP <https://demo.nextpyp.app/#/session/tomography/ezlP0oGzfmCPUkqB>`_.

``nextPYP`` streaming sessions use three parallel daemon tracks (shown in the **Daemons** panel):

* **File transfer** — copy, move, or link tilt movies from the microscope computer into the session folder

* **Data pre-processing** — frame alignment, tilt-series alignment, CTF estimation, tomogram reconstruction, and particle picking

* **2D Classification** — optional quality monitoring while data arrives

Use :fa:`play` **Start** / :fa:`ban` **Cancel** (which becomes **Canceling…**) on the session status bar to start the session or cancel all daemons. **File transfer** exposes :bdg-danger:`Stop` for that track only. The other tracks expose :bdg-info:`Restart`, :bdg-warning:`Clear`, and :bdg-danger:`Stop`. Each track also has a **Logs** control.

A session page has three top-level tabs: **View**, **Parameters**, and **Data I/O**.

Step 1: Create a new session
----------------------------

.. nextpyp:: Streaming is organized in **Sessions** (reachable from **Projects** via :bdg-primary:`Go to Sessions`). Create a new session for each data collection run
  :collapsible: open

  * From **Projects**, click :bdg-primary:`Go to Sessions`

    .. figure:: ../images/tutorial_stream_tomo_sessions_list.webp
      :alt: Sessions list

  * Start a tomography session with :bdg-primary:`Start Tomography`

  * Open the **Parameters** tab. On the ``Session`` tab, set ``Name`` and ``Group`` (see :doc:`Administration</reference/admin>` to create and assign users to groups). *Optional*: change ``Location`` and ``Folder name`` for where session files are stored (these cannot be changed after the session is created)

    .. figure:: ../images/tutorial_stream_tomo_parameters.webp
      :alt: Session parameters

  * Configure processing under the remaining parameter tabs:

    .. md-tab-set::

      .. md-tab-item:: Raw data

        * Set ``Location`` of the raw data by clicking the icon :fa:`search` and navigating to the folder (or file pattern) where tilt-series are written

        * Continue to the **Gain reference** tab

      .. md-tab-item:: Gain reference

        * Specify the path and parameters for the gain reference

        * Continue to the **Microscope parameters** tab

      .. md-tab-item:: Microscope parameters

        * Set ``Pixel size (A)``, ``Acceleration voltage (kV)``, and the approximate ``Tilt-axis angle (degrees)``

        * Continue to the **Session settings** tab

      .. md-tab-item:: Session settings

        * Set ``Number of tilts`` to the number of tilts in each tilt-series. This tells ``nextPYP`` when a tilt-series is complete and ready to process

        * Choose a ``Raw data transfer`` method: ``move``, ``copy``, or ``link``. **Warning**: ``move`` transfers raw data into the session folder and deletes it from the original location

        * Continue to the **Frame alignment** tab

      .. md-tab-item:: Frame alignment

        * Enable ``No movie frames`` if acquiring each tilt as a single image. Otherwise, set ``Frame pattern`` so ``nextPYP`` knows which files belong to each tilt-series

        * Continue to the :fa:`cogs` **Resources** tab

      .. md-tab-item:: :fa:`cogs` Resources

        * Set ``Split, Threads`` and other relevant parameters (see :doc:`Computing resources</reference/computing>`)

  * Click :bdg-primary:`Save`


Step 2: Launch the session
--------------------------

.. nextpyp:: Start data transfer and pre-processing
  :collapsible: open

  * On the session status bar, click :fa:`play` **Start**. This starts **File transfer** and also **Data pre-processing** and **2D Classification** unless you enabled ``Skip pre-processing (data transfer only)`` under **Session settings**

  * Use :fa:`ban` **Cancel** on the status bar to cancel all daemons (the chip shows **Canceling…** until they finish). Use :bdg-danger:`Stop` on a **Daemons** track to stop that track only

    .. figure:: ../images/tutorial_stream_tomo_daemons_view.webp
      :alt: View tab with Daemons panel

  * Open the **Data I/O** tab to monitor **Storage**, **File Transfers**, **Transfer Speeds**, and **Exports**

    .. figure:: ../images/tutorial_stream_tomo_data_io.webp
      :alt: Data I/O tab

  * Inspect results under **View** using the **Plots**, **Table**, **Gallery**, **Tilt Series**, and **2D Classes** tabs.
    On **Tilt Series**, nested tabs include ``Tilts``, ``Alignment``, ``CTF``, and ``Tomogram``, plus ``Half 1`` / ``Half 2`` / ``Denoised`` / ``Segmentation`` when those products exist

    .. md-tab-set::

      .. md-tab-item:: Plots

        .. figure:: ../images/tutorial_stream_tomo_plots.webp
          :alt: Plots view

      .. md-tab-item:: Table

        .. figure:: ../images/tutorial_stream_tomo_table.webp
          :alt: Table view

      .. md-tab-item:: Gallery

        .. figure:: ../images/tutorial_stream_tomo_gallery.webp
          :alt: Gallery view

      .. md-tab-item:: Tilt Series

        .. figure:: ../images/tutorial_stream_tomo_detail.webp
          :alt: Tilt Series view

      .. md-tab-item:: 2D Classes

        .. figure:: ../images/tutorial_stream_tomo_classes2d.webp
          :alt: 2D Classes view

Step 3 (optional): Change processing parameters
-----------------------------------------------

.. nextpyp:: Change data processing parameters during a session
  :collapsible: open

  * Open **Parameters**, adjust settings, and click :bdg-primary:`Save`

  * In the **Daemons** panel, :bdg-info:`Restart` the **Data pre-processing** track (and **2D Classification** if you use it) so the new settings take effect

Step 4: Copy or delete a session
--------------------------------

.. nextpyp:: Copy settings from an existing session or delete a session
  :collapsible: open

  * From the **Sessions** list, open the row menu (:fa:`ellipsis-v`) and choose **Copy settings**, or open a session and click the copy icon :fa:`clone` in the session toolbar

  * To delete a session, use **Delete** in the row menu or the trash icon :fa:`trash` in the session toolbar. This removes the session and files produced during pre-processing. Running sessions must be canceled before they can be deleted

  * To remove processed files while keeping the session configuration, use the eraser icon :fa:`eraser` in the session toolbar

Step 5 (optional): Filter and export tilt-series
------------------------------------------------

.. nextpyp:: Filter tilt-series and export in star format
  :collapsible: open

  * Under **View** → **Table**, build a filter with :bdg-primary:`Add filter` (live match; see :doc:`/guide/filters`). Type a filter name and click :bdg-primary:`Save`. Use the **Status** column or **Detail** pane to include/exclude rows as needed, then :bdg-primary:`Save` again

    .. figure:: ../images/tutorial_stream_tomo_filter_export.webp
      :alt: Table filters and export

  * Click :bdg-primary:`Export` to export in ``star`` format. A dialog asks for resource parameters for the export job. After you confirm with :bdg-primary:`Export`, the job appears under **Data I/O** → **Exports**. Use the location icon :fa:`location-arrow` to open the exported path
