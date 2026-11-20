==============
Overview of UI
==============

This page introduces the main pieces of the ``nextPYP`` web interface: the **Projects** page, project views, blocks, the **Jobs/Run** panel, and **Sessions**.
If you are new to ``nextPYP``, skim this page once, then follow a :doc:`tutorial</tutorials/spa_empiar_10025>` end to end.

Projects
========

* The **Projects** page :fa:`folder-open` is the top-level home of ``nextPYP``. From here you create, open, star, search, and share projects, and jump to streaming **Sessions**.

  .. figure:: ../images/projects_empty.webp
    :alt: Empty Projects page

* Primary actions include :bdg-primary:`Create new project`, :bdg-primary:`Import Project`, and :bdg-primary:`Go to Sessions`. Search uses the ``Search projects…`` box. Filter with ``My Projects`` / ``Shared Projects`` / ``All Projects``, and toggle **Starred only**.
* Double-click a project to open it, or use the actions menu (:fa:`ellipsis-v`) → :fa:`eye` **Open**. The same menu also has :fa:`i-cursor` **Rename**, :fa:`server` **SLURM cluster**, **Sharing**, **Get location**, :fa:`file-export` **Export project**, and **Delete**. Each project has a star control. You can also **Rename** the open project from its toolbar menu. The account menu has :fa:`sign-out-alt` **Logout**. From **Your Account** → :fa:`bell` **Alarms**, configure Slack, Teams, Discord, or email notifications for runs, sessions, transfers, and low disk space (see :doc:`/guide/alarms`).
* **SLURM cluster** chooses which login node submits this project's jobs when the site has more than one. Jobs already in the queue stay on the node that accepted them. See :doc:`/reference/config`.
* :fa:`file-export` **Export project**, and **Export selected …** on a Graph selection, write a bundle you can bring back with :bdg-primary:`Import Project`. Progress stays on the **Running Jobs** summary until the transfer finishes. **Copy selected** can also copy the block files when you turn on ``Copy files and data``.
* A **Running Jobs** summary on the right shows work across projects.
* Switch between **Grid** and **List** layouts when you need denser browsing.

* Open a project (double-click or :fa:`ellipsis-v` → :fa:`eye` **Open**) and work with its connected blocks.

  .. figure:: ../images/tutorial_tomo_open.webp
    :alt: Open project in Graph view


Blocks
======

Each **Block** is one unit of processing (import, pre-processing, picking, refinement, masking, and so on).
Blocks expose parameters and results; a project is a directed graph of compatible blocks.

.. figure:: ../images/overview_blocks_view.webp
  :alt: Project Graph view with blocks

Inside a project you can switch among:

* **Graph** view — the block diagram (default for wiring pipelines)
* **List** view — a compact list of blocks
* **Gallery** view — visual browsing of block outputs

Toolbar actions include :bdg-primary:`Import Data`, :bdg-primary:`Import Workflow`, and the **Selection** menu (for example **Select All**, **Run selected**, **Copy selected**, :bdg-primary:`Export as workflow …`, **Delete selected ...**).

Opening a block shows an integrated page with two tabs:

* **View** — plots, tables, galleries, and other results
* **Parameters** — the block argument form. Changes autosave; the footer has :bdg-primary:`Reset` (defaults) and :bdg-primary:`Retrieve from last run`

On **View**, most preprocess / pick / denoise blocks also expose a live image tab:

* **Micrographs** (single-particle) — navigate micrographs one at a time
* **Tilt Series** or **Tomograms** (tomography; which label appears depends on the block) — navigate tilt-series / tomograms

Inside that live tab, each datum has its own nested tabs. Common ones:

* Datum id (or ``Tilts`` / ``Alignment`` / ``CTF`` / ``Tomogram`` on **Tilt Series**) — motion, CTF, and the primary reconstruction / average
* ``Half 1`` / ``Half 2`` — even/odd half-micrographs or half-tomograms, when ``Generate half-micrographs`` or ``Generate half-tomograms`` was enabled (and the files exist)
* ``Denoised`` — denoised micrograph or tomogram (denoising and some picking / train-eval blocks)
* ``Segmentation`` — segmented volumes when that product is available
* ``Amyloid`` — amyloid preview imagery on some SPA preprocess / pick paths
* A log tab for per-datum processing output

These nested tabs appear only when the corresponding product is present; download badges on each tab fetch the matching ``.mrc`` / ``.rec`` file.

.. note::

  ``Half 1`` / ``Half 2`` are **not** Relion gold-standard half-maps.
  They are even/odd frame (SPA) or half-tilt / half-frame (tomo) products used for denoising and inspection.

Use :fa:`play` **Run** / :fa:`stop` **Stop** (which becomes **Stopping…**) on the block status bar for the current block. Cluster logs are opened from the **Jobs** tab of the **Jobs/Run** panel (and dock at the bottom; you can maximize them).

.. tip::

  - In Graph view, **left-drag** on empty canvas pans; **right-drag** draws a selection box around blocks (blocks fully inside the box are selected). Click a block title to toggle its selection
  - Drag a selected block to move the whole selection together
  - Use the **Selection** menu for **Select All**, **Deselect All**, and bulk actions on the current selection
  - A zoom **minimap** helps navigate large graphs
  - ``Find block`` (toolbar search, shortcut ``/``) locates a block by name or number and zooms the Graph onto it
  - Blocks missing required parameters are highlighted in red on Graph, List, and Gallery views (tooltip: “This block is missing required parameters”)
  - You can create any compatible block type from the Block page; new blocks are not opened automatically. Choosing a type from **Import Data** or a socket menu creates the block immediately with defaults — open **Parameters** to configure it (autosave). There is no Save / Save and Run
  - :fa:`clone` **Copy** on a block (or **Copy selected**) duplicates the block with the same inputs and parameters and opens **Parameters** on the copy


Sessions
--------

Streaming data collection lives under **Sessions** (from **Projects**, click :bdg-primary:`Go to Sessions`).
A session page has three tabs: **View**, **Parameters**, and **Data I/O**, plus a **Daemons** side panel for file transfer and on-the-fly processing.
Inside **View**, **2D Classes** shows the class averages from the session, including FREALIGN and cisTEM averages, and lets you select classes the same way a :bdg-secondary:`Class Selection` block does. **Scatter** is on the same **View** tab.
Use :fa:`play` **Start** / :fa:`ban` **Cancel** (which becomes **Canceling…**) on the session status bar to start the session or cancel all daemons.
See the :doc:`single-particle</tutorials/stream_spr>` and :doc:`tomography</tutorials/stream_tomo>` session tutorials.


Block connectivity
------------------

Each block has typed inputs and outputs. ``nextPYP`` only allows connections when types are compatible
(for example ``Movies`` → pre-processing, or Relion refinement particles → ``M-core refinement`` where allowed).
Incompatible links are rejected in the UI.

Common socket names include ``Movies``, ``Tilt-series``, ``Micrographs``, ``Tomograms``, ``Particles``, ``Frames``, ``Particle classes``, and specialty sockets such as ``DRGN model``, ``MiLoPYP particles``, or ``Segmentation (open)``.


Types
-----

Single-particle and tomography projects share the same interaction model but offer different block catalogs.
Names below match the labels shown in the app (use these exact strings in other docs).

.. md-tab-set::

  .. md-tab-item:: Single-particle

    .. nextpyp:: :fa:`layer-group` Import

      **Description**: Use :bdg-primary:`Import Data` (**Single Particle** tab): :bdg-primary:`Raw Data`, :bdg-primary:`From nextPYP`, :bdg-primary:`From nextPYP (particles)`, or :bdg-primary:`From Relion` (plus collapsed **Legacy import options**). See :doc:`/guide/import_export`.

      Common blocks: :bdg-secondary:`Single Particle (from Raw Data)`, :bdg-secondary:`Single Particle (from nextPYP)`, :bdg-secondary:`Single Particle (particles from nextPYP)`, :bdg-secondary:`Single Particle (from Star)`, and legacy :bdg-secondary:`Single Particle (from Project)` / :bdg-secondary:`Single Particle (from Session)`.

      **Output**: ``Movies`` (or related particle/micrograph sockets depending on the import path)

    .. nextpyp:: :fa:`chart-bar` Pre-processing

      **Description**: Movie frame alignment and CTF estimation without bundling picking into the same block.

      Block: :bdg-secondary:`Pre-processing` (prefer this over :bdg-secondary:`Pre-processing (legacy)`, which still combines older workflows).

      The **View** tab includes **Scatter**, which plots any two table columns and lets you lasso micrographs. Save the lasso under a name and combine it with table filters.

      **Input**: ``Movies``

      **Output**: ``Micrographs`` / intermediate products for downstream picking and filtering blocks

    .. nextpyp:: :fa:`hand-sparkles` Denoising

      **Description**: Micrograph denoising (including Topaz train/eval flows).

      Blocks: :bdg-secondary:`Denoising`, :bdg-secondary:`Denoising (train)`, :bdg-secondary:`Denoising (eval)`.

      **Input** / **Output**: micrograph-oriented sockets (see the block form)

    .. nextpyp:: :fa:`draw-polygon` Segmentation / :fa:`gem` prismPYP

      **Description**: Micrograph segmentation and self-supervised micrograph evaluation (:doc:`prismPYP</guide/prismpyp>`).

      Blocks: :bdg-secondary:`Segmentation`, :bdg-secondary:`prismPYP`.

    .. nextpyp:: :fa:`crosshairs` Particle picking

      **Description**: Size-based, template, neural-network, amyloid/filament, and related picking methods as dedicated blocks.

      Blocks: :bdg-secondary:`Particle Picking`, :bdg-secondary:`Particle picking (train)`, :bdg-secondary:`Particle picking (eval)`.

      **Output**: ``Particles``

    .. nextpyp:: :fa:`dot-circle` Particle refinement / classification

      **Description**: Particle alignment, 2D classification, and related refinement.

      Blocks: :bdg-secondary:`Particle refinement`, :bdg-secondary:`Particle Extraction`, :bdg-secondary:`2D Classification`, :bdg-secondary:`Class Selection`, :bdg-secondary:`Continuous Heterogeneity`.

      :bdg-secondary:`Particle Extraction` sits between picking and :bdg-secondary:`2D Classification`, and can also follow class selection or a Relion 3D block when you want to re-extract.

    .. nextpyp:: :fa:`cube` Relion

      **Description**: Relion ab-initio, 3D classification, Refine3D, CTF refinement, Bayesian polishing, and helical reconstruction. See :doc:`/guide/relion`.

      Blocks: :bdg-secondary:`Relion 3D initial reference`, :bdg-secondary:`Relion 3D classification`, :bdg-secondary:`3D Class Selection`, :bdg-secondary:`Relion refinement`, :bdg-secondary:`Relion CTF refinement`, :bdg-secondary:`Relion Bayesian polishing`, :bdg-secondary:`Relion helical reconstruction`, :bdg-secondary:`Map operations`.

      :bdg-secondary:`Relion CTF refinement` and :bdg-secondary:`Relion Bayesian polishing` are still in the **Preview** menu. The other Relion blocks are in the regular catalog.

      Native :bdg-secondary:`Particle refinement` cannot feed Relion or :bdg-secondary:`2D Classification`.

      **Input**: ``Particles``

      **Output**: ``Particles``

    .. nextpyp:: :fa:`filter` Particle filtering

      **Description**: Remove bad particles before downstream analysis.

      Block: :bdg-secondary:`Particle filtering`

      **Input** / **Output**: ``Particles``

    .. nextpyp:: :fa:`film` Movie refinement

      **Description**: Per-particle movie frame alignment and dose weighting.

      Block: :bdg-secondary:`Movie refinement`

      **Input**: ``Particles`` or ``Frames``

      **Output**: ``Frames``

    .. nextpyp:: :fa:`crop` Masking / :fa:`star` Post-processing

      **Description**: Shape masks, sharpening, and FSC plots (single-particle projects).

      Blocks: :bdg-secondary:`Masking`, :bdg-secondary:`Post-processing`

  .. md-tab-item:: Tomography

    .. nextpyp:: :fa:`cubes` Import

      **Description**: Use :bdg-primary:`Import Data` (**Tomography** tab): :bdg-primary:`Raw Data`, :bdg-primary:`From nextPYP`, :bdg-primary:`From nextPYP (particles)`, or :bdg-primary:`From Relion` (plus collapsed **Legacy import options**). See :doc:`/guide/import_export`.

      Common blocks: :bdg-secondary:`Tomography (from Raw Data)`, :bdg-secondary:`Tomography (from nextPYP)`, :bdg-secondary:`Tomography (particles from nextPYP)`, :bdg-secondary:`Tomography (from Star)`, and legacy :bdg-secondary:`Tomography (from Project)` / :bdg-secondary:`Tomography (from legacy Project)` / :bdg-secondary:`Tomography (from Session)`.

      **Output**: ``Tilt-series``

    .. nextpyp:: :fa:`chart-bar` Pre-processing

      **Description**: Frame and tilt-series alignment, tomogram reconstruction, and CTF estimation.

      Blocks: :bdg-secondary:`Pre-processing` (current), :bdg-secondary:`Pre-processing (legacy)` (combined older path including picking). :bdg-secondary:`Pre-processing (warp)` is in the catalog but **disabled** until the WarpTools path is complete — it is not offered in menus.

      The **View** tab includes **Scatter** for tilt-series, with the same lasso and saved filters as the single-particle pre-processing view.

      **Input**: ``Tilt-series``

      **Output**: ``Tomograms`` (legacy path may output ``Particles``)

    .. nextpyp:: :fa:`hand-sparkles` Denoising

      **Description**: Train and evaluate neural denoisers for tomograms (cryoCARE, Topaz, IsoNet/IsoNet2, Noise2Map wrappers as configured).

      Blocks: :bdg-secondary:`Denoising (train)`, :bdg-secondary:`Denoising (eval)`

      **Input** / **Output**: ``Tomograms``

    .. nextpyp:: :fa:`draw-polygon` Segmentation

      **Description**: Open- and closed-surface segmentation for downstream geometry-aware picking.

      Blocks: :bdg-secondary:`Segmentation (pre-trained models)`, :bdg-secondary:`Segmentation (closed surfaces)`

    .. nextpyp:: :fa:`crosshairs` Particle picking

      **Description**: Import, manual, size-based, virion, template, surface/filament, and Fulltilt picking.

      Blocks: :bdg-secondary:`Particle picking`, :bdg-secondary:`Particle picking (surfaces, filaments)`, :bdg-secondary:`Particle picking (closed surfaces)`, :bdg-secondary:`Fulltilt (eval)`, plus :bdg-secondary:`Particle picking (train)` / :bdg-secondary:`Particle picking (eval)`.

      **Input**: ``Tomograms`` (and related)

      **Output**: ``Particles``

    .. nextpyp:: :fa:`fingerprint` MiLoPYP

      **Description**: Pattern mining train/eval (:doc:`MiLoPYP</guide/milopyp>`).

      Blocks: :bdg-secondary:`MiLoPYP (train)`, :bdg-secondary:`MiLoPYP (eval)`

    .. nextpyp:: :fa:`cube` Native refinement & classification

      **Description**: Ab-initio, reconstruction, reference-based and 3D refinement/classification, plus legacy particle refinement.

      Blocks: :bdg-secondary:`Ab-initio reconstruction`, :bdg-secondary:`Calculate reconstruction`, :bdg-secondary:`Reference-based refinement`, :bdg-secondary:`3D refinement`, :bdg-secondary:`3D classification`, :bdg-secondary:`Particle refinement (legacy)`, :bdg-secondary:`Particle filtering`, :bdg-secondary:`STA centering`, :bdg-secondary:`STA classification`, :bdg-secondary:`STA refinement`, :bdg-secondary:`STA alignment`, and (after legacy STA only) :bdg-secondary:`Class Selection`

      **Input** / **Output**: ``Particles`` (typical)

      .. tip::

        Native refinement blocks expose **CSP / CSP2** controls so you can select the constrained-refinement implementation and mode (particle, micrograph, frame, CTF, grid, and related options) without leaving ``nextPYP``.

    .. nextpyp:: :fa:`cube` Relion / :fa:`layer-group` M-core

      **Description**: Relion ab-initio, classification, and 3D refinement, and Warp/M **M-core** refinement chained from compatible Relion outputs.

      Blocks: :bdg-secondary:`Particle Stack Extraction`, :bdg-secondary:`Sub-volume Extraction`, :bdg-secondary:`Relion 3D initial reference`, :bdg-secondary:`Relion 3D classification`, :bdg-secondary:`3D Class Selection`, :bdg-secondary:`Relion refinement`, :bdg-secondary:`M-core refinement`, :bdg-secondary:`Map operations`

      See :doc:`/guide/relion` and :doc:`/guide/warp_mcore` for step-by-step guidance.

      .. note::

        ``M-core refinement`` consumes Relion refinement particles (not Relion 3D initial reference or Relion 3D classification).
        M-core cannot feed back into Relion refinement.

    .. nextpyp:: :fa:`dragon` tomoDRGN

      **Description**: Continuous heterogeneity (:doc:`tomoDRGN</guide/tomodrgn>`).

      Blocks: :bdg-secondary:`tomoDRGN (train-vae)`, :bdg-secondary:`tomoDRGN (analyze)`, :bdg-secondary:`tomoDRGN (analyze volumes)`, :bdg-secondary:`tomoDRGN (filter-star)`

    .. nextpyp:: :fa:`film` Movie refinement

      **Description**: Per-particle tilt movie refinement and related clean-up.

      Blocks: :bdg-secondary:`Movie refinement`, :bdg-secondary:`3D refinement (after movies)`, :bdg-secondary:`Particle cleaning`


Operations
----------

Open block-level operations from the menu icon :fa:`ellipsis-v` on the block (top-right; title **Actions**). Typical Graph-view actions:

* :fa:`i-cursor` **Rename**
* :fa:`clone` **Copy** (same input connection and parameters)
* :fa:`edit` **Edit** or :fa:`file-alt` **Read** parameters
* :fa:`external-link-alt` **Navigate to latest logs** (opens the **Jobs** tab)
* :fa:`location-arrow` **Show filesystem location** (and **Copy filesystem location**)
* :fa:`recycle` **Make runnable** so the block can be re-run
* :fa:`check-double` **Make up-to-date**
* :fa:`eraser` **Delete files and data**
* :fa:`trash` **Delete** the block (cannot be undone; downstream connected blocks may be removed after confirmation)
* :fa:`sticky-note` **Notes** opens the block notebook. Write in the editor, then :bdg-primary:`Download Markdown` or :bdg-primary:`Download PDF`. A block with notes shows a note mark on the Graph.

Select blocks on the Graph (click titles, **right-drag** a box on empty canvas, or **Select All** in the **Selection** menu) and use that menu for :bdg-primary:`Export as workflow …` (see :doc:`/guide/workflows`). A selection that does not include an import block saves an **attachable** template; click an output port and open the **Workflows** section to attach it downstream of an existing block.

On **Tilt Series** / **Tomograms** views, a tilt navigation bar lets you **Ignore this image** / **Include this image**, **Ignore all before** / **Ignore all after**, and apply the same ignore/include by tilt index or tilt angle across every tilt-series in the block.


Status
------

Blocks show status icons on their top bar:

* Up-to-date (no extra icon)
* :fa:`asterisk` Modified (parameters changed; needs a new run)
* :fa:`clock` Waiting to run
* :fa:`recycle` Out of date relative to upstream results (runnable again)
* :fa:`dot-circle` Running
* :fa:`spinner fa-pulse` Loading / unknown (transient)


Parameters
----------

On an open block's **Parameters** tab, edits autosave. The form footer provides:

* :bdg-primary:`Reset` — restore parameter defaults
* :bdg-primary:`Retrieve from last run` — reload the values used in the last successful run

Use :fa:`play` **Run** on the block status bar to execute with the current parameters (or :fa:`stop` **Stop** / **Stopping…** while a run is active).

Choosing a block type from **Import Data** or a socket menu creates the block immediately with defaults (you stay on the project Graph). Open **Parameters** to configure it — edits autosave — then use :fa:`play` **Run**.

While a block is queued or running, the inline form is read-only.


.. _jobs-panel:

Jobs/Run panel
==============

The project page has a right-side **Jobs/Run** panel with **Jobs** and **Run** tabs.
The **Jobs** tab lists work launched from the current project and is where you follow run status.
To run a single block, use :fa:`play` **Run** on the block status bar.
Use the **Run** tab when you need to start several blocks at once — select or deselect blocks, then click :bdg-primary:`Start Run for N block(s)`.
A **Running Jobs** summary across projects also appears on the **Projects** page.

To read cluster output, click the :fa:`file-alt` / :bdg-primary:`Logs` control next to a job on the **Jobs** tab.
Log windows open docked at the bottom (you can split the dock into two panes), with phase tabs such as **Launch**, **Split**, and **Merge**.
The **Output** tab streams live output (including progress bars for every element of a job array), with search, a verbosity selector (``Info`` / ``Debug`` / ``Trace`` — only the levels that log recorded), and minimaps to jump between warnings and errors.
When a job element is a bundle of micrographs or tilt-series, the log pane offers a series menu. **Live bundle** is the combined tail while the element is still running. Pick a name to open that series on its own. Error lines and warning lines are marked separately.
Maximize a docked log panel with :fa:`chevron-up` and restore it to the dock with :fa:`chevron-down`.
Docked logs support adjustable font size and highlight the latest run.
See :ref:`Logging<logging>`.
From a block, :fa:`external-link-alt` **Navigate to latest logs** also jumps to the matching entry on the **Jobs** tab.

Job status icons:

* :fa:`circle` Waiting / scheduled
* :fa:`dot-circle` Running
* :fa:`check-circle` Succeeded
* :fa:`minus-circle` Canceled
* :fa:`times-circle` Failed

Above the job tree, a filter bar shows the same icons with live counts.
Click a status badge to show only jobs in that state (you can select more than one); click :fa:`list` to clear the filter and show all.
Filter choices persist between visits.

Jobs are grouped chronologically (``Today``, ``This Week``, ``Older``).
Use the disclosure chevrons :fa:`chevron-right` / :fa:`chevron-down` to expand or collapse groups.
Folding state and related UI preferences persist between visits.
The **Older** group can offer :bdg-primary:`Load older runs` when more history is available.

Most cluster jobs have *Launch*, *Split*, and *Merge* phases. See :doc:`Compute resources</reference/computing>`.

.. tip::

    - Stop running work from the **Jobs** tab (**Stop** → **Stopping…**)
    - Prefer the block status-bar :fa:`play` **Run** for a single block; use the **Run** tab for multi-block runs


Navigation
==========

Use the breadcrumb bar at the top of a page to return to **Projects** or the current project Graph/List/Gallery view:

.. figure:: ../images/tutorial_tomo_pre_process_page.webp
  :alt: Breadcrumb navigation on a block page
