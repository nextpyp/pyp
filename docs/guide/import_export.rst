###########################
Import/export functionality
###########################

``nextPYP`` can import raw data from disk, merge data from existing ``nextPYP`` sessions or projects,
import Relion STAR metadata, and export refinement metadata back to STAR files.

Open a project, then click :fa:`microscope` :bdg-primary:`Import Data` on the project toolbar.
The dialog has two tabs — **Single Particle** and **Tomography** — each listing import cards.
Legacy import paths are collapsed under **Legacy import options** at the bottom of the tab.


Import Data dialog
==================

Primary cards (current path)
----------------------------

.. list-table::
  :header-rows: 1
  :widths: 30 70

  * - Dialog card
    - Block created
  * - :bdg-primary:`Raw Data`
    - :bdg-secondary:`Single Particle (from Raw Data)` or :bdg-secondary:`Tomography (from Raw Data)`
  * - :bdg-primary:`From nextPYP`
    - :bdg-secondary:`Single Particle (from nextPYP)` or :bdg-secondary:`Tomography (from nextPYP)`
  * - :bdg-primary:`From nextPYP (particles)`
    - :bdg-secondary:`Single Particle (particles from nextPYP)` or :bdg-secondary:`Tomography (particles from nextPYP)`
  * - :bdg-primary:`From Relion`
    - :bdg-secondary:`Single Particle (from Star)` or :bdg-secondary:`Tomography (from Star)`

Legacy cards (under **Legacy import options**)
----------------------------------------------

.. list-table::
  :header-rows: 1
  :widths: 35 65

  * - Dialog card
    - Block created
  * - :bdg-primary:`From Project (legacy)`
    - :bdg-secondary:`Single Particle (from Project)` or :bdg-secondary:`Tomography (from Project)`
  * - :bdg-primary:`From Session (legacy)`
    - :bdg-secondary:`Single Particle (from Session)` or :bdg-secondary:`Tomography (from Session)`
  * - :bdg-primary:`Legacy Project` (tomography only)
    - :bdg-secondary:`Tomography (from legacy Project)`

Prefer :bdg-primary:`From nextPYP` for new work that pulls from sessions or other projects.
Use the legacy cards only when you need the older single-source CLI-project or single-session importers.


Raw Data
========

Use this when movies or tilt-series live on a shared filesystem.

.. nextpyp:: Import raw data from disk
  :collapsible: open

  * Open a project and click :bdg-primary:`Import Data`

  * Choose the **Single Particle** or **Tomography** tab

  * Click :bdg-primary:`Raw Data`. The block :bdg-secondary:`Single Particle (from Raw Data)` or :bdg-secondary:`Tomography (from Raw Data)` appears on the Graph

  * Open the block's **Parameters** tab

  * On the **Sources** tab:

    - Click :bdg-primary:`Add path` and pick a file pattern with the file browser (:bdg-primary:`Choose File Pattern`), for example ``/data/project/*.eer`` or ``/data/project/**/*.tif``

    - For each selected path you can:

      - Enable ``Search subdirectories recursively`` (same effect as using ``**`` in the pattern)

      - Set a per-path ``Gain reference``

      - For tomography, optionally set ``Location of mdoc files``

    - Add more paths if the dataset is split across directories (each path can have its own gain / mdoc)

  * For **Tomography** imports, open the **Grouping** tab (this is where movie-frame and tilt-series naming are configured; they are no longer set on pre-processing):

    - If each tilt is already a single image (no movie frames), enable ``No movie frames``

    - Otherwise leave ``No movie frames`` off and describe how files group into tilt-series:

      - When Sources include mdoc paths, ``Movie metadata`` appears: choose ``infer based on filenames`` or ``read from *.mdoc files``

      - With filename mode (default when there are no mdocs, or when you choose filenames), use **Annotate a filename** to mark tilt-series / order / angle segments, optionally set **Order and angles** when the pattern omits ``SCANORD`` or ``ANGLE``, then check **Totals** and **Preview**

      - With mdoc mode, use **Combine with mdoc name** if movie filenames need the mdoc basename as a prefix, then check **Totals** and **Preview**

  * Fill **Microscope parameters** (and other tabs as needed). When Sources list mdoc paths, a **From mdoc files** banner appears above the microscope fields with parsed values (or ``missing`` / ``conflict``); use per-field :bdg-primary:`Apply` to copy them into the form. Import blocks also have a :fa:`cogs` **Resources** tab for SLURM settings on the import job itself

  * Click :fa:`play` **Run**

.. tip::

  * Duplicate file names across multi-source or recursive imports get unique suffixes automatically
  * Symlinks are treated as regular files during recursive search
  * The form requires at least one data path before :fa:`play` **Run** will succeed

.. note::

  **Pre-processing and Grouping.** Tomography :bdg-secondary:`Pre-processing`, :bdg-secondary:`Pre-processing (legacy)`, and :bdg-secondary:`Pre-processing (warp)` inherit movie-frame / grouping settings from the connected import block.

  * If import has ``No movie frames`` enabled, the **Frame alignment** tab is omitted on pre-processing
  * If the dataset has frames, **Frame alignment** shows alignment options only (for example ``Alignment method``); it no longer asks for ``No movie frames``, ``Movie metadata``, or ``Frame pattern``

  Opening an older import that never stored grouping may offer to load ``No movie frames`` from a connected pre-processing block—save the import once to keep import as the source of truth.


From nextPYP
============

Use this to pull micrographs or tilt-series (and associated preprocessing results) from sessions or from pre-processing blocks in this or other projects.
This replaces the older separate “from Session” / “from Project” primary flows.
The block outputs micrographs or tilt-series; to import particles instead, use :bdg-primary:`From nextPYP (particles)` below.

.. nextpyp:: Merge sources from sessions or projects
  :collapsible: open

  * Open a project and click :bdg-primary:`Import Data`

  * Choose **Single Particle** or **Tomography**, then click :bdg-primary:`From nextPYP`. The corresponding :bdg-secondary:`Single Particle (from nextPYP)` or :bdg-secondary:`Tomography (from nextPYP)` block appears on the Graph

  * Open the block's **Parameters** tab

  * On the **Sources** tab:

    - Under **Search in**, pick one scope:

      - ``This project`` — pre-processing blocks in the current project

      - ``My projects`` — pre-processing blocks in projects you own

      - ``Projects shared with me`` — pre-processing blocks in shared projects

      - ``Sessions`` — streaming sessions of the matching type

    - Type at least two characters in the search box (``Search pre-processing blocks...`` or ``Search sessions...``)

    - Click results to add them under **Selected sources** (you can select multiple)

  * Adjust any other form tabs as needed

  * Click :fa:`play` **Run**

.. note::

  The form requires at least one selected source. Session sources are labeled like ``Session: …``; block sources use block numbers/names and may include the project name in brackets when they come from another project.


From nextPYP (particles)
========================

Use this to pull particles from blocks in this or other projects, and feed refinement directly.
Sources are particle-picking blocks (including MiLoPYP and Fulltilt evaluation), legacy pre-processing blocks that carry particles, and other particles-import blocks.
Sessions are not available here, since particles come from blocks.

.. nextpyp:: Import particles from existing blocks
  :collapsible: open

  * Open a project and click :bdg-primary:`Import Data`

  * Choose **Single Particle** or **Tomography**, then click :bdg-primary:`From nextPYP (particles)`. The corresponding :bdg-secondary:`Single Particle (particles from nextPYP)` or :bdg-secondary:`Tomography (particles from nextPYP)` block appears on the Graph

  * Open the block's **Parameters** tab

  * On the **Sources** tab:

    - Under **Search in**, pick one scope: ``This project``, ``My projects``, or ``Projects shared with me``

    - Type at least two characters in the search box (``Search particle blocks...``)

    - Click results to add them under **Selected sources** (you can select multiple)

  * Adjust any other form tabs as needed

  * Click :fa:`play` **Run**

.. note::

  The form requires at least one selected source. Sources are labeled by block number and name, for example ``B3-Particle Picking``, with the project name in brackets when they come from another project.
  The block's output port is ``Particles``, so it connects to refinement, classification, and picking-training blocks.


From Relion
===========

Use this to import Relion 4/5 STAR metadata into a ``nextPYP`` project.
The dialog card is labeled :bdg-primary:`From Relion`; the created block is still named :bdg-secondary:`Single Particle (from Star)` or :bdg-secondary:`Tomography (from Star)`.


Single-particle
---------------

.. nextpyp:: Import SPA Relion STAR files
  :collapsible: open

  * :bdg-primary:`Import Data` → **Single Particle** → :bdg-primary:`From Relion`. The block :bdg-secondary:`Single Particle (from Star)` appears on the Graph

  * Open the block's **Parameters** tab

  * On **Import parameters**:

    - Set ``Relion project path``

    - Set ``3D refinement file (*.star)``

    - Optionally set ``Motion file (*.star)``

  * On **Sources** / raw-data controls (when shown), set movie locations as needed for your dataset

  * Set **Microscope parameters** (``Pixel size (A)``, ``Acceleration voltage (kV)``, …)

  * Click :fa:`play` **Run**

  * Open :bdg-secondary:`Single Particle (from Star)` to inspect results


Tomography
----------

.. nextpyp:: Import tomography Relion STAR files
  :collapsible: open

  * :bdg-primary:`Import Data` → **Tomography** → :bdg-primary:`From Relion`. The block :bdg-secondary:`Tomography (from Star)` appears on the Graph

  * Open the block's **Parameters** tab

  * On **Import parameters**:

    - Set ``Relion project path``

    - Set ``Tomograms file (*.star)``

    - Set ``3D refinement file (*.star)``

    - Set ``Relion version`` to ``4`` or ``5``

    - For Relion 5, additional fields appear when applicable, such as ``Motion file (*.star)`` and ``Aligned tilt-series file (*.star)``

  * Provide raw tilt-series / movie locations and **Microscope parameters** (including ``Tilt-axis angle (degrees)``) as needed

  * Click :fa:`play` **Run**

  * Open :bdg-secondary:`Tomography (from Star)` to inspect results


Legacy import options
=====================

Expand **Legacy import options** in the Import Data dialog only if you need the older importers:

* :bdg-primary:`From Project (legacy)` — browse to a ``Path to existing CLI project``
* :bdg-primary:`From Session (legacy)` — pick a single session by name
* :bdg-primary:`Legacy Project` (tomography) — older tomography project layout

These create the legacy-named blocks listed in the table above. New projects should use :bdg-primary:`From nextPYP` instead.


Export (to \*.star)
===================

.. nextpyp:: Export refinement metadata to STAR
  :collapsible: open

  * Open a refinement block, click :fa:`ellipsis-v`, and choose :fa:`edit` Edit

  * Enable ``Show advanced options``

  * On the **Reconstruction** tab, enable ``Export metadata (*.star)``

  * Optionally review particle stack / export-related options on the extraction tabs when present (for example ``Particle export method``)


  * Click :fa:`play` **Run**

  .. note::

    Export runs as part of reconstruction. To avoid extra orientation search, turn off refinement options on the **Refinement** tab before running when you only need the STAR export.

    For :bdg-secondary:`Reference-based refinement`, :bdg-secondary:`Ab-initio reconstruction`, or :bdg-secondary:`Calculate reconstruction`, either:

    - Re-run that block after enabling ``Export metadata (*.star)``, or
    - Add a downstream :bdg-secondary:`3D refinement` block, enable export, and disable refinement settings on the **Refinement** tab

  Exported files appear under the block’s project folder for use in other packages (for tomography, see Relion’s import-coordinates procedures).
