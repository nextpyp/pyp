==============================
Filter micrographs/tilt-series
==============================

**Filters** select a subset of micrographs or tilt-series for downstream blocks.
Create them in the **Table** view of a block that shows the Filters toolbar (typically :bdg-secondary:`Pre-processing`, and also many import, picking, denoising, and session views), then choose the saved filter name when you add the next block.

.. note::

  Some screenshots on this page may still show older Table chrome.
  The text below matches the current application. Screenshots will be refreshed in a later pass.


Creating filters
----------------

- Open a block with a **Table** tab (for example :bdg-secondary:`Pre-processing`) and go to **Table**

- In the **Filters** toolbar, type a name in ``Filter name`` and click :bdg-primary:`Save` when you are ready to store a preset

- Click :bdg-primary:`Add filter` to add a property-range criterion. In the editor card:

  - Choose a ``Property`` (for example CTF Fit / CTF Score, Est. Resolution, Defocus, motion, Particles)

  - Set the ``Range`` with the histogram slider, or type ``Min`` / ``Max``

  - Collapse the card to a chip, or remove it with :fa:`times` / :fa:`trash`

- Matching is **live**: the line ``Live: N of M match`` updates as you edit ranges or search. There is no separate Apply step. Use **Clear all** to remove every range chip

- Narrow by ID with the search box in the micrograph / tilt-series ID column header (placeholder ``Search … ID…``)

- Optionally mark rows as **Included** or **Excluded** using:

  - The **Status** column checkbox / chip

  - The **Detail** pane buttons :bdg-primary:`Include` / :bdg-primary:`Exclude` (with previous/next navigation)

  - Keyboard shortcuts while the table has focus: **c** include, **x** exclude, **↑** / **↓** move rows

  - The **Status** column menu (:fa:`ellipsis-v`): **Exclude all matching**, **Include all matching**, or **Invert selection** (acts on the currently matched rows)

- Click :bdg-primary:`Save` again when the subset looks right. An **Unsaved changes** badge appears while the loaded preset differs from the editor

.. figure:: ../images/guide_create_new_filter.webp
    :alt: Create new filter in Table view

.. tip::

    - Create multiple filters by saving under different names
    - :bdg-primary:`Load` opens **Load table filters** to retrieve a saved preset; :bdg-primary:`Delete` removes the loaded one (cannot be undone)
    - On streaming **Sessions**, :bdg-primary:`Export` also appears and writes the loaded filter for downstream use (see the streaming tutorials)
    - Use :bdg-primary:`Columns` to show or hide table columns (including **Status** and, for some tomography tables, **Excluded Views**)
    - Page size is controlled with **Show** ``N / page`` (10 / 20 / 50 / 100). Column visibility, detail width, and page size persist in the browser
    - Include/exclude state is shared with **Gallery** and the live micrograph / tilt-series views so you can triage from any of those tabs. Those views also have **Included** / **Excluded** visibility toggles


Applying filters
----------------

- Add a block downstream of the block where you saved the filter

- Choose the filter in the block form. The dropdown label depends on modality and block:

  - Single-particle: ``Filter micrographs (Table)`` (and, when prismPYP filters exist upstream, ``Filter micrographs (prismPYP)`` — see :doc:`prismpyp`)

  - Tomography: ``Filter tomograms`` or ``Filter tilt-series``, depending on the block

- After the downstream block is created, choose the filter on **Parameters**, then click :fa:`play` **Run** — only the filtered subset is processed

.. figure:: ../images/guide_select_new_filter.webp
    :alt: Select filter on a downstream block

.. tip::

    - Filters apply when a downstream block first runs. After changing a filter, either enable ``Delete files and data`` before re-running or create a new downstream block
    - Compare subsets by creating parallel refinement (or picking) blocks with different filters
