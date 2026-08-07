====================
Relion tomography
====================

``nextPYP`` wraps Relion's tomography ab-initio and 3D refinement tools as first-class blocks.
Use them when you want Relion's InitialModel / Refine3D-style stages inside a ``nextPYP`` project,
including multi-class (``K > 1``) refinement and helical options exposed on the Relion forms.

These blocks are marked as preview in the UI while the integration matures; parameters follow Relion's usual naming where possible.


When to use
-----------

* You already have particles and a reconstruction path in ``nextPYP`` (picking → :bdg-secondary:`Calculate reconstruction` or similar).
* You want Relion ab-initio and/or high-resolution refinement without leaving the web UI.
* You plan to continue into :doc:`Warp/M M-core refinement<warp_mcore>` after Relion Refine3D-style outputs are ready.


Typical path
------------

A common sequence (see also the integrated EMPIAR-10491 workflow shipped with ``nextPYP``) is:

1. :bdg-secondary:`Tomography (from Raw Data)` → :bdg-secondary:`Pre-processing` → :bdg-secondary:`Particle picking`
2. :bdg-secondary:`Calculate reconstruction` (or another native block that yields particles suitable for Relion)
3. :bdg-secondary:`Relion initial refinement`
4. :bdg-secondary:`Relion refinement`
5. Optionally :bdg-secondary:`M-core refinement` (:doc:`warp_mcore`)


Relion initial refinement
-------------------------

.. nextpyp:: Ab-initio / InitialModel-style Relion stage
  :collapsible: open

  #. Click ``Particles`` on a compatible upstream block and choose :bdg-primary:`Relion initial refinement`

  #. Set particle geometry (``Particle radius (A)``, ``Symmetry``, and related fields) to match your sample

  #. Review Relion general, orientation, and computation tabs (iteration count, ``K``, healpix/offset search, thread pool, and so on)

  #. Configure :fa:`cogs` **Resources** for your cluster (Relion Refine3D-style jobs often need an odd MPI process count for gold-standard half-sets)

  #. Click :fa:`play` **Run**

  #. Open the :bdg-secondary:`Relion initial refinement` block to inspect maps and logs


Relion refinement
-----------------

.. nextpyp:: Refine3D-style Relion stage (including multi-class and helical options)
  :collapsible: open

  #. Click ``Particles`` on :bdg-secondary:`Relion initial refinement` (or another compatible Relion particles output) and choose :bdg-primary:`Relion refinement`

  #. Confirm radius, symmetry, class count (``K``), and helical settings if you are processing filaments

  #. Adjust Relion search and computation settings as needed for your resolution target

  #. Click :fa:`play` **Run**

  #. Open the :bdg-secondary:`Relion refinement` block to review half-maps, metadata, and logs

.. tip::

  Relion refinement outputs are the intended upstream for :bdg-secondary:`M-core refinement`.
  :bdg-secondary:`Relion initial refinement` cannot connect directly to M-core.


Importing Relion projects
-------------------------

To bring an existing Relion 4/5 tomography project into ``nextPYP``, use :bdg-secondary:`Tomography (from Star)` as described in :doc:`import_export`.


Tips
----

* Prefer walking the blocks one at a time the first time you try Relion inside ``nextPYP``, so logs and resource settings stay easy to interpret.
* Keep symmetry, particle diameter, and pixel size consistent across native pre-processing, Relion, and M-core stages.
* For a full SPA-style walkthrough of the rest of the UI, see the :doc:`single-particle tutorial<../tutorials/spa_empiar_10025>`; for tomography pre-processing, see :doc:`../tutorials/tomo_empiar_10164`.
