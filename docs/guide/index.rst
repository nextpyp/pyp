==========
User guide
==========

.. container:: nextpyp-hub-lede

   Reference material for each stage of a ``nextPYP`` project, organized by what you are trying to
   do. If you are new to the application, read :doc:`/guide/overview` first, then follow a
   :doc:`tutorial</tutorials/index>` end to end.

Getting oriented
================

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`compass` Overview of UI
      :link: /guide/overview
      :link-type: doc

      Projects, blocks, the Jobs/Run panel, and sessions: the pieces every project is built from.

   .. grid-item-card:: :fa:`project-diagram` Workflows
      :link: /guide/workflows
      :link-type: doc

      Save a set of connected blocks as a reusable workflow, and import one into a new project.

   .. grid-item-card:: :fa:`bell` Alarms
      :link: /guide/alarms
      :link-type: doc

      Get Slack, Teams, Discord, or email messages when runs, sessions, transfers, or disks need attention.

   .. grid-item-card:: :fa:`robot` AI assistants (MCP)
      :link: /guide/mcp
      :link-type: doc

      Let Cursor or Claude check on, change, and run your sessions and projects.

.. toctree::
   :hidden:
   :maxdepth: 2

   overview
   workflows
   alarms
   AI assistants (MCP)<mcp>

Image processing
================

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`filter` Cleaning datasets
      :link: /guide/filters
      :link-type: doc

      Build filters to include or exclude data from downstream blocks.

   .. grid-item-card:: :fa:`gem` prismPYP
      :link: /guide/prismpyp
      :link-type: doc

      Self-supervised micrograph quality assessment.

   .. grid-item-card:: :fa:`hand-sparkles` Denoising
      :link: /guide/denoising
      :link-type: doc

      Train and apply neural denoisers to micrographs and tomograms.

   .. grid-item-card:: :fa:`draw-polygon` Segmentation
      :link: /guide/segmentation
      :link-type: doc

      Tomogram segmentation for geometry-aware picking.

.. toctree::
   :hidden:
   :maxdepth: 2

   filters
   prismPYP image filtering<prismpyp>
   denoising
   segmentation

Particle picking
================

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`crosshairs` 2D particle picking
      :link: /guide/picking2d
      :link-type: doc

      Size-based, template, and neural-network picking on micrographs.

   .. grid-item-card:: :fa:`crosshairs` 3D particle picking
      :link: /guide/picking3d
      :link-type: doc

      Strategies for picking particles from tomograms.

   .. grid-item-card:: :fa:`fingerprint` MiLoPYP pattern mining
      :link: /guide/milopyp
      :link-type: doc

      Cellular pattern mining for sub-tomogram averaging.

   .. grid-item-card:: :fa:`fingerprint` Membrane-aware MiLoPYP
      :link: /guide/surface_milo
      :link-type: doc

      Surface-aware pattern mining and picking (beta).

.. toctree::
   :hidden:
   :maxdepth: 2

   picking2d
   picking3d
   milopyp
   MiLoPYP2<surface_milo>

Refinement and classification
=============================

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`cube` Sub-tomogram averaging
      :link: /guide/subtomogramaveraging
      :link-type: doc

      Iterative classification, alignment, and averaging of sub-volumes.

   .. grid-item-card:: :fa:`dragon` Heterogeneity (tomoDRGN)
      :link: /guide/tomodrgn
      :link-type: doc

      Continuous heterogeneity analysis with tomoDRGN.

.. toctree::
   :hidden:
   :maxdepth: 2

   subtomogramaveraging
   tomodrgn

External packages
=================

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`cube` Relion
      :link: /guide/relion
      :link-type: doc

      Relion ab-initio, classification, refinement, CTF, and polishing from inside ``nextPYP``.

   .. grid-item-card:: :fa:`layer-group` Warp/M and M-core
      :link: /guide/warp_mcore
      :link-type: doc

      Native pre-processing and M-core refinement from Relion.

.. toctree::
   :hidden:
   :maxdepth: 2

   Relion<relion>
   Warp/M and M-core<warp_mcore>

Data exchange and visualization
===============================

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`exchange-alt` Import/export
      :link: /guide/import_export
      :link-type: doc

      Import Relion, nextPYP, and star files; export results.

   .. grid-item-card:: :fa:`eye` ArtiaX visualization
      :link: /guide/chimerax_artiax
      :link-type: doc

      Inspect particles and tomograms in ChimeraX with ArtiaX.

.. toctree::
   :hidden:
   :maxdepth: 2

   Import/export<import_export>
   chimerax_artiax
