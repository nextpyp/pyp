=========
Tutorials
=========

.. container:: nextpyp-hub-lede

   Each tutorial takes a public dataset from raw data to a final structure using the ``nextPYP``
   web interface. They are the recommended way to learn the application. If you have not installed
   ``nextPYP`` yet, start with :doc:`/start/index`.

End-to-end, step-by-step procedures
===================================

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`atom` Single-particle analysis
      :link: /tutorials/spa_empiar_10025
      :link-type: doc

      End-to-end single-particle analysis using EMPIAR-10025 (T20S).

   .. grid-item-card:: :fa:`cubes` Constrained single-particle tomography
      :link: /tutorials/tomo_empiar_10164
      :link-type: doc

      Constrained single-particle tomography using EMPIAR-10164 (HIV-1 Gag).

   .. grid-item-card:: :fa:`th-large` 3D classification
      :link: /tutorials/tomo_empiar_10304
      :link-type: doc

      Discrete heterogeneity using tilt-series from EMPIAR-10304.

   .. grid-item-card:: :fa:`bacterium` In-situ ribosome
      :link: /tutorials/tomo_empiar_11306
      :link-type: doc

      Ribosomes from cellular lamellae using EMPIAR-11306.

   .. grid-item-card:: :fa:`dna` Relion helical reconstruction
      :link: /tutorials/spa_relion_helical
      :link-type: doc

      Filament movies through Relion helical classification and refinement. Dataset package to be announced.

.. toctree::
   :hidden:
   :maxdepth: 2

   Single-particle analysis<spa_empiar_10025>
   Constrained single-particle tomography<tomo_empiar_10164>
   3D classification<tomo_empiar_10304>
   Lamellae ribosome<tomo_empiar_11306>
   Relion helical reconstruction<spa_relion_helical>

Streaming sessions
==================

Sessions process data on the fly while it is still being collected.

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`image` Single-particle session
      :link: /tutorials/stream_spr
      :link-type: doc

      Real-time analysis of micrographs during acquisition.

   .. grid-item-card:: :fa:`images` Tomography session
      :link: /tutorials/stream_tomo
      :link-type: doc

      Real-time analysis of tilt-series during acquisition.

.. toctree::
   :hidden:
   :maxdepth: 2

   Single-particle session<stream_spr>
   Tomography session<stream_tomo>

.. _tutorials-workshops:

Workshops
=========

Walk-throughs written for specific in-person workshops. Each one assumes a particular dataset at
a particular filesystem location, so the parameter values and paths will not apply to your own
data. Treat them as worked examples of complete protocols rather than general instructions.

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`chalkboard-teacher` SciLifeLab workshop
      :link: /workshops/stockholm2026
      :link-type: doc

      One-day practical: on-the-fly processing, pre-processing, particle picking, MiLoPYP-2,
      sub-tomogram averaging, and constrained single-particle tomography.

   .. grid-item-card:: :fa:`chalkboard-teacher` UW walk through
      :link: /workshops/uw
      :link-type: doc

      Pre-processing, segmentation, denoising, MiLoPYP-2 pattern mining, sub-tomogram averaging,
      and constrained single-particle tomography.

   .. grid-item-card:: :fa:`chalkboard-teacher` DHVI workshop
      :link: /workshops/dhvi
      :link-type: doc

      Four-day workshop covering tomography from raw data to high-resolution refinement.

   .. grid-item-card:: :fa:`chalkboard-teacher` NYSBC course
      :link: /workshops/nysbc
      :link-type: doc

      Two-day practical on the ``nextPYP`` tomography pipeline.

   .. grid-item-card:: :fa:`exchange-alt` Import/export projects
      :link: /workshops/pre_processing
      :link-type: doc

      Moving projects between instances during a workshop.

.. toctree::
   :hidden:
   :maxdepth: 2

   /workshops/stockholm2026
   /workshops/uw
   /workshops/dhvi
   /workshops/nysbc
   /workshops/pre_processing
