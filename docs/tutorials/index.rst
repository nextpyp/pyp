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

   .. grid-item-card:: :fa:`atom` Single-particle reconstruction
      :link: /tutorials/spa_empiar_10025
      :link-type: doc

      End-to-end single-particle analysis using EMPIAR-10025 (T20S).

   .. grid-item-card:: :fa:`cubes` Sub-tomogram averaging
      :link: /tutorials/tomo_empiar_10164
      :link-type: doc

      Sub-tomogram averaging using EMPIAR-10164 (HIV-1 Gag).

   .. grid-item-card:: :fa:`th-large` 3D classification
      :link: /tutorials/tomo_empiar_10304
      :link-type: doc

      Discrete heterogeneity using tilt-series from EMPIAR-10304.

   .. grid-item-card:: :fa:`bacterium` In-situ ribosome
      :link: /tutorials/tomo_empiar_11306
      :link-type: doc

      Ribosomes from cellular lamellae using EMPIAR-11306.

.. toctree::
   :hidden:
   :maxdepth: 2

   Single-particle reconstruction<spa_empiar_10025>
   Sub-tomogram averaging<tomo_empiar_10164>
   3D classification<tomo_empiar_10304>
   Lamellae ribosome<tomo_empiar_11306>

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

Workshops
=========

Walk-throughs written for in-person workshops. They assume a specific dataset and file
locations, so treat them as worked examples rather than general instructions.
See :doc:`/workshops/index`.

.. toctree::
   :hidden:
   :maxdepth: 2

   /workshops/index
