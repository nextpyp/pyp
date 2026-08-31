======================
Command-line interface
======================

The command-line interface runs the same processing pipelines as the web application, driven
from a shell instead of a browser. It is useful for scripting and for environments where the web
application is not available.

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`terminal` Installation
      :link: /cli/installation
      :link-type: doc

      Install the command-line tools.

   .. grid-item-card:: :fa:`atom` Single-particle
      :link: /cli/single_particle
      :link-type: doc

      Single-particle processing from the command line.

   .. grid-item-card:: :fa:`cubes` Tomography
      :link: /cli/tomography
      :link-type: doc

      Tomography processing from the command line.

   .. grid-item-card:: :fa:`layer-group` Classification
      :link: /cli/classification
      :link-type: doc

      3D classification from the command line.

   .. grid-item-card:: :fa:`exchange-alt` Single-particle import/export
      :link: /cli/spa_import_export
      :link-type: doc

      Move single-particle data and metadata in and out.

   .. grid-item-card:: :fa:`exchange-alt` Tomography import/export
      :link: /cli/tomo_import_export
      :link-type: doc

      Move tomography data and metadata in and out.

.. toctree::
   :hidden:
   :maxdepth: 2

   installation
   single_particle
   tomography
   classification
   spa_import_export
   tomo_import_export
