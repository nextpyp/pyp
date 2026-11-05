=========
Reference
=========

.. container:: nextpyp-hub-lede

   Configuration, administration, and the command-line interface.

Configuration
=============

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`file-code` Configuration file
      :link: /reference/config
      :link-type: doc

      Every option available in ``config.toml``.

   .. grid-item-card:: :fa:`microchip` Compute resources
      :link: /reference/computing
      :link-type: doc

      Sizing jobs across launch, split, and merge phases.

   .. grid-item-card:: :fa:`stream` SLURM templates
      :link: /reference/templates
      :link-type: doc

      Customize the scripts ``nextPYP`` submits to your scheduler.

   .. grid-item-card:: :fa:`user-shield` Administration
      :link: /reference/admin
      :link-type: doc

      Manage users, groups, and instance-wide settings.

.. toctree::
   :hidden:
   :maxdepth: 2

   config
   hpc-request
   computing
   templates
   admin

Command-line interface
======================

``nextPYP`` can also be driven from the command line, without the web application.
See :doc:`/cli/index`.

.. toctree::
   :hidden:
   :maxdepth: 2

   /cli/index
