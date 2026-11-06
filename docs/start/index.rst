===========
Get started
===========

.. container:: nextpyp-hub-lede

   ``nextPYP`` is a web application you install on your own hardware. Start on a single machine, then attach a SLURM cluster to scale out.

   Start with :doc:`Install nextPYP</start/install-web>`, then add the optional pieces you need.

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`download` Install nextPYP
      :link: /start/install-web
      :link-type: doc

      Install, configure data folders, and upgrade.

   .. grid-item-card:: :fa:`server` Attach a SLURM cluster
      :link: /start/attach-slurm
      :link-type: doc

      Scale processing onto an existing SLURM cluster.

   .. grid-item-card:: :fa:`globe` Enable remote access
      :link: /start/enable-remote-access
      :link-type: doc

      Reach your instance from outside the machine it runs on.

   .. grid-item-card:: :fa:`users` Enable multiple users
      :link: /start/enable-login
      :link-type: doc

      Turn on login so several people can share one instance.

Once ``nextPYP`` is running, the fastest way to learn it is to follow a
:doc:`tutorial</tutorials/index>` from beginning to end. Day-to-day commands are on
:doc:`operate`. If something goes wrong during
installation, see :doc:`/help/troubleshooting`.

.. toctree::
   :hidden:
   :maxdepth: 2

   Install nextPYP<install-web>
   install-offline
   install-ansible
   upgrade
   backup-restore
   move-server
   operate
   security
   attach-slurm
   enable-remote-access
   enable-login
