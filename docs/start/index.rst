===========
Get started
===========

.. container:: nextpyp-hub-lede

   ``nextPYP`` is a web application you install on your own hardware. Install it once, configure it, then start procesing data. Upgrades, backups, and the day-to-day commands are under :ref:`maintain`.

   Once ``nextPYP`` is running, the fastest way to learn it is to follow a
   :doc:`tutorial</tutorials/index>`. If something goes wrong during
   installation, see :doc:`/help/troubleshooting`.

Install
=======

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`download` Install nextPYP
      :link: /start/install
      :link-type: doc

      Requirements, regular user or administrator, workstation or cluster, and data folders.

   .. grid-item-card:: :fa:`terminal` Installer settings
      :link: /start/install-settings
      :link-type: doc

      Advanced users: every ``PYP_*`` setting and the command-line defaults.

..
   Temporarily hidden: From a package (install-package), With Ansible
   (install-ansible), Without internet (install-offline). Restore those
   cards in this grid and the toctree when those paths are published again.

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Install

   Install nextPYP<install>
   Installer settings<install-settings>

After installing
================

.. grid:: 1 2 2 3
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`globe` Enable remote access
      :link: /start/enable-remote-access
      :link-type: doc

      Reach nextPYP from another computer through the local network or the internet.

   .. grid-item-card:: :fa:`server` Connect the SLURM cluster
      :link: /start/attach-slurm
      :link-type: doc

      Cluster installs: authorize the SSH key and run the roundtrip test job.

   .. grid-item-card:: :fa:`users` Run jobs as each OS user
      :link: /start/linked-users
      :link-type: doc

      Administrator installs: link website users to their operating-system accounts.

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: After installing

   enable-remote-access
   attach-slurm
   linked-users

.. _maintain:

Maintain
========

.. grid:: 1 2 2 3
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`terminal` Operate
      :link: /start/operate
      :link-type: doc

      Start, stop, check, and troubleshoot an install that is already running.

   .. grid-item-card:: :fa:`sync-alt` Upgrade
      :link: /start/upgrade
      :link-type: doc

      Move a running install to a new version, check it, and roll it back if needed.

   .. grid-item-card:: :fa:`user-shield` Security
      :link: /start/security
      :link-type: doc

      What to check before you run the installer, which accounts do what, and what the installer trusts.

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`database` Backup and restore
      :link: /start/backup-restore
      :link-type: doc

      Copy the database, and restore it from a snapshot if something goes wrong.

   .. grid-item-card:: :fa:`exchange-alt` Moving to another server
      :link: /start/move-server
      :link-type: doc

      Moving to a new server? Copy the install and point it at the new folders.

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Maintain

   upgrade
   operate
   backup-restore
   move-server
   security
