===========
Get started
===========

.. container:: nextpyp-hub-lede

   ``nextPYP`` is a web application you install on your own hardware. Install it once, then open the follow-up that matches your install. Upgrades, backups, and the day-to-day commands are under Maintain.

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

      Requirements, the two choices (account, workstation or cluster), the wizard, first login, and data folders.

   .. grid-item-card:: :fa:`terminal` Installer settings
      :link: /start/install-settings
      :link-type: doc

      Scripted installs: every ``PYP_*`` setting and the command-line defaults.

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

      Workstation installs: reach the website from another computer. Cluster installs already listen on the network.

   .. grid-item-card:: :fa:`server` Connect the SLURM cluster
      :link: /start/attach-slurm
      :link-type: doc

      Cluster installs: authorize the SSH key and run the test job.

   .. grid-item-card:: :fa:`users` Run jobs as each user
      :link: /start/linked-users
      :link-type: doc

      Administrator installs: link website users to operating-system users.

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: After installing

   enable-remote-access
   attach-slurm
   linked-users

Maintain
========

.. grid:: 1 2 2 3
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`sync-alt` Upgrade
      :link: /start/upgrade
      :link-type: doc

      Move a running install to a new version, and roll it back.

   .. grid-item-card:: :fa:`terminal` Operate
      :link: /start/operate
      :link-type: doc

      Start, stop, and the other commands for an install that is already running.

   .. grid-item-card:: :fa:`database` Backup and restore
      :link: /start/backup-restore
      :link-type: doc

      Copy the database, and put a snapshot back.

   .. grid-item-card:: :fa:`exchange-alt` Moving to another server
      :link: /start/move-server
      :link-type: doc

      Copy an install and point it at the new folders.

   .. grid-item-card:: :fa:`user-shield` Security
      :link: /start/security
      :link-type: doc

      What to check before you run the installer, and what it trusts after that.

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Maintain

   upgrade
   operate
   backup-restore
   move-server
   security
