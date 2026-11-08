===========
Get started
===========

.. container:: nextpyp-hub-lede

   ``nextPYP`` is a web application you install on your own hardware. Pick one install path, then open the optional setup you need. Upgrades, backups, and the day-to-day commands are under Maintain.

   Once ``nextPYP`` is running, the fastest way to learn it is to follow a
   :doc:`tutorial</tutorials/index>` from beginning to end. If something goes wrong during
   installation, see :doc:`/help/troubleshooting`.

Before you install
==================

.. grid:: 1 1 1 1
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`download` Prerequisites
      :link: /start/install-web
      :link-type: doc

      Read first: supported operating systems, a current browser, a data disk, Apptainer, and what a service account is for.

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Before you install

   Prerequisites<install-web>

Install
=======

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`magic` With the wizard
      :link: /start/install-wizard
      :link-type: doc

      Start here. Download ``./install`` and answer its questions. One machine or a cluster, your own account or an administrator's.

   .. grid-item-card:: :fa:`box` From a package
      :link: /start/install-package
      :link-type: doc

      An RPM or DEB for sites that track software with ``dnf`` or ``apt``. One machine, administrator only.

   .. grid-item-card:: :fa:`cogs` With Ansible
      :link: /start/install-ansible
      :link-type: doc

      A role that runs ``./install --non-interactive`` from a playbook.

   .. grid-item-card:: :fa:`hdd` Without internet
      :link: /start/install-offline
      :link-type: doc

      Run ``./install`` from a folder of release files on a machine that cannot download them.

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Install

   With the wizard<install-wizard>
   From a package<install-package>
   With Ansible<install-ansible>
   Without internet<install-offline>

Verify
======

Every install path ends here: check that the website answers, bind the data folders, and log in.

.. grid:: 1 1 1 1
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`clipboard-check` Verify the install
      :link: /start/verify
      :link-type: doc

      Check the website, bind your data folders, and create the first account.

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Verify

   Verify the install<verify>

Set up
======

.. grid:: 1 2 2 3
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`globe` Enable remote access
      :link: /start/enable-remote-access
      :link-type: doc

      Reach your instance from outside the machine it runs on. Do this before attaching a SLURM cluster.

   .. grid-item-card:: :fa:`server` Attach a SLURM cluster
      :link: /start/attach-slurm
      :link-type: doc

      Scale processing onto an existing SLURM cluster. Remote access has to be on first.

   .. grid-item-card:: :fa:`users` Enable multiple users
      :link: /start/enable-login
      :link-type: doc

      Turn on login so several people can share one instance.

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Set up

   enable-remote-access
   attach-slurm
   enable-login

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
