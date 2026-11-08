===========
Get started
===========

.. container:: nextpyp-hub-lede

   ``nextPYP`` is a web application you install on your own hardware. Pick one install path, then open the optional setup you need. Upgrades, backups, and the day-to-day commands are under Maintain.

   Once ``nextPYP`` is running, the fastest way to learn it is to follow a
   :doc:`tutorial</tutorials/index>` from beginning to end. If something goes wrong during
   installation, see :doc:`/help/troubleshooting`.

Install
=======

.. grid:: 1 2 2 3
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`download` Prerequisites
      :link: /start/install-web
      :link-type: doc

      A current browser, a service account, and the operating system packages.

   .. grid-item-card:: :fa:`box` From a package
      :link: /start/install-package
      :link-type: doc

      The usual install on Red Hat, Debian, and Ubuntu.

   .. grid-item-card:: :fa:`magic` With the wizard
      :link: /start/install-wizard
      :link-type: doc

      Download ``./install`` and answer its questions.

   .. grid-item-card:: :fa:`terminal` Manual install
      :link: /start/install-manual
      :link-type: doc

      Pass the service account and the data folders on the command line.

   .. grid-item-card:: :fa:`cogs` With Ansible
      :link: /start/install-ansible
      :link-type: doc

      The same settings as the wizard, written as a playbook.

   .. grid-item-card:: :fa:`hdd` Without internet
      :link: /start/install-offline
      :link-type: doc

      Install from a folder of release files on a machine that cannot download them.

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Install

   Prerequisites<install-web>
   From a package<install-package>
   With the wizard<install-wizard>
   Manual install<install-manual>
   With Ansible<install-ansible>
   Without internet<install-offline>

Verify
======

After ``./install`` finishes, start the website and bind the data folders.

.. grid:: 1 2 2 3
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`clipboard-check` Verify the install
      :link: /start/verify
      :link-type: doc

      Start the website, bind data folders, and see which account does what.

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

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: Set up

   attach-slurm
   enable-remote-access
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
