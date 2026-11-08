=============
Prerequisites
=============

These instructions install the web interface. To install the command line, follow :doc:`these instructions</cli/installation>`.

Before you install
==================

Supported operating systems
---------------------------

``nextPYP`` has been tested and works on the following operating systems:

* `Rocky Linux 8.6 <https://docs.rockylinux.org/release_notes/8_6>`_
* `CentOS 7 <https://wiki.centos.org/action/show/Manuals/ReleaseNotes/CentOS7.2009>`_
* `Ubuntu 22.04.1 LTS <https://releases.ubuntu.com/22.04/>`_
* `Debian 12 Bookworm <https://www.debian.org/releases/bookworm>`_

.. _prerequisites:

Prerequisites
-------------

* **A modern browser**

  A current desktop browser: the current or previous major version of Chrome, Firefox, Edge, or Safari.
  The website is what you use after the install. Internet Explorer is not supported.

* **Service account**

  A separate service account is required only for an administrator install: ``./install`` run with ``sudo`` or as root, a package install, or Ansible. That account runs the website and should not have administrative privileges, because the website may be exposed to external networks. On a single machine you do not create it: the installer does, as a system account with no login shell. The default name is ``nextpyp``.

  A regular-account install does not need one. ``./install`` runs the website as the person who started it.

  .. note::

    On a cluster, the service account must exist **before** the install, in your directory service (LDAP or similar), with the same UID on the web server, the SLURM login nodes, and the shared filesystem, and with a shell that can run commands over SSH. The website connects to the login node as this account. If the installer cannot find the account it creates a local one, which the cluster will not recognize.

  .. dropdown:: Which user runs what

    Four accounts show up in an administrator install. On a regular-account install they are all the same person.

    .. list-table::
       :header-rows: 1
       :widths: 22 78

       * - Account
         - What it does
       * - Administrator
         - The login that ran ``sudo ./install`` (or ``PYP_ADMIN``). Owns ``nextPYP.sif``, ``nextpyp``, and the containers. Runs ``nextpyp upgrade``, ``rollback``, ``maintenance``, ``prune``, ``backup-db``, and ``doctor``. The name is recorded in ``installed.toml``. Anyone in ``PYP_ADMIN_GROUP`` can run those same commands.
       * - Service account
         - The systemd unit runs the website as this account (``nextpyp`` by default). It owns ``local/`` (the database and the website logs) and the shared data folder. ``nextpyp start``, ``stop``, and ``restart`` also allow this account. On a cluster, the SSH connection to the login node is always made as this account.
       * - Website user
         - Uses the website and owns their own projects. Without a link to an operating-system user, their jobs run as the service account. On a cluster, ``sudo nextpyp user-add <username>`` lets the website become that person: with ``web.userSwitch = "sudo"`` the switch is ``sudo`` to the user, and the helper is ``/usr/libexec/nextpyp/user-processor``. An older install uses a setuid copy under ``shared/user-processors`` until ``nextpyp migrate-user-switch``. See :doc:`enable-login`.
       * - Root
         - Creates the service account and the folders it must own, copies ``nextpyp`` into ``/usr/bin``, and writes the systemd unit. ``user-add``, ``user-remove``, and ``upgrade-users`` run as root.

* **Storage space**

  Cryo-ET and cryo-EM data requires significant amounts of storage space -- on the order of terabytes.
  At the very least, you'll want to have access to a multi-terabyte partition (either an SSD mounted locally or a large capacity
  network-mounted share). nextPYP does best with fast local storage, but it can use slower remote storage as well.
  If you configure nextPYP to store its data on a typically-sized 10s of gigabyte operating system partition,
  you'll very quickly run out of space.

  .. tip::

    You can quickly see what storage devices your system has and how much space is available
    by running the ``df`` command:

    .. code-block:: bash

      df -h

* **Access to GPUs (optional)**

  GPUs are only required to execute certain processing steps in ``nextPYP`` (e.g.: train neural networks for particle picking, run MotionCor3 for frame alignment or Aretomo for tilt-series alignment and reconstruction). The NVIDIA driver must already be installed; ``nvidia-smi`` should list the GPU before you install nextPYP. ``nextPYP`` uses Apptainer_ and passes ``--nv`` for an NVIDIA GPU and ``--rocm`` for an AMD GPU. The installer records ``PYP_NV=true`` or ``PYP_ROCM=true`` in ``install.env``. MotionCor3, AreTomo, Relion's CUDA build, and the CUDA PyTorch steps remain NVIDIA-only. On an AMD-only machine those programs stop before they run.

Operating system packages
-------------------------

The website needs Apptainer_ (formerly Singularity), the program that runs nextPYP's containers, and ``wget`` or ``curl`` to download files. The containers are built for ``x86_64`` only. ``./install`` and ``nextpyp upgrade`` refuse any other machine with ``This machine is aarch64.`` and ``nextPYP's containers are built for x86_64 only.``

In most cases you do not install these yourself:

* The **wizard** (``./install`` with no settings in front of it) asks ``Install Apptainer and wget now? [Y/n]`` when either is missing, and the default is yes. Those steps run as root. A regular-account install can take them only if the account can use ``sudo``; otherwise answer ``n`` and have an administrator install Apptainer and wget by hand (below) before running ``./install``.
* A **package** install depends on ``apptainer``, ``wget``, and ``systemd``, so the package manager installs them. On Red Hat systems, enable EPEL first (below).
* A **command-line** install (``./install`` with ``PYP_*`` settings or ``--non-interactive``) installs nothing unless you pass ``PYP_INSTALL_DEPS=true``.
* **Ansible**: the shipped role runs ``dnf install`` or ``apt-get install`` itself; see :doc:`install-ansible` for what that does and does not cover.
* An install **without internet** (:doc:`install-offline`) cannot download Apptainer. Install it on that machine first.

.. _Apptainer: http://apptainer.org/

.. dropdown:: Installing Apptainer and wget by hand

   .. tab-set::
     :sync-group: install_web_os

     .. tab-item:: Debian-based Linux (including Ubuntu)
       :sync: debian

       Apptainer is not in the Debian or Ubuntu repositories. Download the package from the Apptainer project and install it with ``apt-get``, which also installs its dependencies:

       .. code-block:: bash

         sudo apt-get install -y wget
         wget https://github.com/apptainer/apptainer/releases/download/v1.3.4/apptainer_1.3.4_amd64.deb
         sudo apt-get install -y ./apptainer_1.3.4_amd64.deb

       Ubuntu 23.10 and later also need an AppArmor profile for Apptainer. ``PYP_INSTALL_DEPS`` writes ``/etc/apparmor.d/apptainer`` and reloads AppArmor; by hand, see :doc:`/help/troubleshooting`.

     .. tab-item:: RedHat-based Linux (including CentOS and Rocky Linux)
       :sync: rhel

       Apptainer is in the EPEL_ repository. Enable it first, then install the packages:

       .. _EPEL: https://www.redhat.com/en/blog/whats-epel-and-how-do-i-use-it

       .. code-block:: bash

         sudo dnf install -y epel-release
         sudo dnf install -y apptainer wget

   These are the same commands ``PYP_INSTALL_DEPS=true`` runs, in the same order. They are listed by ``./install --print-root-steps`` and skipped when Apptainer is already installed and a downloader is present. ``./install`` then runs ``apptainer --version``. A command that exists but cannot read ``/etc/apptainer/apptainer.conf`` stops the install. A root install also requires that directory to be searchable and that file to be readable by other accounts, because the account that runs nextPYP is not root.

Pick an install
===============

Pick one way to install. Each path ends on :doc:`verify`: a website on this machine, with data folders you bind in afterwards.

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

If you are not sure, use the wizard. The command-line form of ``./install``, for scripted installs with every setting spelled out, is on the same page.

Whichever path you take, the installer remembers your answers:

* Confirmed wizard answers are saved in ``.wizard.env`` in the folder where ``./install`` was started.
* The next ``./install`` uses those answers and does not ask again.
* ``./install --interactive`` asks again, with the saved answers as the defaults.
* A setting given on the command line wins over the saved file.

Getting Help
------------

Getting ``nextPYP`` installed and working correctly can be tricky sometimes,
especially since everyone's needs are just a little different.
We've done our best to build an install process that's flexible enough to work in many different environments,
but sometimes things still might not work out perfectly.

If the installer stops with an error, :doc:`/help/troubleshooting` lists the common messages and what to do about each. If you have questions, need clarification on any of the installation options, or are just looking for a little
help getting through the installation, visit the :doc:`Support</help/known-issues>` page for a list of available support resources.

How the installer checks downloads, what runs as root, and what a support bundle contains is on :doc:`security`.
