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

  A separate service account is required only for an administrator install: ``./install`` run as root, a package install, or Ansible. That account runs the website and should not have administrative privileges, because the website may be exposed to external networks. The installer creates it. The default name is ``nextpyp``.

  A regular-account install does not need one. ``./install`` runs the website as the person who started it.

  .. note::

    If you intend to attach a SLURM cluster later on, the account that runs the website needs access to the SLURM login node and to a shared filesystem.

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

  GPUs are only required to execute certain processing steps in ``nextPYP`` (e.g.: train neural networks for particle picking, run MotionCor3 for frame alignment or Aretomo for tilt-series alignment and reconstruction). ``nextPYP`` uses Apptainer_ and passes ``--nv`` for an NVIDIA GPU and ``--rocm`` for an AMD GPU. The installer records ``PYP_NV=true`` or ``PYP_ROCM=true`` in ``install.env``. MotionCor3, AreTomo, Relion's CUDA build, and the CUDA PyTorch steps remain NVIDIA-only. On an AMD-only machine those programs stop before they run.

Operating system packages
-------------------------

The website needs Apptainer_ (formerly Singularity). ``wget`` is used when it is installed. ``curl`` is used when ``wget`` is absent, and ``wget`` is not installed in that case. The containers are built for ``x86_64`` only. ``./install`` and ``nextpyp upgrade`` refuse any other machine with ``This machine is aarch64.`` and ``nextPYP's containers are built for x86_64 only.``

You do not install these packages yourself for every path:

* The wizard asks, when Apptainer or a downloader is missing, and the default answer is yes. Those steps run as root.
* A :doc:`package <install-package>` install depends on ``apptainer``, ``wget``, and ``systemd``, so the package manager installs them.
* :doc:`Ansible <install-ansible>` installs Apptainer and ``wget`` before it runs ``./install``.
* A command-line install does not, unless you set ``PYP_INSTALL_DEPS=true``.
* An install :doc:`without internet <install-offline>` cannot download Apptainer. It has to already be on that machine.

The commands below are for installing them by hand.

.. _Apptainer: http://apptainer.org/

.. comment:
   Looks like we're using sphinx-design for panels now?
   The panels in sphinx-design seem to be a bit different than panels from our old lib, sphinx-panels.
   See: https://sphinx-design.readthedocs.io/en/pydata-theme/tabs.html

.. tab-set::
  :sync-group: install_web_os

  .. tab-item:: Debian-based Linux (including Ubuntu)
    :sync: debian

    Install `wget`:

    .. code-block:: bash

      sudo apt-get install -y wget

    Download debian package for Apptainer:

    .. code-block:: bash

      wget https://github.com/apptainer/apptainer/releases/download/v1.3.4/apptainer_1.3.4_amd64.deb

    Install Apptainer:

    .. code-block:: bash

      sudo dpkg -i apptainer_1.3.4_amd64.deb

  .. tab-item:: RedHat-based Linux (including CentOS and Rocky Linux)
    :sync: rhel

    Before installing the packages, you will need first to enable the EPEL_ repository,
    if it was not enabled already:

    .. _EPEL: https://www.redhat.com/en/blog/whats-epel-and-how-do-i-use-it

    .. code-block:: bash

      sudo dnf install -y epel-release

    Then you can install the packages:

    .. code-block:: bash

      sudo dnf install -y apptainer wget

``PYP_INSTALL_DEPS=true`` runs those installs for you, before the download.
On Red Hat systems the root steps are ``dnf install -y epel-release`` and ``dnf install -y apptainer``. ``wget`` is added to that install only when neither ``wget`` nor ``curl`` is already present.
On Debian and Ubuntu the root steps download and install ``apptainer_1.3.4_amd64.deb``. The download uses ``curl`` when ``wget`` is absent. ``wget`` itself is installed only when neither downloader is present.
That package version is the one named ``NP_APPTAINER_VERSION`` in the installer.
Ubuntu 23.10 and later also receive ``/etc/apparmor.d/apptainer`` and ``systemctl reload apparmor``.
The commands are listed by ``./install --print-root-steps`` and skipped when Apptainer is already installed and ``wget`` or ``curl`` is present.
``./install`` then runs ``apptainer --version``. A command that exists but cannot read ``/etc/apptainer/apptainer.conf`` stops the install. A root install also requires that directory to be searchable and that file to be readable by other accounts, because the account that runs nextPYP is not root.

Pick an install
===============

Pick one way to install. Each path ends in the same place: a website on this machine, with data folders you bind in afterwards.

.. grid:: 1 2 2 3
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`box` From a package
      :link: /start/install-package
      :link-type: doc

      The usual install on Red Hat, Debian, and Ubuntu.

   .. grid-item-card:: :fa:`magic` With the wizard
      :link: /start/install-wizard
      :link-type: doc

      Download ``./install``, answer its questions, or pass the answers on the command line.

   .. grid-item-card:: :fa:`cogs` With Ansible
      :link: /start/install-ansible
      :link-type: doc

      The same settings as the wizard, written as a playbook.

   .. grid-item-card:: :fa:`hdd` Without internet
      :link: /start/install-offline
      :link-type: doc

      Install from a folder of release files on a machine that cannot download them.


The download steps, for a regular account and an administrator account, are on :doc:`install-wizard`.
After ``./install`` finishes, :doc:`verify the install <verify>`.

Getting Help
------------

Getting ``nextPYP`` installed and working correctly can be tricky sometimes,
especially since everyone's needs are just a little different.
We've done our best to build an install process that's flexible enough to work in many different environments,
but sometimes things still might not work out perfectly.

If you have questions, need clarification on any of the installation options, or are just looking for a little
help getting through the installation, visit the :doc:`Support</help/known-issues>` page for a list of available support resources.

How the installer checks downloads, what runs as root, and what a support bundle contains is on :doc:`security`.
