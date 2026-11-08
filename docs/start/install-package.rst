==============
From a package
==============

An RPM for Rocky Linux and other Red Hat systems, and a DEB for Debian and Ubuntu, for sites that track software with ``dnf`` or ``apt``. The package contains the programs, the ``nextpyp`` service account, and the systemd units. It does not contain the containers, it does not use the network, and it does not start nextPYP. A package install is always an administrator install on one machine, with a single storage folder.

.. warning::

   The package path is new and narrower than ``./install``:

   * It sets up a **workstation layout** only. ``sudo nextpyp configure`` asks for one storage folder and records it in ``/etc/nextpyp/install.env``. It does not ask for the shared, scratch, or SLURM settings, so a web server for a SLURM cluster should use :doc:`install-wizard` (the command-line form, with the cluster folders) and not the package.
   * ``dnf upgrade nextpyp`` and ``apt install nextpyp`` replace the programs and units. They do not download or swap the containers, and ``nextpyp upgrade`` refuses to run on a package host.
   * The reverse proxy (``install-rprox``) is not in this package. The SLURM login-node files are a separate package, ``nextpyp-login``, built from the same release (see :doc:`/reference/hpc-request`).

   If any of those apply to you, install with the wizard instead.

Install the package
-------------------

.. tab-set::
  :sync-group: install_web_os

  .. tab-item:: RedHat-based Linux (including Rocky Linux)
    :sync: rhel

    The repository is built for Enterprise Linux 9 (Rocky Linux 9, AlmaLinux 9, RHEL 9). Apptainer comes from EPEL, so enable that repository first:

    .. code-block:: shell

       sudo dnf install -y epel-release
       sudo dnf config-manager --add-repo https://nextpyp.app/files/pyp/rpm/nextpyp.repo
       sudo dnf install -y nextpyp

  .. tab-item:: Debian-based Linux (including Ubuntu)
    :sync: debian

    The package depends on ``apptainer``, which is not in the Debian or Ubuntu repositories. Install it first (see :doc:`install-web`), then add the repository and its key:

    .. code-block:: shell

       sudo wget -O /usr/share/keyrings/nextpyp-archive-keyring.gpg \
         https://nextpyp.app/files/pyp/nextpyp-archive-keyring.gpg
       sudo wget -O /etc/apt/sources.list.d/nextpyp.sources \
         https://nextpyp.app/files/pyp/deb/nextpyp.sources
       sudo apt update
       sudo apt install -y nextpyp

The signing key fingerprint is ``B718ABAD58A8687BF070E4EF6E7FB3FB9344BA32``. The package places ``nextpyp`` in ``/usr/bin``, the libraries under ``/usr/lib/nextpyp``, the SLURM template at ``/usr/share/nextpyp/templates/default.peb``, and the units ``nextPYP``, ``nextPYP-fetch``, and ``nextPYP-rprox`` under ``/usr/lib/systemd/system``. ``systemd-sysusers`` creates the ``nextpyp`` service account. The post-install message says what to run next.

Configure and start
-------------------

.. code-block:: shell

   sudo nextpyp configure

``configure`` asks for the storage folder (default ``/opt/nextpyp``) and writes ``/etc/nextpyp/install.env`` with ``PYP_STORAGE``, ``PYP_USER=nextpyp``, ``PYP_AUTH=login``, and ``PYP_FETCH=background``. The folder must have at least 80 GiB free, or the command stops before anything is downloaded. It then runs the installer that ships with the package (``/usr/lib/nextpyp/install``) non-interactively with those answers. That installer lays out ``local/``, ``shared/``, and ``sharedExec/`` in the storage folder, writes ``config.toml`` and ``installed.toml``, downloads the website container, and writes two systemd drop-ins, ``/etc/systemd/system/nextPYP.service.d/install.conf`` and ``nextPYP-fetch.service.d/install.conf``, that point the package's units at ``install.env``. It leaves ``/usr/bin/nextpyp`` and the unit files to the package. Then it enables and starts ``nextPYP`` and starts ``nextPYP-fetch``, which downloads the 44 GiB compute container in the background. ``nextpyp fetch-status --watch`` follows that download. The transcript is in ``<storage>/logs/``.

If the storage folder is on NFS, ``configure`` must also know which login owns the download, because a root-squashed export refuses root. Pass it on the command line:

.. code-block:: shell

   sudo PYP_ADMIN="$USER" nextpyp configure

An air-gapped host sets ``PYP_DIST`` in ``/etc/nextpyp/install.env`` to a folder of release files (see :doc:`install-offline`) before running ``configure``.

When ``configure`` finishes, :doc:`verify the install <verify>` using the administrator tab. A later upgrade is ``dnf upgrade nextpyp`` or ``apt install nextpyp``, not ``./install`` and not ``nextpyp upgrade``; see :doc:`upgrade`. Other systems, and an install without root, use :doc:`install-wizard`.
