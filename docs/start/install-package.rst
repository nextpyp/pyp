:orphan:

==============
From a package
==============

.. note::

   This page is temporarily unpublished. The package install path is not listed on Get started.

.. warning::

   The packages are experimental and are not built for the current release. The installer was rebuilt around the ``nextpyp`` program, and the packaging described below has not been moved to it yet: on a host that has the package, ``./install`` refuses to run, and ``nextpyp configure`` no longer performs a package's first-time setup. Use :doc:`install` until this page says otherwise.

If your site tracks software with ``dnf`` or ``apt``, this page is for you. There is an RPM for Rocky Linux and other Red Hat systems, and a DEB for Debian and Ubuntu.

The package installs:

* the programs and libraries
* the ``nextpyp`` service account
* the systemd units

It does **not** contain the containers, contact the network, or start nextPYP. A package install is always an administrator install on one machine, with a single storage folder.

.. warning::

   The package path is new and narrower than ``./install``:

   * It sets up a **workstation layout** only. ``sudo nextpyp configure`` asks for one storage folder and records it in ``/etc/nextpyp/install.env``. It does not ask for the shared, scratch, or SLURM settings, so a web server for a SLURM cluster should use :doc:`install-settings` (the command-line form, with the cluster folders) and not the package.
   * ``dnf upgrade nextpyp`` and ``apt install nextpyp`` replace the programs and units. They do not download or swap the containers, and ``nextpyp upgrade`` refuses to run on a package host.
   * The reverse proxy (``install-rprox``) is not in this package. The SLURM login-node files are a separate package, ``nextpyp-login``, built from the same release (see :doc:`/reference/hpc-request`).

   If any of those apply to you, no problem: install with the wizard instead.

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

    The package depends on ``apptainer``, which is not in the Debian or Ubuntu repositories. Install it first (see :doc:`install`), then add the repository and its key:

    .. code-block:: shell

       sudo wget -O /usr/share/keyrings/nextpyp-archive-keyring.gpg \
         https://nextpyp.app/files/pyp/nextpyp-archive-keyring.gpg
       sudo wget -O /etc/apt/sources.list.d/nextpyp.sources \
         https://nextpyp.app/files/pyp/deb/nextpyp.sources
       sudo apt update
       sudo apt install -y nextpyp

The signing key fingerprint is ``B718ABAD58A8687BF070E4EF6E7FB3FB9344BA32``.

What the package places:

* ``/usr/bin/nextpyp``
* libraries under ``/usr/lib/nextpyp``
* the SLURM template at ``/usr/share/nextpyp/templates/default.peb``
* units ``nextPYP``, ``nextPYP-fetch``, and ``nextPYP-rprox`` under ``/usr/lib/systemd/system``

``systemd-sysusers`` creates the ``nextpyp`` service account. The post-install message says what to run next.

Configure and start
-------------------

.. code-block:: shell

   sudo nextpyp configure

``configure`` asks for the storage folder (default ``/opt/nextpyp``). Pick a disk with room to spare: that folder needs at least 80 GiB free, or the command stops before anything is downloaded. Then it:

#. Writes ``/etc/nextpyp/install.env`` with ``PYP_STORAGE``, ``PYP_USER=nextpyp``, ``PYP_AUTH=login``, and ``PYP_FETCH=background``.
#. Runs the packaged installer (``/usr/lib/nextpyp/install``) non-interactively with those answers.
#. Lays out ``local/``, ``shared/``, and ``sharedExec/`` in the storage folder, and writes ``config.toml`` and ``installed.toml``.
#. Downloads the website container (``nextPYP.sif``).
#. Writes two systemd drop-ins that point the package units at ``install.env``:

   * ``/etc/systemd/system/nextPYP.service.d/install.conf``
   * ``/etc/systemd/system/nextPYP-fetch.service.d/install.conf``

#. Leaves ``/usr/bin/nextpyp`` and the unit files to the package.
#. Enables and starts ``nextPYP``, then starts ``nextPYP-fetch`` for the compute container (tens of GiB) in the background.

Follow the compute download with:

.. code-block:: shell

   nextpyp fetch-status --watch

The installer's transcript is in ``<storage>/logs/``.

.. tip::

   **Storage on NFS.** A root-squashed export refuses root, so name the login that owns the download:

   .. code-block:: shell

      sudo PYP_ADMIN="$USER" nextpyp configure

.. tip::

   **No internet.** Set ``PYP_DIST`` in ``/etc/nextpyp/install.env`` to a folder of release files (see :doc:`install-offline`) before running ``configure``.

When ``configure`` finishes, continue with steps 4 and 5 on :doc:`install` using the administrator tab. A later upgrade is ``dnf upgrade nextpyp`` or ``apt install nextpyp``, not ``./install`` and not ``nextpyp upgrade``; see :doc:`upgrade`. Other systems, and an install without root, use :doc:`install`.
