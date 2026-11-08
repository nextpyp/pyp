===============
With the wizard
===============

On a terminal, ``./install`` asks a short list of questions and saves the answers. The same script accepts those answers on the command line. Prerequisites are on :doc:`install-web`.

.. _install-script:

Download and run the installation script
----------------------------------------

``./install`` is the installer. The questions below run it. The :ref:`command line <install-command-line>` passes the answers instead. :doc:`Ansible <install-ansible>` runs ``./install --non-interactive``. :doc:`An install without internet <install-offline>` runs the copy of ``./install`` in the release folder. A :doc:`package <install-package>` install does not use this script.

A machine without internet access uses a folder of release files instead of the download. See :doc:`install-offline`.

.. tab-set::
   :sync-group: install_web_user

   .. tab-item:: I'm using a regular user account
      :sync: user

      First, create the folder where ``nextPYP`` will be installed.
      The location can be anywhere you have write access and also has lots of free space available.
      You'll probably want at least one terabyte to start. Assuming you have a generous storage quota in
      your home folder, try ``~/nextPYP``:

      .. code-block:: bash

         cd ~/
         mkdir nextPYP
         cd nextPYP

      Then, download the installation script:

      .. code-block:: bash

         wget https://nextpyp.app/files/pyp/latest/install

      Feel free to inspect the installation script. It's meant to be fairly readable. Once you're confident that
      it does what you want, mark it executable:

      .. code-block:: bash

         chmod u+x install

      Finally, run the installation script to install ``nextPYP``:

      .. code-block:: bash

         ./install

   .. tab-item:: I'm using an administrator account
      :sync: admin

      First, create the folder where ``nextPYP`` will be installed. This folder should be on the local
      filesystem of the web server machine. Something like ``/opt/nextPYP`` works well.

      This folder won't need huge amounts of free space, but you'll need at least a few hundred megabytes or so
      for the executable files.

      .. warning::

         While you can install ``nextPYP`` to a networked folder, doing so often comes with performance penalties,
         since reading files from remote folders can be much slower than a local folder. For the best performance,
         install ``nextPYP`` to a folder in the web server's local filesystem. A good choice is ``/opt`` which is
         traditionally used in Linux for optional software.

      This folder should be owned by `root` or your administrator account.
      The installation folder should *not* be owned by, or writable by, the service account,
      for security reasons.

      Navigate to the folder in a shell session:

      .. code-block:: bash

         sudo mkdir -p /opt/nextPYP
         cd /opt/nextPYP

      Then, download the installation script:

      .. code-block:: bash

         sudo wget https://nextpyp.app/files/pyp/latest/install

      .. note::

         Other versions can be installed by downloading an installation script by its version number.
         In the URL above, replace ``latest`` with the desired version number.
         For example, if you wanted to specifically install version ``0.5.0``, you would download the
         installation script at ``https://nextpyp.app/files/pyp/0.5.0/install``.

      Feel free to inspect the installation script. It's meant to be fairly readable. Once you're confident that
      it does what you want, mark it executable:

      .. code-block:: bash

         sudo chmod u+x install

      The installation script has a few different settings, configured as environment variables, to handle different
      needs during installation. Choose the scenario below that describes your computing hardware to
      explain the settings you'll need for installation.

      .. tab-set::
         :sync-group: install_web_hardware

         .. tab-item:: Desktop workstation
            :sync: workstation

            To install on a typical workstation, you'll need to set the ``PYP_USER`` and ``PYP_STORAGE`` settings.

            * ``PYP_USER``
                The name of the service account that you created in the prerequisites section, probably ``nextpyp``.

            * ``PYP_STORAGE``
                This folder will be used to hold all of nextPYP's data files and requires a lot of storage space.
                Set this setting to a folder on a storage device with at least a terabyte of capacity.
                Ideally, this storage device is a large-capacity SSD or hard drive that is attached directly to your
                workstation and mounted in the local filesystem.

                This folder should exist, but it should be empty before installation. The installer will create
                subfolders in this folder to hold different kinds of data.

                The folder path might look something like: ``/large-storage/nextpyp``.

                Finally, the folder should be owned by ``root``. If it doesn't exist already, you can create it with:

                .. code-block:: bash

                   sudo mkdir -p "/large-storage/nextpyp"

            Once you've decided what values to use for these settings, run the installer like this:

            .. code-block:: bash

               sudo PYP_USER="service_acct" PYP_STORAGE="/large-storage/nextpyp" ./install

         .. tab-item:: Compute cluster
            :sync: cluster

            For a cluster installation, there are several required settings, and a few optional ones.
            They're all described in detail below.

            * ``PYP_USER`` (required)
                The name of the service account. The service account should be an unprivileged user for security reasons.
                This user should also have read and write access to any filesystems shared with the cluster.

            * ``PYP_GROUP`` (optional)
                The group of the service account. By default, the installer will try using a group with the same name as the
                account. If the installer fails with an error like: ``$username is not a valid group``, then you'll need to
                set ``PYP_GROUP`` explicitly: eg, ``PYP_GROUP=services``

            * ``PYP_LOCAL`` (optional)
                The local folder holds mainly the nextPYP database files, so it should be in fast local
                storage. A storage device like an NVME or an SSD is ideal here.

                Without this setting, the installer will place the local folder under the installation folder.
                If the storage device serving your installation folder has at least a hundred gigabytes of space,
                the default is probably fine.

                If not, then you'll want to set this setting to a folder with more space.
                In that case, set ``PYP_LOCAL`` to a folder that already exists and is owned
                by the service account, eg, ``PYP_LOCAL="/nvme/nextPYP"``.

            * ``PYP_SHARED_DATA`` (required)
                This folder holds all the data that is shared between the web server and the compute nodes in the cluster.
                Set this setting to a folder on your networked filesystem (e.g., NFS) that has lots of free space --
                at least a few terabytes. Over time, this folder can grow very large --
                potentially tens or hundreds of terabytes, or even more.

                This folder should already exist and be owned by the service account,
                eg, ``PYP_SHARED_DATA="/nfs/users/service_acct/nextPYP/data"``.

            * ``PYP_SHARED_EXEC`` (required)
                This folder holds executable files and configuration shared between the web server and the compute nodes.

                This folder should already exist and be owned by an administrator account, *not* the service account.
                The service account should have read-only access to this folder. For security, the service account must *not*
                have write access to the executable and configuration files here.

                Pick a folder on your networked filesystem that already exists and has at least a few tens of gigabytes
                of space, eg, ``PYP_SHARED_EXEC="/nfs/nextPYP/exec"``. The executable files stored here are container images
                which can get pretty big.

            * ``PYP_SCRATCH`` (required)
                This folder holds temporary data for computations on the compute nodes. It should be hosted on fast local
                storage devices like NVME drives or SSDs *on each compute node, not networked storage*.
                The web server has no need to access this folder.

                This folder should have hundreds of gigabytes of free space.

                .. warning::

                   On many systems, ``/tmp`` may not be large enough. If you want to use ``/tmp`` as scratch,
                   verify it has enough space first.

                This folder should already exist and be writable by the service account,
                eg, ``PYP_SCRATCH=/scratch/nextPYP``

            Choose the settings according to your needs and then send them as environment variables to the installer.
            For example, setting a couple of the settings for the installer would look like this:

            .. code-block:: bash

               sudo PYP_USER="service_acct" PYP_SHARED_DATA="/nfs/nextPYP/data" ./install

            .. note::

               Create any folders referenced by the installation settings before running the installer.
               The installer will not create these folders for you.

The install script will download the rest of the needed software components and set them up.
Total download sizes are in the tens of gigabytes, so on a fast internet connection,
the installation script would need at least a few minutes to finish.

.. _install-command-line:

From the command line
---------------------

The same ``./install`` script takes the answers as variables, so it does not ask. ``./install --yes`` accepts every default. ``./install --non-interactive`` never asks. Create any folder the variables name before running it. ``PYP_CREATE=true`` creates a storage folder that is not there yet.

A regular account, accepting the defaults:

.. code-block:: bash

   cd ~/
   mkdir nextPYP
   cd nextPYP
   wget https://nextpyp.app/files/pyp/latest/install
   chmod u+x install
   ./install --yes

An administrator account on a workstation:

.. code-block:: bash

   sudo mkdir -p /opt/nextPYP
   cd /opt/nextPYP
   sudo wget https://nextpyp.app/files/pyp/latest/install
   sudo chmod u+x install
   sudo PYP_USER="nextpyp" PYP_STORAGE="/large-storage/nextpyp" ./install --non-interactive

An administrator account on a cluster. The shared and scratch folders must already exist:

.. code-block:: bash

   sudo PYP_USER="nextpyp" \
     PYP_SHARED_DATA="/nfs/nextPYP/data" \
     PYP_SHARED_EXEC="/nfs/nextPYP/exec" \
     PYP_SCRATCH="/scratch/nextpyp" \
     ./install --non-interactive

What a successful run looks like
--------------------------------

Pressing Enter through the questions on a workstation, as a regular account, ends with a plan and then the website address. The directories are the ones just confirmed. An administrator install names the service account instead of the current login, and the root steps are prefixed with ``[root]``.

.. code-block:: text

   nextPYP setup. Press Enter to accept a default. --yes accepts every default.
   This is a workstation install. Cluster questions are skipped.
   The installer will:
   - Run as the current account alice
   - Install nextPYP in /home/alice/nextPYP
   - Store data in /data/cryo (local, shared, and scratch under it)
   - Add data folders later with: nextpyp config add pyp.binds <folder>
   - Open the website at http://localhost:8080/
   - Listen on this computer only. Authentication: login
   - Download the containers in the background
   - Start nextPYP when you log in
   First login: open that address and create the administrator account.
   Saved answers to /home/alice/nextPYP/.wizard.env.
   The next ./install uses them. Run ./install --interactive to change them.
   The compute container is about 44 GiB. This installer will not wait for it.
   Watch the download with: "/home/alice/nextPYP/nextpyp" fetch-status
   Website is answering.
   Open: http://127.0.0.1:8080/
   If this is a new install, the first page creates the administrator account.

``Website is answering.`` is the line that means the install succeeded. The compute container keeps downloading after that. ``nextpyp fetch-status`` shows that download.

Settings
--------

On a terminal, with none of these settings already set, ``./install`` asks the questions below. Press Enter to take the default shown in brackets. ``./install --yes`` accepts every default. ``./install --non-interactive`` never asks. ``PYP_NONINTERACTIVE=1`` does the same. ``PYP_YES=1`` accepts the defaults.

``PYP_PROFILE``
    ``cluster`` when ``sbatch`` is on ``PATH``, otherwise ``workstation``. Set it to choose the preset. A cluster install asks for the shared folders and SLURM. A workstation install skips those questions.

``PYP_INSTALL_DEPS``
    Default ``true`` when Apptainer, or both ``wget`` and ``curl``, is missing. ``false`` skips that install.

``PYP_INSTALL_DIR``
    Default ``/opt/nextpyp`` when that directory is writable, otherwise the directory where ``./install`` was started. A folder under Downloads or ``/tmp`` is named as not permanent.

``PYP_USER``
    Default ``nextpyp`` when the installer is root. A regular account is not asked: the install runs as that login.

``PYP_GROUP``
    Default the service account's existing group, or a group of the same name. Asked only for a root install.

``PYP_CREATE``
    Default ``true``. Creates a storage folder that is not there yet. A folder on a disk smaller than the installer's minimum is refused until ``PYP_HERE_OK=true`` for the install directory or ``PYP_STORAGE_OK=true`` for the storage directory.

``PYP_STORAGE``
    The workstation data disk. Default the largest filesystem of at least 1 TiB, skipping a root disk under 200 GiB. When no filesystem is that large, the default is the install directory.

``PYP_SHARED_DATA``
    Cluster only. Default ``/opt/nextpyp/shared``.

``PYP_SHARED_EXEC``
    Cluster only. Default ``/opt/nextpyp/sharedExec``.

``PYP_LOCAL``
    Cluster only. Default ``/opt/nextpyp/local``.

``PYP_SCRATCH``
    Cluster only. Default ``/scratch/nextpyp``. It must already exist on every compute node. The installer creates it only on this machine.

``PYP_BINDS``
    Default empty. A colon-separated list of data folders (``pyp.binds``).

``PYP_REMOTE``
    Default ``false``: the website listens on this computer only. ``true`` listens on the network and requires ``PYP_AUTH=login`` unless ``PYP_REMOTE_UNAUTHENTICATED_OK=true``.

``PYP_AUTH``
    Default ``login``. Also ``none`` or ``reverse-proxy``.

``PYP_WEBHOST``
    Default ``http://localhost:8080/`` on a workstation. On a cluster, ``http://`` plus this machine's hostname and ``:8080``.

``PYP_DOMAIN``
    Default empty. A name installs the HTTPS proxy and opens ports 80 and 443. Asked only when the website listens on the network.

``PYP_SLURM_LOCAL``
    Default ``true`` on a cluster: this machine is the controller, so no SSH key is generated.

``PYP_SLURM_HOST`` and ``PYP_SLURM_PATH``
    Default host ``local``. When the host is another machine, ``PYP_SLURM_PATH`` defaults to ``/usr/bin``.

``PYP_GPU_QUEUES``
    Default ``gpu`` when ``sinfo`` lists a GPU, otherwise the question is skipped. One partition name.

``PYP_QUEUES``
    Not asked. Unset unless a site needs a colon-separated list of CPU partitions.

``PYP_FETCH``
    Default ``background``. The website starts before the compute container finishes, and the download unit is enabled. ``foreground`` waits for that download.

``PYP_MIRROR``
    Unset. Downloads come from ``https://nextpyp.app/files/pyp/`` plus the version.

``PYP_DOWNLOAD_LIMIT``
    Unset, so wget is not rate limited. A value is passed to wget as ``--limit-rate``.

``PYP_SUDO``
    Default ``sudo``. ``doas`` uses doas wherever the installer would call sudo.

``PYP_USER_SERVICE``
    Default ``true`` for a regular account: a systemd user unit, started at login. A root install uses the system unit and does not ask.

``PYP_CONTAINER_SOURCE``
    Unset. Set it to an existing ``pyp.sif`` to adopt that file instead of downloading one.

``PYP_CLI_SHARE``
    Unset. ``true`` points a CLI install at the web copy.

``PYP_WEB_INSTALL``
    Unset. A CLI install looks for the web copy in ``/opt/nextpyp`` and then the home directory.

Confirmed answers are saved in ``.wizard.env`` in the directory where ``./install`` was started. The next ``./install`` uses those answers and does not ask again. ``./install --interactive`` asks again, with the saved answers as the defaults. A setting given on the command line wins over the saved file.

When ``./install`` finishes, :doc:`verify the install <verify>`.
