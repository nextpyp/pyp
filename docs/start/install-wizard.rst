==============
Run the wizard
==============

``./install`` is the installer. Run with nothing in front of it, it asks a short list of questions, shows a plan, and installs. Prerequisites are on :doc:`install-web`. Words like *service account*, *container*, and *bind* are defined in the :ref:`glossary <install-glossary>` at the end of this page.

.. admonition:: Which account should I use?

   **Regular user account**: you are installing for yourself, on one computer, and you will start nextPYP from your own login. No ``sudo`` is needed. Apptainer must already be on the machine (see :doc:`install-web`); if it is not, your administrator installs it once, or, if you do have ``sudo``, the wizard offers to install it for you. Having ``sudo`` does not mean you have to pick the administrator tab.

   **Administrator account**: several people will use this install, you want it to start at boot as a system service under its own :term:`service account`, or you are attaching a SLURM cluster. Run the installer with ``sudo``.

   The tabs below, and on :doc:`verify`, follow that choice.

.. _install-script:

Download and run the installation script
----------------------------------------

.. tab-set::
   :sync-group: install_web_user

   .. tab-item:: I'm using a regular user account
      :sync: user

      **1. Find your data disk.** nextPYP stores its data in a *storage folder* that the wizard asks for. It should be on a disk with at least a terabyte free, in a folder you own. ``df -h`` lists the disks and their free space; ``ls -ld /PATH/TO/YOUR/DISK`` shows who owns a folder. If the disk already has a folder that belongs to you, or your home folder is on a large disk, use that:

      .. code-block:: bash

         df -h
         mkdir -p /PATH/TO/YOUR/DISK/nextpyp

      A freshly mounted disk is usually owned by ``root``, and ``mkdir`` there fails with ``Permission denied``. In that case ask your administrator to create the folder and make it yours; these are the two commands they run:

      .. code-block:: bash

         sudo mkdir -p /PATH/TO/YOUR/DISK/nextpyp
         sudo chown "<your login>": /PATH/TO/YOUR/DISK/nextpyp

      Replace ``/PATH/TO/YOUR/DISK`` with the mount point ``df -h`` showed, for example ``/mnt/data``. Give that folder at the *Storage folder* question. Do not put data under ``/opt``, ``/srv``, ``/usr``, ``/var``, ``/etc``, or ``/tmp``: the configuration tool refuses system folders.

      **Check that Apptainer is installed.** ``apptainer --version`` prints a version when it is. If it prints ``command not found``, ask your administrator to install it (the commands are on :doc:`install-web`). The installer cannot do this for you without ``sudo``.

      **2. Make a folder for the program.** This folder holds the installer, the website container, and the database. A few hundred megabytes is enough. Your home folder works:

      .. code-block:: bash

         mkdir -p ~/nextPYP
         cd ~/nextPYP

      **3. Download the installation script.** It is a readable shell script. Inspect it if you like, then mark it executable. ``-O install`` / ``-o install`` always writes the file named ``install``, so a second download does not leave ``install.1`` beside it:

      .. tab-set::
         :sync-group: install_download

         .. tab-item:: wget
            :sync: wget

            .. code-block:: bash

               wget -O install https://nextpyp.app/files/pyp/latest/install
               chmod u+x install

         .. tab-item:: curl
            :sync: curl

            .. code-block:: bash

               curl -fsS -o install https://nextpyp.app/files/pyp/latest/install
               chmod u+x install

      **4. Run it.**

      .. code-block:: bash

         ./install

      Answer the questions in `What you'll be asked`_. With Apptainer already installed, nothing in the run needs ``sudo``. If Apptainer is missing, the first question is ``Install Apptainer and wget now? [Y/n]``: answer ``n`` unless you can use ``sudo``, and ask your administrator to install it. If ``./install`` stops with an error, fix the cause and run ``./install --interactive``: a plain ``./install`` would reuse the answers it saved, including the one that failed.

   .. tab-item:: I'm using an administrator account
      :sync: admin

      **1. Make the install folder.** The program files go in a folder on the web server's local disk, owned by ``root`` or your administrator account, never by the service account. A few hundred megabytes is enough. The installer's canonical location is ``/opt/nextpyp``, and the wizard offers it as the default:

      .. code-block:: bash

         sudo mkdir -p /opt/nextpyp
         cd /opt/nextpyp

      .. warning::

         Installing to a networked folder works but is slower, because the website reads its files from that folder. Keep the install folder on the local filesystem.

      **2. Make the data folders.**

      *Workstation*: one storage folder, on a disk with at least a terabyte free, owned by ``root``. The installer creates ``local``, ``shared``, ``sharedExec``, and ``scratch`` under it. A new disk still contains ``lost+found``; that is fine.

      .. code-block:: bash

         sudo mkdir -p /PATH/TO/YOUR/DISK/nextpyp

      *Cluster*: the folders are described under `Cluster folders`_. Create them before you run the installer. The service account must already exist in your directory service (LDAP or similar) with the same UID on the web server, the login nodes, and the shared filesystem. If the account is not found, the installer creates a local system account that the cluster does not know.

      **3. Download the installation script.** It is a readable shell script. Inspect it if you like, then mark it executable. ``-O install`` / ``-o install`` always writes the file named ``install``, so a second download does not leave ``install.1`` beside it:

      .. tab-set::
         :sync-group: install_download

         .. tab-item:: wget
            :sync: wget

            .. code-block:: bash

               sudo wget -O install https://nextpyp.app/files/pyp/latest/install
               sudo chmod u+x install

         .. tab-item:: curl
            :sync: curl

            .. code-block:: bash

               sudo curl -fsS -o install https://nextpyp.app/files/pyp/latest/install
               sudo chmod u+x install

      .. note::

         To install a specific version, replace ``latest`` in the URL with the version number, for example ``https://nextpyp.app/files/pyp/0.7.0/install``.

      **4. Run it.**

      .. code-block:: bash

         sudo ./install

      Put nothing between ``sudo`` and ``./install``. Any ``PYP_*`` setting on the command line turns the questions off and changes the defaults; that mode is described under `From the command line`_. ``sudo`` records your login as the administrator who owns the program files. If you are logged in as ``root`` directly, the installer asks which everyday login should own them.

      Answer the questions in `What you'll be asked`_. If ``./install`` stops with an error, fix the cause and run ``sudo ./install --interactive``.

The install script downloads the website container (about 400 MiB) and sets everything up, then starts a background download of the compute container (about 44 GiB). The website is usable before that download finishes. The wizard also installs Apptainer when it is missing, as a root step.

.. _install-questions:

What you'll be asked
--------------------

Press Enter to accept the default shown in brackets. The wizard asks only the questions that apply: a cluster is detected when ``sbatch`` is on ``PATH``, and the service-account questions appear only under ``sudo``. The text in the first column is the prompt as it appears on the terminal.

On a web server that does not have ``sbatch`` on ``PATH`` (typical when jobs go through a separate login node), force the cluster questions with ``PYP_PROFILE=cluster`` and keep the wizard on:

.. code-block:: bash

   sudo PYP_PROFILE=cluster ./install --interactive

``--interactive`` is required: any ``PYP_*`` setting alone turns the questions off. Setting ``PYP_SLURM_HOST``, ``PYP_SLURM_PATH``, or ``PYP_SLURM_LOCAL=true`` also forces a cluster install the same way. ``PYP_PROFILE=workstation`` forces a workstation install even when ``sbatch`` is on ``PATH``.

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - Prompt
     - Default
     - What to answer
   * - ``Install Apptainer and wget now? [Y/n]``
     - ``Y``
     - Asked only when Apptainer or a downloader is missing. The install runs as root, so on a regular-account install it needs ``sudo``: keep ``Y`` if you can use ``sudo``, otherwise answer ``n`` and ask your administrator to install Apptainer first (see :doc:`install-web`).
   * - ``Install directory``
     - ``/opt/nextpyp`` when you can write there, otherwise the current folder
     - Where the program files go. The folder you ran ``./install`` from is the usual answer. ``Downloads`` and ``/tmp`` are refused.
   * - ``Service account``
     - ``nextpyp``
     - ``sudo`` installs only. The account that runs the website. The installer creates it when it does not exist. If the name is an existing login with a shell, the wizard warns and asks ``Use <name> anyway? [y/N]``; on a cluster with a directory account, answer ``y``.
   * - ``Service group``
     - the account's group, or a group with the same name
     - ``sudo`` installs only, and skipped when a group named after the account already exists.
   * - ``Storage folder``
     - the mount point of the largest filesystem with at least 1 TiB
     - Workstation only. Type the folder you created in step 1, not the bare mount point. ``/`` is refused. The wizard prints a ``Local filesystems:`` list with sizes in KiB first.
   * - ``Shared data folder``
     - ``/opt/nextpyp/shared``
     - Cluster only. A folder on the shared filesystem, owned by the service account. Do not accept the default on a real cluster: ``/opt/nextpyp`` is local to the web server.
   * - ``Shared programs folder``
     - ``/opt/nextpyp/sharedExec``
     - Cluster only. A folder on the shared filesystem owned by an administrator, readable by the service account.
   * - ``Local website folder``
     - ``/opt/nextpyp/local``
     - Cluster only. Fast local storage on the web server for the database.
   * - ``Scratch folder (must exist on every node)``
     - ``/scratch/nextpyp``
     - Cluster only. Node-local fast storage on every compute node. The installer does not create or check it on the nodes. The next prompt, ``Confirm that path exists on every compute node? [y/N]``, defaults to ``Y``; answering ``N`` stops the install.
   * - ``Data folders, separated by colons (blank for none)``
     - blank
     - The folders that hold your microscope data, for example ``/mnt/data/raw:/mnt/data/projects``. You can add them later with ``nextpyp config add pyp.binds <folder>`` (see :doc:`verify`).
   * - ``Will people use nextPYP only from this computer? [Y/n]``
     - ``Y``
     - ``Y`` means the website listens on ``localhost`` and is reachable only from a browser on this machine. Answer ``n`` if you will open the website from another computer. ``n`` turns on login and asks ``Public domain name for HTTPS (blank for none)``; leave that blank on a private network. A cluster install does not ask: the compute nodes must reach the website, so it always listens on the network with login turned on (the wizard says ``This is a cluster install, so the website listens on the network for the compute nodes.``).
   * - ``SLURM login host, or 'local' if this machine is the controller``
     - ``local``
     - Cluster only. ``local`` means ``sbatch`` runs on this machine. On a web server that submits through SSH, type the login node's hostname; the wizard then asks ``Folder containing sbatch`` (default ``/usr/bin``).
   * - ``GPU partition (blank to skip)``
     - ``gpu``
     - Cluster only, and only when ``sinfo`` on this machine lists a GPU. One partition name.
   * - ``URL the cluster will use``
     - ``http://<this hostname>:8080``
     - Cluster only. The address compute nodes use to call the website back. It must not be ``localhost``.
   * - ``Start nextPYP now and at boot? [Y/n]``
     - ``Y``
     - Administrator account only. The systemd unit is installed either way. ``Y`` enables it and starts it. ``n`` leaves it installed, disabled, and stopped.
   * - ``Start nextPYP when you log in? [Y/n]``
     - ``Y``
     - Regular account only. Writes a systemd user unit and enables lingering, so the website is also started at boot.
   * - ``Proceed? [Y/n]``
     - ``Y``
     - Shown after the plan. ``n`` saves the answers and stops without installing.

The answers are saved in ``.wizard.env`` in the folder where ``./install`` was started. They are used again only if the install did not finish. Once ``installed.toml`` exists, ``./install`` prints ``nextPYP is already installed. Nothing to do.`` and exits; change settings with ``nextpyp config set`` instead (see :doc:`operate`).

.. _install-success:

What a successful run looks like
--------------------------------

The output is long: the plan, the root steps, download progress bars, and a summary box. The lines that matter are below. The plan lists the folders you just confirmed.

.. tab-set::
   :sync-group: install_web_user

   .. tab-item:: I'm using a regular user account
      :sync: user

      .. code-block:: text

         nextPYP setup. Press Enter to accept a default. --yes accepts every default.
         This is a workstation install. Cluster questions are skipped.
         ...
         The installer will:
         - Install Apptainer 1.3.4
         - Run as the current account alice
         - Install nextPYP in /home/alice/nextPYP
         - Store data in /mnt/data/nextpyp (local, shared, and scratch under it)
         - Add data folders later with: nextpyp config add pyp.binds <folder>
         - Open the website at http://localhost:8080/
         - Listen on this computer only. Authentication: login
         - Download the containers in the background
         - Start nextPYP when you log in
         First login: open that address and create the administrator account.
         Proceed? [Y/n]
         Saved answers to /home/alice/nextPYP/.wizard.env.
         ...   (download progress)
         NOTE: This is a regular-account install. nextPYP runs as your systemd user service
               and starts when you log in. Check it with: systemctl --user status nextpyp
               To stop nextPYP, run: "/home/alice/nextPYP/nextpyp" stop
               To restart nextPYP, run: "/home/alice/nextPYP/nextpyp" restart
         Wrote /home/alice/.config/systemd/user/nextpyp.service
         Website is answering.
         The compute container is about 44 GiB. This installer will not wait for it.
         Watch the download with: "/home/alice/nextPYP/nextpyp" fetch-status

         Finished installing nextPYP 0.7.4 !
         +---------------------------------------------+
         | nextPYP 0.7.4 is installed.                 |
         | ...                                         |
         +---------------------------------------------+

      ``Finished installing`` is the line that means the install succeeded. When you answered ``Y`` to *Start nextPYP when you log in*, the installer starts the user service and waits up to three minutes for ``Website is answering.``; if that line is missing, :doc:`verify` shows how to check. With ``n``, the ``NOTE`` instead says ``nextPYP is not started for you`` and gives the ``start`` command.

   .. tab-item:: I'm using an administrator account
      :sync: admin

      .. code-block:: text

         nextPYP setup. Press Enter to accept a default. --yes accepts every default.
         This is a workstation install. Cluster questions are skipped.
         ...
         The installer will:
         - Create the service account nextpyp
         - Install nextPYP in /opt/nextpyp
         - Store data in /mnt/data/nextpyp (local, shared, and scratch under it)
         - Add data folders later with: nextpyp config add pyp.binds <folder>
         - Open the website at http://localhost:8080/
         - Listen on this computer only. Authentication: login
         - Download the containers in the background
         - Start nextPYP now and at boot
         First login: open that address and create the administrator account.
         Proceed? [Y/n]
         Saved answers to /opt/nextpyp/.wizard.env.
         ...   ([root] steps, then download progress)
         Website is answering.
         Open: http://127.0.0.1:8080/
         If this is a new install, the first page creates the administrator account.
         ...   (systemctl status nextPYP)
         To start nextPYP, run: sudo systemctl start nextPYP
         The compute container is about 44 GiB. This installer will not wait for it.
         Watch the download with: "/opt/nextpyp/nextpyp" fetch-status

         Finished installing nextPYP 0.7.4 !
         +---------------------------------------------+
         | nextPYP 0.7.4 is installed.                 |
         | ...                                         |
         +---------------------------------------------+

      ``Website is answering.`` means the website started. ``Finished installing`` means the install succeeded.

In both cases the compute container keeps downloading after the installer exits. ``nextpyp fetch-status`` shows that download (``./nextpyp fetch-status`` from the install folder on a regular-account install). Then :doc:`verify the install <verify>`.

.. _install-cluster-folders:

Cluster folders
---------------

A cluster install separates the folders that a workstation install keeps under one storage folder. The wizard asks for each one, and the command line passes them as variables. Create them before running the installer, through your storage team if the filesystem is root-squashed. The installer refuses to create folders on a root-squashed export.

``PYP_SHARED_DATA`` (required on a cluster)
    All data shared between the web server and the compute nodes, on the networked filesystem, mounted at the same path everywhere. Owned by the service account. It grows to tens or hundreds of terabytes. Example: ``/nfs/nextpyp/shared``.

``PYP_SHARED_EXEC`` (required on a cluster)
    Executables and configuration shared with the compute nodes, including the 44 GiB compute container. On the networked filesystem, owned by an administrator account or ``root``, readable but not writable by the service account. Example: ``/nfs/nextpyp/sharedExec``.

``PYP_SCRATCH`` (required on a cluster)
    Temporary space for jobs, on fast local disk **on each compute node**, at the same path on every node. Hundreds of gigabytes. The installer does not create or check it on the nodes. When jobs run as linked users (:doc:`enable-login`), every user writes here, so use mode ``1777`` or a per-job path. Example: ``/scratch/nextpyp``.

``PYP_LOCAL`` (optional)
    The database and website logs, on fast local disk on the web server. Defaults to ``local`` under the install folder. Example: ``/nvme/nextpyp/local``.

``PYP_USER`` and ``PYP_GROUP``
    The service account and its group. On a cluster the account must be a directory account with the same UID on every machine, and it needs a shell that can run commands over SSH. ``PYP_GROUP`` is needed when the account's primary group does not share its name.

.. _install-command-line:

From the command line
---------------------

The same ``./install`` takes its answers as ``PYP_*`` variables. **Any ``PYP_*`` variable on the command line turns the questions off**, and the installer then uses different defaults from the wizard:

.. list-table::
   :header-rows: 1
   :widths: 24 24 52

   * - Setting
     - Wizard
     - Command line, when not given
   * - ``PYP_INSTALL_DEPS``
     - asks, default yes
     - Apptainer is **not** installed. The install stops with ``Apptainer is not installed.`` Pass ``PYP_INSTALL_DEPS=true``.
   * - ``PYP_CREATE``
     - ``true``
     - unset: every folder you name must already exist. Pass ``PYP_CREATE=true`` to create them.
   * - ``PYP_AUTH``
     - ``login``
     - ``none``: no login page, single-user mode. Pass ``PYP_AUTH=login``.
   * - ``PYP_FETCH``
     - ``background``
     - foreground on a fresh directory: the installer waits for the 44 GiB download. Pass ``PYP_FETCH=background``. A directory that already has ``installed.toml``, ``local/``, ``shared/``, or ``config.toml`` downloads in the background. Pass ``PYP_FETCH=wait`` to wait.
   * - ``PYP_PROFILE``
     - ``cluster`` when ``sbatch`` is on ``PATH``, otherwise ``workstation``
     - With ``./install --interactive``, ``cluster`` or ``workstation`` forces that question set (needed when ``sbatch`` is not on ``PATH``). Without ``--interactive``, the setting alone skips the questions; the layout then follows the folder variables (``PYP_STORAGE`` vs ``PYP_SHARED_DATA`` / ``PYP_SHARED_EXEC``), and ``[slurm]`` is written when ``PYP_SLURM_HOST`` or ``PYP_SLURM_LOCAL=true`` is set.

A command-line run on a fresh directory prints the rows from this table that apply to it, under ``Command-line install. These defaults differ from the wizard's:``, before it changes anything. Set the variable, or stop the run with Ctrl-C, if a listed default is not what you want.

A cluster install (``PYP_SLURM_HOST`` set) with ``PYP_REMOTE=false`` is refused: compute nodes could not reach a website bound to ``127.0.0.1``.

* ``./install --yes`` keeps the wizard defaults and does not ask.
* ``./install --non-interactive`` never asks and never reads a terminal.
* A root run that is not under ``sudo`` must also pass ``PYP_ADMIN=<login>`` (or ``PYP_ALLOW_ROOT_OWNER=true``) to name who owns the program files.

A regular account, accepting every wizard default. The download line is shown for ``wget``; with ``curl`` use ``curl -fsS -o install https://nextpyp.app/files/pyp/latest/install`` instead:

.. code-block:: bash

   mkdir -p ~/nextPYP
   cd ~/nextPYP
   wget -O install https://nextpyp.app/files/pyp/latest/install
   chmod u+x install
   ./install --yes

An administrator account on a workstation:

.. code-block:: bash

   sudo mkdir -p /opt/nextpyp
   cd /opt/nextpyp
   sudo wget -O install https://nextpyp.app/files/pyp/latest/install
   sudo chmod u+x install
   sudo PYP_USER=nextpyp PYP_STORAGE=/large-storage/nextpyp \
     PYP_INSTALL_DEPS=true PYP_CREATE=true PYP_AUTH=login PYP_FETCH=background \
     ./install --non-interactive

An administrator account on a web server that submits to a SLURM login node over SSH. ``PYP_STORAGE`` must **not** be set here: it would put every folder under one local path. The shared and scratch folders already exist (see `Cluster folders`_). Partitions are colon-separated lists:

.. code-block:: bash

   sudo PYP_USER=nextpyp \
     PYP_SHARED_DATA=/nfs/nextpyp/shared \
     PYP_SHARED_EXEC=/nfs/nextpyp/sharedExec \
     PYP_LOCAL=/opt/nextpyp/local \
     PYP_SCRATCH=/scratch/nextpyp \
     PYP_SLURM_HOST=slurm-login.example.org PYP_SLURM_PATH=/usr/bin \
     PYP_QUEUES=common PYP_GPU_QUEUES=gpu-a100:gpu-h100 \
     PYP_REMOTE=true PYP_AUTH=login \
     PYP_WEBHOST=http://nextpyp-web.example.org:8080 \
     PYP_INSTALL_DEPS=true PYP_CREATE=true PYP_FETCH=background \
     ./install --non-interactive

When the web server itself runs ``sbatch``, replace the two ``PYP_SLURM_*`` lines with ``PYP_SLURM_LOCAL=true``.

Re-running ``./install`` after a finished install prints ``nextPYP is already installed. Nothing to do.`` and exits. A folder that already has program files such as ``nextPYP.sif`` but no ``installed.toml`` is an older installation: ``./install`` stops with ``This folder already has an older nextPYP installation.`` and tells you to run ``./install --replace``. That replaces the program files and keeps the existing ``config.toml``. Each replaced file is moved to ``.previous/<process id>/`` under the install directory, and a replaced compute container is moved to ``containers/.previous/<process id>/``. ``nextpyp rollback --accept-migrated-db`` puts those copies back and keeps the current database. ``PYP_*`` settings are not applied to an existing configuration. ``--force`` does the same. Change settings with ``nextpyp config set`` (:doc:`operate`) and upgrade with ``nextpyp upgrade`` (:doc:`upgrade`).

Settings
--------

Every setting ``./install`` reads. *Wizard* is the value the questions default to; *Command line* is what applies when the variable is not given and the questions are off. When the two are the same, one value is shown.

``PYP_INSTALL_DIR``
    Default ``/opt/nextpyp`` when that directory is writable, otherwise the directory where ``./install`` was started. ``Downloads`` and ``/tmp`` are refused.

``PYP_USER``
    Wizard and command line: ``nextpyp`` when the installer is root. A regular account is not asked: the install runs as that login.

``PYP_GROUP``
    The service account's existing group, or a group of the same name. Asked only for a root install, and not asked when a group named after the account exists.

``PYP_ADMIN`` and ``PYP_ADMIN_GROUP``
    The login that owns the program files, and a group whose members may run ``nextpyp upgrade`` and the other administrator commands. Under ``sudo`` the administrator is the login that ran ``sudo``. A direct root login must set ``PYP_ADMIN`` or ``PYP_ALLOW_ROOT_OWNER=true``. See :doc:`security`.

``PYP_INSTALL_DEPS``
    Wizard: asks when Apptainer, or both ``wget`` and ``curl``, is missing; default yes. Command line: unset, nothing is installed.

``PYP_CREATE``
    Wizard: ``true``. Command line: unset, so every named folder must exist. A folder on a disk smaller than the installer's minimum is refused until ``PYP_HERE_OK=true`` (install directory) or ``PYP_STORAGE_OK=true`` (storage directory).

``PYP_PROFILE``
    Wizard: ``cluster`` when ``sbatch`` is on ``PATH``, otherwise ``workstation``. Set ``PYP_PROFILE=cluster`` with ``./install --interactive`` to get the cluster questions when ``sbatch`` is missing (for example on a web server that submits through a login node). ``PYP_SLURM_HOST``, ``PYP_SLURM_PATH``, or ``PYP_SLURM_LOCAL=true`` also force cluster; ``PYP_PROFILE=workstation`` forces workstation. Without ``--interactive``, any ``PYP_*`` setting turns the questions off.

``PYP_STORAGE``
    Workstation layout. The wizard default is the mount point of the largest filesystem of at least 1 TiB, skipping a root disk under 200 GiB; when none is that large, the install directory. Setting it on the command line puts ``local``, ``shared``, ``sharedExec``, and ``scratch`` under it and overrides the four cluster folder variables.

``PYP_SHARED_DATA``, ``PYP_SHARED_EXEC``, ``PYP_LOCAL``, ``PYP_SCRATCH``
    Cluster layout. Wizard defaults ``/opt/nextpyp/shared``, ``/opt/nextpyp/sharedExec``, ``/opt/nextpyp/local``, and ``/scratch/nextpyp``. See `Cluster folders`_.

``PYP_BINDS``
    Default empty. A colon-separated list of data folders, written to ``pyp.binds``.

``PYP_REMOTE``
    Default ``false``: the website listens on this computer only. ``true`` listens on the network and requires ``PYP_AUTH=login`` unless ``PYP_REMOTE_UNAUTHENTICATED_OK=true``. The wizard asks this as *Will people use nextPYP only from this network?*, where ``Y`` means ``false``.

``PYP_AUTH``
    Wizard: ``login``. Command line: ``none``. Also ``reverse-proxy``.

``PYP_WEBHOST``
    The URL compute jobs use to reach the website. Wizard default ``http://localhost:8080/`` on a workstation, ``http://`` plus this machine's hostname and ``:8080`` on a cluster.

``PYP_DOMAIN``
    Default empty. A name installs the HTTPS reverse proxy and opens ports 80 and 443. Asked only when the website listens on the network. A root install then prints ``sudo systemctl start``, ``stop``, ``status``, ``enable``, and ``disable`` for ``nextPYP-rprox``.

``PYP_SLURM_LOCAL``
    Wizard: ``true`` when you answer ``local`` to the login host question, meaning ``sbatch`` runs on this machine. Command line: unset. When both ``PYP_SLURM_LOCAL=true`` and ``PYP_SLURM_HOST`` are set, ``PYP_SLURM_LOCAL`` wins.

``PYP_SLURM_HOST`` and ``PYP_SLURM_PATH``
    The SLURM login node, and the folder that contains ``sbatch`` there. Wizard default for the path ``/usr/bin``. With ``PYP_SLURM_HOST`` set, the installer creates ``~<service account>/.ssh/id_ed25519`` and records the host key.

``PYP_QUEUES`` and ``PYP_GPU_QUEUES``
    Colon-separated partition lists, written to ``slurm.queues`` and ``slurm.gpuQueues``. The wizard asks only for one GPU partition, and only when ``sinfo`` on this machine lists a GPU; it never asks for ``PYP_QUEUES``. The first entry of ``slurm.queues`` is the partition jobs use when a block does not name one.

``PYP_USER_SWITCH``, ``PYP_USERS_GROUP``, ``PYP_JOB_PATH``
    How the website becomes a linked operating-system user (``sudo`` for a new install), the group of people it may become (``nextpyp-users``), and the ``PATH`` for commands the helper runs. See :doc:`enable-login` and :doc:`security`.

``PYP_FETCH``
    Wizard: ``background``. Command line on a fresh directory: unset, which downloads the compute container before the installer exits. On a directory that already has ``installed.toml``, ``local/``, ``shared/``, or ``config.toml``, unset downloads it in the background. ``background`` starts the website first and runs the download as a systemd unit. ``wait`` downloads it before the installer exits.

``PYP_MIRROR`` and ``PYP_DOWNLOAD_LIMIT``
    Unset. Downloads come from ``https://nextpyp.app/files/pyp/`` plus the version. A limit is passed to wget as ``--limit-rate``.

``PYP_SUDO``
    Default ``sudo``. ``doas`` uses doas wherever the installer would call sudo.

``PYP_USER_SERVICE``
    Default ``true``. A regular account gets a systemd user unit, plus ``loginctl enable-linger`` so it also starts at boot. A root install always writes the system unit. ``true`` enables that unit and starts it; ``false`` leaves it installed, disabled, and stopped. ``sudo systemctl enable --now nextPYP`` starts it later.

``PYP_CONTAINER_SOURCE``
    Unset. Set it to an existing ``pyp.sif`` to adopt that file instead of downloading one.

``PYP_DIST``
    Unset. A folder of release files instead of the public download URL.

``PYP_CLI_SHARE`` and ``PYP_WEB_INSTALL``
    Unset. For a :doc:`command-line install </cli/installation>` that shares the web install's container.

``PYP_NONINTERACTIVE=1`` is the same as ``--non-interactive``. ``PYP_YES=1`` is the same as ``--yes``. Confirmed wizard answers are saved in ``.wizard.env`` in the directory where ``./install`` was started; a setting given on the command line wins over that file.

.. _install-glossary:

Words used on these pages
-------------------------

.. glossary::

   service account
      A separate Linux user that runs the website, so the website cannot touch your own files. Only an administrator install has one. The default name is ``nextpyp``.

   Apptainer
      The program that runs nextPYP's software in sealed packages called containers. The wizard installs it when it is missing.

   container
      One file holding a program and everything it needs. nextPYP has two: the website container (``nextPYP.sif``, about 400 MiB) and the compute container (``pyp.sif``, about 44 GiB).

   bind
      Telling a container which of your folders it may see. nextPYP cannot see your data until its folders are bound. The list of bound folders is the ``pyp.binds`` setting.

   systemd
      The service manager on Linux. It starts nextPYP at boot and restarts it if it stops. An administrator install uses a system unit named ``nextPYP``; a regular-account install uses a user unit named ``nextpyp``.

   config.toml
      The settings file. You normally change it with ``nextpyp config set``, not by hand.

   workstation and cluster
      A workstation install runs jobs on the same machine. A cluster install submits jobs to a SLURM scheduler and needs the shared folders described under `Cluster folders`_. The wizard picks cluster when ``sbatch`` is on ``PATH``. When it is not, force the cluster questions with ``PYP_PROFILE=cluster ./install --interactive`` (or by setting ``PYP_SLURM_HOST``, ``PYP_SLURM_PATH``, or ``PYP_SLURM_LOCAL=true`` the same way).
