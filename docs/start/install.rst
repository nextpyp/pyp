===============
Install nextPYP
===============

These instructions install the web interface with an interactive wizard. You'll download a script, answer a short list of questions, and end up with a working instance of nextPYP.

* To pass every setting on the command line instead, see :doc:`install-settings`.
* To install the ``PYP`` command-line tools (no web interface), follow :doc:`these instructions</cli/installation>`.
* Words like *service account*, *container*, and *bind* are defined in the :ref:`glossary <install-glossary>` at the end of this page.


Before you start
----------------

``nextPYP`` runs on Linux on ``x86_64`` only. It has been tested on:

* `Rocky Linux 9 <https://docs.rockylinux.org/release_notes/9_0/>`_ and `Rocky Linux 8.6 <https://docs.rockylinux.org/release_notes/8_6>`_
* `CentOS 7 <https://wiki.centos.org/action/show/Manuals/ReleaseNotes/CentOS7.2009>`_
* `Ubuntu 24.04 LTS <https://releases.ubuntu.com/24.04/>`_ and `Ubuntu 22.04.1 LTS <https://releases.ubuntu.com/22.04/>`_
* `Debian 12 Bookworm <https://www.debian.org/releases/bookworm>`_

You'll also want:

* **A current desktop browser**

  Current or previous major version of Chrome, Firefox, Edge, or Safari. You will use this to access nextPYP after the install.

* **Plenty of storage**

  Cryo-EM and cryo-ET projects need significant space, on the order of terabytes. At the very least, plan on a multi-terabyte partition (a local SSD or a large network share). nextPYP does best with fast local storage, but slower remote storage works too. If you put the data on a typical tens-of-gigabytes OS disk, you'll run out of space quickly.

  .. tip::

     To see what disks you have and how much free space is left, run:

     .. code-block:: bash

        df -h

  If the root filesystem is only a few tens of gigabytes (common on cloud images), mount a larger data disk first and put the install and storage folders there. An administrator install puts only a few small files on the OS disk (the ``nextpyp`` command in ``/usr/bin`` is a three-line launcher, plus the systemd units and the sudo rule), so ``/`` needs no room to speak of when the website and data live elsewhere. Command-line installs on a disk smaller than 1 TiB (storage) or 100 GiB (install folder) need ``PYP_STORAGE_OK=true`` / ``PYP_HERE_OK=true``; see :doc:`install-settings`.

* **GPU card(s) (optional)**

  Only some processing steps need a GPU (for example ML-based particle picking, MotionCor3, or AreTomo). The NVIDIA driver must already be installed; ``nvidia-smi`` should list the GPU before you install nextPYP. ``nextPYP`` uses Apptainer_ and passes ``--nv`` for NVIDIA and ``--rocm`` for AMD. The installer records ``PYP_NV=true`` or ``PYP_ROCM=true`` in ``install.env``. MotionCor3, AreTomo, Relion's CUDA build, and the CUDA PyTorch steps remain NVIDIA-only; on an AMD-only machine those programs will not run.

.. _prerequisites:

The website needs Apptainer_ (formerly Singularity) and ``wget`` or ``curl``. In most cases you do not install these yourself: when either is missing, the installer asks ``Install Apptainer and wget now? [Y/n]``, and the default is yes. Those steps run as root. On a regular-account install you can install them only if your account can use ``sudo``; otherwise answer ``n`` and have an administrator install them by hand before you run ``./install``. A command-line install does not install anything unless you pass ``PYP_INSTALL_DEPS=true`` (:doc:`install-settings`).

.. _Apptainer: http://apptainer.org/

.. dropdown:: Installing Apptainer and wget by hand

   .. tab-set::
     :sync-group: install_web_os

     .. tab-item:: Debian-based Linux (including Ubuntu)
       :sync: debian

       Apptainer is not in the Debian or Ubuntu repositories. On Ubuntu, the Apptainer project publishes a signed package archive:

       .. code-block:: bash

         sudo apt-get install -y wget software-properties-common
         sudo add-apt-repository -y ppa:apptainer/ppa
         sudo apt-get update
         sudo apt-get install -y apptainer

       On Debian, download the package from the `Apptainer releases <https://github.com/apptainer/apptainer/releases>`_, compare its checksum with the one published there, and install it with ``sudo apt-get install -y ./apptainer_<version>_amd64.deb``. ``PYP_INSTALL_DEPS`` does not do this for you: the installer never downloads a package from a web page and installs it as root.

       Ubuntu 23.10 and later also need an AppArmor profile for Apptainer; the package from the archive above installs one. If Apptainer still fails with ``Permission denied``, see :doc:`/help/troubleshooting`.

     .. tab-item:: RedHat-based Linux (including CentOS and Rocky Linux)
       :sync: rhel

       Apptainer is in the EPEL_ repository. Enable it first, then install the packages:

       .. _EPEL: https://www.redhat.com/en/blog/whats-epel-and-how-do-i-use-it

       .. code-block:: bash

         sudo dnf install -y epel-release
         sudo dnf install -y apptainer wget

   On RedHat-based systems and on Ubuntu these are the same commands ``PYP_INSTALL_DEPS=true`` runs, in the same order. They are listed by ``./install --print-root-steps`` and skipped when Apptainer is already installed and a downloader is present. On other systems ``PYP_INSTALL_DEPS=true`` stops and says so. ``./install`` then runs ``apptainer --version``. A command that exists but cannot read ``/etc/apptainer/apptainer.conf`` stops the install. A root install also requires that directory to be searchable and that file to be readable by other accounts, because the account that runs nextPYP is not root.

How the installer checks downloads, what runs as root, and which account does what are described in the :doc:`security` page.


Choose your install
-------------------

Two choices, independent of each other:

* **Which account** — a regular user account, or an administrator account with ``sudo``.
* **Where jobs run** — a desktop workstation, or a SLURM compute cluster.

The tabs below (and later on this page) follow those choices. Pick the combination that matches how you will run nextPYP.

.. admonition:: Which account should I use?

   **Regular user account**: you are installing for yourself, on one computer, and you will start nextPYP from your own login. No ``sudo`` is needed once Apptainer is on the machine. If Apptainer is missing, your administrator installs it once — or, if you do have ``sudo``, the wizard can offer to install it for you. Having ``sudo`` does not mean you have to pick the administrator tab.

   **Administrator account**: several people will use this install, you want it to start at boot as a system service under its own :term:`service account`, or you want jobs to run as each person. Run the installer with ``sudo``.

.. admonition:: Where will jobs run?

   **Desktop workstation**: jobs run locally on the same machine as the website.

   **Compute cluster**: jobs are submitted to SLURM and run on compute nodes.


1. Make the folders
-------------------

.. tab-set::
   :sync-group: install_web_user

   .. tab-item:: I'm using a regular user account
      :sync: user

      Once Apptainer is installed, a regular-account install needs no ``sudo``.

      .. tab-set::
         :sync-group: install_profile

         .. tab-item:: Desktop workstation
            :sync: workstation

            **Find your data disk.** nextPYP stores its data in a *storage folder* that the wizard asks for. It should be on a disk with at least a terabyte free, in a folder you own. ``df -h`` lists the disks and free space; ``ls -ld /PATH/TO/YOUR/DISK`` shows who owns a folder. If the disk already has a folder that belongs to you, or your home folder is on a large disk, use that:

            .. code-block:: bash

               df -h
               mkdir -p /PATH/TO/YOUR/DISK/nextpyp

            A freshly mounted disk is usually owned by ``root``, and ``mkdir`` there fails with ``Permission denied``. In that case ask your administrator to create the folder and make it yours; these are the two commands they run:

            .. code-block:: bash

               sudo mkdir -p /PATH/TO/YOUR/DISK/nextpyp
               sudo chown "<your login>": /PATH/TO/YOUR/DISK/nextpyp

            Replace ``/PATH/TO/YOUR/DISK`` with the mount point ``df -h`` showed, for example ``/mnt/data``. Give that folder at the *Storage folder* question. Do not put data under ``/opt``, ``/srv``, ``/usr``, ``/var``, ``/etc``, or ``/tmp``: the installer and ``nextpyp config`` refuse system folders.

            **Make a folder for the program.** This folder holds the installer, the website container, and the database. A few hundred megabytes is enough. Your home folder works:

            .. code-block:: bash

               mkdir -p ~/nextPYP
               cd ~/nextPYP

            **Check that Apptainer is installed.** ``apptainer --version`` prints a version when it is. If it prints ``command not found``, ask your administrator to install it (the commands are under `Before you start`_). The installer cannot do this for you without ``sudo``.

         .. tab-item:: Compute cluster
            :sync: cluster

            A regular-account cluster install works, but everything runs as your login: the website, the SSH connection to the login node, ``sbatch``, and every job file. Jobs cannot run as other linked users. Your login also owns the shared programs folder. Port 8080 is not opened for you; compute nodes must still reach the website on it. The website runs as a systemd user service, so the machine must allow lingering and a long-running service.

            The four folders are the ones under :ref:`install-cluster-folders`, owned by your login instead of a service account. Create them before you run the installer. Make a folder for the program as well:

            .. code-block:: bash

               mkdir -p ~/nextPYP
               cd ~/nextPYP

            **Check that Apptainer is installed.** ``apptainer --version`` prints a version when it is. If it prints ``command not found``, ask your administrator to install it.

   .. tab-item:: I'm using an administrator account
      :sync: admin

      **Make the install folder.** The program files go on the web server's local disk, owned by ``root`` or your administrator account — never by the service account. A few hundred megabytes is enough. The installer's canonical location is ``/opt/nextpyp``, and the wizard offers it as the default:

      .. code-block:: bash

         sudo mkdir -p /opt/nextpyp
         cd /opt/nextpyp

      .. warning::

         Installing to a networked folder works, but it is slower because the website reads its files from that folder. Keep the install folder on the local filesystem.

      **Make the data folders.**

      .. tab-set::
         :sync-group: install_profile

         .. tab-item:: Desktop workstation
            :sync: workstation

            One storage folder, on a disk with at least a terabyte free, owned by ``root``. The installer creates ``local``, ``shared``, ``sharedExec``, and ``scratch`` under it.

            .. code-block:: bash

               sudo mkdir -p /PATH/TO/YOUR/DISK/nextpyp

         .. tab-item:: Compute cluster
            :sync: cluster

            Create the folders under :ref:`install-cluster-folders` before you run the installer. On a root-squashed export root cannot create or hand over folders. The installer then creates each folder as the account that should own it, which works when that account may write in the parent; when it cannot, it stops with ``Could not create <folder> for <account>`` and you ask your storage team to create that folder.

            The service account must already exist in your directory service (LDAP or similar) with the same UID on the web server, the login nodes, and the shared filesystem, and with a shell that can run commands over SSH. That account is an ordinary directory login, not a local ``nologin`` system user. The installer accepts it when the install profile is cluster. If the account is not found, the installer creates a local system account that the cluster does not know, so avoid that on a real cluster.


.. _install-cluster-folders:

Cluster folders
~~~~~~~~~~~~~~~

A cluster install separates the folders that a workstation install keeps under one storage folder. Create them before running the installer. The wizard asks for each one; the command line passes them as variables (see :doc:`install-settings`).

``PYP_SHARED_DATA`` (required)
    All data shared between the web server and the compute nodes, on the networked filesystem, mounted at the same path everywhere. Owned by the service account (or your login on a regular-account cluster install). It grows to tens or hundreds of terabytes. Example: ``/nfs/nextpyp/shared``.

``PYP_SHARED_EXEC`` (required)
    Executables and configuration shared with the compute nodes, including the compute container (tens of GiB). On the networked filesystem, owned by an administrator account or ``root`` (or your login on a regular-account cluster install), readable but not writable by the service account on an administrator install. Example: ``/nfs/nextpyp/sharedExec``.

``PYP_SCRATCH`` (required)
    Temporary space for jobs, on fast local disk **on each compute node**, at the same path on every node. Hundreds of gigabytes at a minimum. The installer does not create or check it on the nodes. When jobs run as linked users (:doc:`linked-users`), every user writes here, so use mode ``1777`` or a per-job path. Example: ``/scratch/nextpyp``.

``PYP_LOCAL`` (optional)
    The database and website logs, on fast local disk on the web server. Defaults to ``local`` under the install folder. Example: ``/nvme/nextpyp/local``.

``PYP_USER`` and ``PYP_GROUP``
    The service account and its group. On a cluster the account must be a directory account with the same UID on every machine. ``PYP_GROUP`` is needed when the account's primary group does not share its name.


2. Download the installer
-------------------------

``install`` is a readable shell script. Download it, inspect it if you like, then mark it executable:

.. tab-set::
   :sync-group: install_web_user

   .. tab-item:: I'm using a regular user account
      :sync: user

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

   .. tab-item:: I'm using an administrator account
      :sync: admin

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

``-O install`` / ``-o install`` always writes the file named ``install``, so a second download does not automatically create a copy named``install.1``.

.. note::

   To install a specific version, replace ``latest`` in the URL with the version number, for example ``https://nextpyp.app/files/pyp/0.7.0/install``.

3. Run it
---------

The install script downloads the website container (about 400 MiB) and sets everything up, then starts a background download of the compute container (tens of GiB; the installer prints its size). The website is usable before that download finishes. When Apptainer is missing, the installer installs it as a root step (only when using an administrator account).

.. tab-set::
   :sync-group: install_web_user

   .. tab-item:: I'm using a regular user account
      :sync: user

      To start the wizard, run:

      .. tab-set::
         :sync-group: install_profile

         .. tab-item:: Desktop workstation
            :sync: workstation

            .. code-block:: bash

               ./install

            On a machine that has ``sbatch`` on ``PATH``, force a workstation install:

            .. code-block:: bash

               PYP_PROFILE=workstation ./install --interactive

         .. tab-item:: Compute cluster
            :sync: cluster

            .. code-block:: bash

               PYP_PROFILE=cluster ./install --interactive

            ``--interactive`` is required: any ``PYP_*`` setting alone turns the questions off. This command works whether or not ``sbatch`` is on ``PATH``.

      Answer the questions in `What you'll be asked`_. With Apptainer already installed, nothing in the run needs ``sudo``. If Apptainer is missing, the first question is ``Install Apptainer and wget now? [Y/n]``: answer ``n`` unless you can use ``sudo``, and ask your administrator to install it.

      .. tip::

         A wrong answer is caught at the question and asked again. If ``./install`` stops later (a download fails, the website does not come up), fix the cause and run ``./install`` again: it continues from where it stopped. ``./install --interactive`` asks the questions again, with your earlier answers as the defaults.

   .. tab-item:: I'm using an administrator account
      :sync: admin

      Run the installer as ``sudo ./install`` — your everyday login first, then ``sudo``, then ``./install``, with nothing in between. ``sudo`` tells the installer which login ran it; that login becomes the administrator who owns the program files (``nextPYP.sif``, ``nextpyp``, and the containers) and who can later run ``nextpyp upgrade`` and the other administrator commands.

      If you are already logged in as ``root`` (no ``sudo``), the installer does not know which person should own those files and asks for an everyday login. You can also pass ``PYP_ADMIN=<login>`` or ``PYP_ALLOW_ROOT_OWNER=true``; see :doc:`install-settings`.

      Any ``PYP_*`` setting in front of ``./install`` turns the questions off. For the wizard, leave them out. For a fully scripted install, see :doc:`install-settings`.

      .. tab-set::
         :sync-group: install_profile

         .. tab-item:: Desktop workstation
            :sync: workstation

            .. code-block:: bash

               sudo ./install

            On a machine that has ``sbatch`` on ``PATH``, force a workstation install:

            .. code-block:: bash

               sudo PYP_PROFILE=workstation ./install --interactive

         .. tab-item:: Compute cluster
            :sync: cluster

            .. code-block:: bash

               sudo PYP_PROFILE=cluster ./install --interactive

            ``--interactive`` is required: any ``PYP_*`` setting alone turns the questions off. This command works whether or not ``sbatch`` is on ``PATH``. Setting ``PYP_SLURM_HOST``, ``PYP_SLURM_PATH``, or ``PYP_SLURM_LOCAL=true`` also forces a cluster install the same way.

      Answer the questions in `What you'll be asked`_. If ``./install`` stops with an error, fix the cause and run ``sudo ./install --interactive``.

.. _install-questions:

What you'll be asked
~~~~~~~~~~~~~~~~~~~~

Press Enter to accept the default shown in brackets. The wizard asks only the questions that apply to your choices: a cluster is detected when ``sbatch`` is on ``PATH`` (or when you set ``PYP_PROFILE=cluster``), and the service-account questions appear only under ``sudo``. The text in the first column is the prompt as it appears on the terminal.

.. list-table::
   :header-rows: 1
   :widths: 28 14 14 44

   * - Prompt
     - Default
     - Asked on
     - What to answer
   * - ``Install Apptainer and wget now? [Y/n]``
     - ``Y``
     - everyone, when missing
     - The install runs as root, so on a regular-account install it needs ``sudo``: keep ``Y`` if you can use ``sudo``, otherwise answer ``n`` and ask your administrator to install Apptainer first.
   * - ``Install directory``
     - ``/opt/nextpyp`` when you can write there, otherwise the current folder
     - everyone
     - Where the program files go. The folder you ran ``./install`` from is the usual answer. For ``Downloads``, ``/tmp`` or a temporary filesystem the installer asks ``Use it anyway? [y/N]``.
   * - ``Service account``
     - ``nextpyp``
     - administrator
     - The account that runs the website. The installer creates it when it does not exist. If the name is an existing login with a shell, the installer warns and asks ``Use <name> anyway? [y/N]``; on a cluster with a directory account, answer ``y``.
   * - ``Service group``
     - the account's group, or a group with the same name
     - administrator
     - Skipped when a group named after the account already exists. When the group does not exist, the installer asks ``Create the group <name>? [y/N]``.
   * - ``Storage folder``
     - the mount point of the largest filesystem with at least 1 TiB
     - workstation
     - Type the folder you created in step 1, not the bare mount point. ``/`` is refused. The installer prints a ``Local filesystems:`` list of the local disks with their sizes first, and suggests ``<mount point>/nextpyp`` on the largest one of at least 1 TiB.
   * - ``Shared data folder``
     - ``/opt/nextpyp/shared``
     - cluster
     - A folder on the shared filesystem, owned by the service account (or your login on a regular-account install). Do not accept the default on a real cluster: ``/opt/nextpyp`` is local to the web server.
   * - ``Shared programs folder``
     - ``/opt/nextpyp/sharedExec``
     - cluster
     - A folder on the shared filesystem. On an administrator install it is owned by an administrator and readable by the service account; on a regular-account install it is owned by your login.
   * - ``Local website folder``
     - ``/opt/nextpyp/local``
     - cluster
     - Fast local storage on the web server for the database.
   * - ``Scratch folder (must exist on every node)``
     - ``/scratch/nextpyp``
     - cluster
     - Node-local fast storage on every compute node. The installer does not create or check it on the nodes. The next prompt, ``Confirm that path exists on every compute node? [Y/n]``, defaults to ``Y``; answering ``n`` asks for the scratch folder again.
   * - ``Data folders, separated by colons (blank for none)``
     - blank
     - everyone
     - The folders that hold your microscope data, for example ``/mnt/data/raw:/mnt/data/projects``. You can add them later in step 5.
   * - ``Will people use nextPYP only from this computer? [Y/n]``
     - ``Y``
     - workstation
     - ``Y`` means the website listens on ``localhost`` and is reachable only from a browser on this machine. Answer ``n`` if you will open the website from another computer. ``n`` turns on login and asks ``Public domain name for HTTPS (blank for none)``; leave that blank on a private network. A cluster install does not ask: the compute nodes must reach the website, so it always listens on the network with login turned on.
   * - ``SLURM login host, or 'local' if this machine is the controller``
     - ``local``
     - cluster
     - ``local`` means ``sbatch`` runs on this machine. On a web server that submits through SSH, type the login node's hostname; the installer then asks ``Folder containing sbatch`` (default ``/usr/bin``). When a login host is set, the installer creates an SSH key for the service account if it has none, says so, and records the login host's key in ``known_hosts``. Set the GPU partition in the :doc:`SLURM template </reference/templates>`.
   * - ``URL the cluster will use``
     - ``http://<this hostname>:8080``
     - cluster
     - The address compute nodes use to call the website back. It must not be ``localhost``.
   * - ``Start nextPYP now and at boot? [Y/n]``
     - ``Y``
     - administrator
     - The systemd unit is installed either way. ``Y`` enables it and starts it. ``n`` leaves it installed, disabled, and stopped.
   * - ``Start nextPYP when you log in? [Y/n]``
     - ``Y``
     - regular account
     - Writes a systemd user unit and enables lingering, so the website is also started at boot.
   * - ``Proceed? [Y/n]``
     - ``Y``
     - everyone
     - Shown after the plan. ``n`` saves the answers and stops without installing.

Each answer is checked when you give it. A path that is not absolute, a system directory, a file where a folder is needed, a folder the service account could not reach: the installer says what is wrong with the value you typed and asks the same question again, keeping your earlier answers. Nothing on the machine is changed until you answer the last question.

The answers are saved in ``.np/answers`` in the install directory, as plain ``NAME=value`` lines that are read as data and never run. They are the defaults the next time, and a ``PYP_*`` setting you give on the command line always wins over a saved answer. If an install stops partway (a download fails, the website does not come up), run ``./install`` again: it continues from where it stopped, with the settings it was started with. Once the install has finished, ``./install`` prints ``nextPYP is already installed. Nothing to do.`` and exits; change settings with ``nextpyp config set`` instead (see :doc:`operate`). Replacing program files on an older install is on :doc:`install-settings`.

What a successful run looks like
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The lines that matter are the plan, then ``Website is answering.`` and ``Finished installing``. The compute container keeps downloading after the installer exits; ``nextpyp fetch-status`` shows that download (``./nextpyp fetch-status`` from the install folder on a regular-account install).

.. tip::

   The first ``systemctl start`` can take a couple of minutes while Apptainer loads the website container. The unit allows five minutes before it times out — that wait is normal, not a hang.

.. tab-set::
   :sync-group: install_profile

   .. tab-item:: Desktop workstation
      :sync: workstation

      .. code-block:: text

         This is a workstation install. Cluster questions are skipped.
         The installer will:
         - Install nextPYP in ...
         - Store data in ... (local, shared, and scratch under it)
         - Open the website at http://localhost:8080/
         - Listen on this computer only. Authentication: login
         ...
         Website is answering.
         Finished installing nextPYP ...

   .. tab-item:: Compute cluster
      :sync: cluster

      .. code-block:: text

         This machine has sbatch, so this is a cluster install. SLURM and shared folders follow.
         The installer will:
         - Shared data: ...
         - Shared programs: ...
         - Website files: ...
         - Scratch: ...
         - Submit jobs to SLURM on ...
         - Listen on the network. Authentication: login
         ...
         Creating an SSH key for ... so the website can reach ...: ...
         Add this public key to ...@... if that is another machine: ...
         Website is answering.
         Finished installing nextPYP ...

4. Open the website and create the administrator account
--------------------------------------------------------

The wizard uses ``login`` mode by default, so the first page you see asks you to create the administrator account.

* **At the machine** (or a remote desktop): open http://localhost:8080 in a browser.
* **Over SSH**: when the website listens only on this computer, forward the port for now:

  .. code-block:: bash

     ssh -L 8080:localhost:8080 <server>

  then open http://localhost:8080 on your laptop. Or :doc:`enable remote access <enable-remote-access>` once you are ready.
* **On the network** (cluster installs, and workstation installs that answered ``n``): open http://hostname:8080, where ``hostname`` is the network name of the server.

Fill out the form and click :bdg-primary:`Create Administrator`.

.. figure:: ../images/first_time_setup.webp

.. note::

   If you are logged into the server remotely over SSH and the website listens only on this computer, you will not be able to visit it in a browser just yet. Remote network access is off by default; use the SSH forward above, or head to :doc:`enable-remote-access` after the website is up.

A command-line install that did not set ``PYP_AUTH=login`` opens the website with no accounts; see :doc:`install-settings`.


5. Add your data folders
------------------------

nextPYP runs inside :term:`containers <container>`, which see only the folders they are given. Until you :term:`bind` your data folders, the website cannot see your microscope data, and the Projects page shows a banner saying no data folders are configured.

Add each folder with ``nextpyp config add``. The command checks the path, writes the ``pyp.binds`` setting, and tells you to restart.

.. tip::

   On a regular-account install the ``nextpyp`` command is not on ``PATH``; run it as ``./nextpyp`` from the install folder. On an administrator install it is in ``/usr/bin``; run it with ``sudo``.

.. tab-set::
  :sync-group: install_web_user

  .. tab-item:: I'm using a regular user account
    :sync: user

    .. code-block:: bash

       cd ~/nextPYP
       ./nextpyp config add pyp.binds /mnt/data/raw
       ./nextpyp config add pyp.binds /mnt/data/projects
       ./nextpyp restart

  .. tab-item:: I'm using an administrator account
    :sync: admin

    .. code-block:: bash

       sudo nextpyp config add pyp.binds /mnt/data/raw
       sudo nextpyp config add pyp.binds /mnt/data/projects
       sudo nextpyp restart

    The website and its jobs run as the :term:`service account`, so that account must be able to read the folders. A home folder on Ubuntu is mode ``750`` and is not readable by other accounts; keep data outside ``/home``, or open it with ``setfacl -m u:nextpyp:rx <folder>`` on each folder on the path.

Folders under ``/opt``, ``/usr``, ``/var``, ``/etc``, ``/srv``, ``/run``, and the other system directories are refused. ``nextpyp config get pyp.binds`` prints the list. ``nextpyp config remove pyp.binds /mnt/data/raw`` takes one folder back out. ``nextpyp configure`` asks for the data folders, remote access, and the authentication mode together; see :doc:`operate`.


Next steps
----------

.. tab-set::
   :sync-group: install_profile

   .. tab-item:: Desktop workstation
      :sync: workstation

      * :doc:`Enable remote access </start/enable-remote-access>` if other people (or you, from another computer) will open the website.
      * Add people on the :doc:`administration page</reference/admin>`. On an administrator install, you can also :doc:`run jobs as each OS user <linked-users>`.
      * :doc:`Operate </start/operate>` has the everyday commands: start, stop, restart, logs, and ``fetch-status``.
      * :doc:`Follow a tutorial </tutorials/index>` to process a first dataset.

   .. tab-item:: Compute cluster
      :sync: cluster

      * :doc:`Connect the SLURM cluster </start/attach-slurm>` to authorize the SSH key and run the test job. Do this before submitting any jobs.
      * Edit the :doc:`SLURM cluster templates </reference/templates>` so jobs get your site's partitions, accounts, and other ``#SBATCH`` options. The installer places ``templates/default.peb`` in the install directory and points ``slurm.templatesDir`` there; change that file, or add more ``.peb`` files, before submitting any jobs.
      * Add people on the :doc:`administration page</reference/admin>`. On an administrator install, you can also :doc:`run jobs as each OS user <linked-users>`.
      * :doc:`Operate </start/operate>` has the everyday commands: start, stop, restart, logs, and ``fetch-status``.
      * :doc:`Follow a tutorial </tutorials/index>` to process a first dataset.


If the website does not answer
------------------------------

.. tab-set::
  :sync-group: install_web_user

  .. tab-item:: I'm using a regular user account
    :sync: user

    Check the user service:

    .. code-block:: bash

      systemctl --user status nextpyp

    ``Active: active (running)`` means it is up. If you answered ``n`` to *Start nextPYP when you log in*, or the service is not running, start it from the install folder:

    .. code-block:: bash

      cd ~/nextPYP
      ./nextpyp start

    ``./nextpyp logs`` shows the website log, and ``journalctl --user -u nextpyp`` shows the service output.

  .. tab-item:: I'm using an administrator account
    :sync: admin

    Check the system service:

    .. code-block:: bash

      sudo systemctl status nextPYP

    ``Active: active (running)`` means it is up. ``sudo systemctl start nextPYP``, ``stop``, and ``restart`` control the service. ``sudo nextpyp logs`` shows the website log, and ``sudo journalctl -u nextPYP`` shows the service output.

Then test the website from the shell:

.. code-block:: bash

  wget http://localhost:8080 -O -

A working website answers ``HTTP request sent, awaiting response... 200 OK`` followed by a short HTML page whose title is ``nextPYP``. If you get ``Connection refused`` or an error page instead, see :doc:`troubleshooting</help/troubleshooting>`.


.. _install-glossary:

Words used on these pages
-------------------------

.. glossary::

   service account
      A separate Linux user that runs the website, so the website cannot touch your own files. Only an administrator install needs one. The default name is ``nextpyp``.

   Apptainer
      The program that runs nextPYP's software in portable seld-contained images called containers. The installer installs it when it is missing.

   container
      One file holding a program and everything it needs. nextPYP has two: the website container (``nextPYP.sif``, about 400 MiB) and the compute container (``pyp.sif``, tens of GiB).

   bind
      Telling a container which of your folders it may see. nextPYP cannot see your data until its folders are bound. The list of bound folders is the ``pyp.binds`` setting.

   systemd
      The service manager on Linux. It starts nextPYP at boot and restarts it if it stops. An administrator install uses a system unit named ``nextPYP``; a regular-account install uses a user unit named ``nextpyp``.

   config.toml
      The settings file. You normally change it with ``nextpyp config set``, not by hand.

   workstation and cluster
      A workstation install runs jobs on the same machine. A cluster install submits jobs to a SLURM scheduler and needs the shared folders described under :ref:`install-cluster-folders`. Force the cluster questions with ``PYP_PROFILE=cluster ./install --interactive`` (or by setting ``PYP_SLURM_HOST``, ``PYP_SLURM_PATH``, or ``PYP_SLURM_LOCAL=true`` the same way).
