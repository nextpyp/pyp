
======================
Attach a SLURM cluster
======================

A base install does all the computation on the machine that runs the website. These instructions connect the website to a SLURM_ cluster so jobs run there instead.

.. _SLURM: https://slurm.schedmd.com/overview.html

How the pieces fit
------------------

The website runs on one machine, the *web server*. It connects over SSH to a SLURM *login node* and runs ``sbatch``, ``squeue``, and ``scancel`` there. Jobs run on the *compute nodes*, read and write the shared filesystem, and call the website back over HTTP at ``web.webhost``.

The SSH connection to the login node is always made as the :term:`service account`. Without :doc:`linked users <enable-login>`, ``sbatch`` also runs as the service account and every job file is owned by it. With linked users, the service account uses a small helper on the login node to run ``sbatch`` as the person who owns the project.

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Host
     - What is there
   * - Web server
     - The website, ``config.toml``, the service account's SSH key. ``sbatch`` is not needed here.
   * - Login node(s)
     - ``sbatch`` on ``slurm.path``. The service account can log in with the web server's key. For linked users: the helper, the users group, and the sudoers drop-in from :doc:`/reference/hpc-request`. Every address behind ``slurm.host`` needs them.
   * - Compute nodes
     - The shared data and executables folders mounted at the same paths as on the web server, the scratch folder, and Apptainer. No helper.
   * - Shared filesystem
     - ``PYP_SHARED_DATA`` owned by the service account, ``PYP_SHARED_EXEC`` owned by an administrator, both at the same mount point on every machine above.

Step 1: Prerequisites
---------------------

* **A cluster install.** The web server was installed with the cluster folders, ``PYP_SHARED_DATA`` and ``PYP_SHARED_EXEC``, on the shared filesystem (:ref:`install-cluster-folders`). A workstation install keeps everything under one local storage folder that the compute nodes cannot see.

* **Shared filesystem.** The shared folders, the project folders, and the compute container must be mounted at the same path on the web server, the login nodes, and the compute nodes. ``/nfs/data`` on a compute node is ``/nfs/data`` on the web server.

* **Remote access enabled.** Compute nodes reach the website over the network, so the website must listen on the network: :doc:`enable-remote-access`. A website bound to ``localhost`` cannot receive job results.

* **The service account can reach the login node.** It must exist on the login node with the same UID as on the web server, have a shell that can run commands over SSH, and accept the web server's public key. Step 3 generates and installs that key.

Step 2: Configuration
---------------------

If you gave ``PYP_SLURM_HOST`` (or answered the SLURM questions) when you ran ``./install``, the installer already wrote the ``[slurm]`` section and ``web.webhost``, and the first part of this step is done. ``nextpyp config get slurm.host`` shows what is there. Otherwise set the values now. Run these as the administrator who installed nextPYP, with ``sudo`` on an administrator install.

Website address for the compute nodes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``web.webhost`` is the URL of the website *from a compute node*. With remote access on a private network it is ``http://`` plus the web server's hostname and ``:8080``. Behind the reverse proxy it is ``https://`` plus the domain, with no port.

.. code-block:: bash

   sudo nextpyp config set web.webhost http://nextpyp.internal.myorganization.org:8080

.. tip::

   ``web.host`` and ``web.webhost`` are different. ``web.host`` is the address the website binds to on the web server (``0.0.0.0`` for the network). ``web.webhost`` is the URL jobs use to connect back to it. If you changed the port with ``web.port``, use that port here.

.. _slurm-config:

SLURM settings
~~~~~~~~~~~~~~

.. code-block:: bash

   sudo nextpyp config set slurm.host slurm-login.myorganization.org
   sudo nextpyp config set slurm.path /usr/bin
   sudo nextpyp config set slurm.templatesDir /opt/nextpyp/templates
   sudo nextpyp restart

``slurm.host``
    The login node, as the web server reaches it. Omit it only when the web server itself runs ``sbatch`` (the installer's ``PYP_SLURM_LOCAL=true``). If ``slurm.host`` is a round-robin name, every address behind it needs the same files.

``slurm.path``
    The folder that contains ``sbatch`` on the login node. SSH is non-interactive, so the login node's shell startup files do not put ``sbatch`` on ``PATH``. ``/usr/bin`` is the default.

``slurm.templatesDir``
    The folder of :doc:`SLURM submission templates</reference/templates>`. ``./install`` places ``templates/default.peb`` in the install directory and the installer's ``[slurm]`` section points there; a package install has it at ``/usr/share/nextpyp/templates``. The folder should be readable, not writable, by the service account. An install that does not have the file can download it from ``https://nextpyp.app/files/pyp/<version>/default.peb``. Templates are how you add site-specific ``sbatch`` options.

Partitions
~~~~~~~~~~

.. code-block:: bash

   sudo nextpyp config set slurm.queues common
   sudo nextpyp config set slurm.gpuQueues gpu-a100:gpu-h100

``slurm.queues`` is the list of CPU partitions; the first entry is the partition a job uses when its block does not name one. Without it, ``sbatch`` is called with no ``-p`` and SLURM's default partition applies. ``slurm.gpuQueues`` does the same for GPU jobs: its first entry is used when a block does not name a GPU partition. Both take colon-separated lists on the command line and are stored as TOML arrays. The installer writes them from ``PYP_QUEUES`` and ``PYP_GPU_QUEUES``. Steering individual job types to a partition, and anything else per site such as accounts or QOS, is done in the :doc:`template</reference/templates>`.

More than one login node, a different SSH user or port, and the other ``[slurm]`` keys are in the :doc:`configuration reference </reference/config>`. ``nextpyp config set`` accepts the keys that ``nextpyp config show`` lists, including ``slurm.key``, ``slurm.port``, and ``slurm.userSwitch``; the rest, such as ``[[slurm.login]]``, are set with ``nextpyp config edit``.

``nextpyp restart`` checks the configuration first and leaves the website running if the check fails.

Step 3: SSH access
------------------

The website needs an SSH key for the service account that the login node accepts without a password.

**If the installer knew the login host** (``PYP_SLURM_HOST``), it already created ``~nextpyp/.ssh/id_ed25519`` for the service account, recorded the login node in ``known_hosts``, and wrote ``key = '/home/nextpyp/.ssh/id_ed25519'`` under ``[slurm]`` in ``config.toml``. Check with:

.. code-block:: bash

   sudo nextpyp config get slurm.key

**Otherwise create a key as the service account.** ``nextpyp`` is the default account name; the home directory is whatever ``getent passwd nextpyp`` shows.

.. code-block:: bash

   sudo -u nextpyp -H ssh-keygen -t ed25519 -N "" -f ~nextpyp/.ssh/id_ed25519

Either way, install the public key on the login node and test the connection. The key goes into the **service account's** ``authorized_keys`` on the login node, not into a file on the web server:

.. code-block:: bash

   sudo -u nextpyp -H ssh-copy-id -i ~nextpyp/.ssh/id_ed25519.pub nextpyp@slurm-login.myorganization.org
   sudo -u nextpyp -H ssh -o BatchMode=yes nextpyp@slurm-login.myorganization.org sbatch --version

The second command must print the SLURM version without asking for anything. If the service account's home is on the shared filesystem, ``ssh-copy-id`` is appending to the same file the web server already has, which is fine. On a cluster with a central login system or SSO, ask your IT staff how to install an SSH key for the account instead of ``ssh-copy-id``.

.. note::

   RSA, ECDSA, and Ed25519 keys all work with ``nextPYP``'s `SSH client <https://github.com/mwiede/jsch>`_. If the key is not ``~/.ssh/id_rsa``, set ``slurm.key`` to its path (``sudo nextpyp config set slurm.key /path/to/key``). ``slurm.user`` changes the account used on the login node; the default is the account that runs the website.

Step 4: Test the new configuration
----------------------------------

After ``nextpyp restart``, open the website, click your username in the upper right corner, and open the administration page (or change the URL to end in ``/#/admin``). On the *PYP* tab, click :bdg-primary:`PYP/WebRPC Ping`. That submits a short job to the cluster and waits for the result. A pong response means the configuration works.

If you see an error, a timeout, or no response, look in this order:

#. ``sudo nextpyp logs micromon`` on the web server: SSH errors appear here.
#. ``shared/log`` on the shared filesystem: the job's own output. A job that started but cannot reach the website logs the address it tried, which is ``web.webhost``.
#. ``sudo nextpyp doctor``: checks ``known_hosts``, the helper, and the GPU flags.

See :doc:`troubleshooting</help/troubleshooting>` for more.

GPUs on the compute nodes
~~~~~~~~~~~~~~~~~~~~~~~~~

On a machine with a GPU, ``nextpyp start`` passes ``--nv`` when ``nvidia-smi`` is on ``PATH``, ``/dev/nvidia0`` exists, or ``/proc/driver/nvidia`` exists. The installer records ``PYP_NV=true`` in ``install.env`` when it finds a GPU. ``PYP_NV=true`` (or ``on``) forces that flag. ``PYP_NV=false`` (or ``off``) leaves it off. It passes ``--rocm`` when ``rocm-smi`` is on ``PATH``, ``/dev/kfd`` exists, or an AMD ``/dev/dri/renderD*`` node exists, and records ``PYP_ROCM=true``. ``PYP_ROCM=true`` forces that flag. ``PYP_ROCM=false`` leaves it off. A cluster login node with no GPU device keeps today's ``--nv`` on GPU jobs until ``PYP_ROCM=true`` is set; with both set, GPU jobs receive both flags. ``nextpyp doctor --smoke`` also runs ``nvidia-smi`` inside the compute container, and on an AMD machine checks that ``/dev/kfd`` is visible. When the NVIDIA check fails it prints ``WARN: The compute container did not see the GPU.``

Next: run jobs as each user
---------------------------

Jobs now run on the cluster as the service account. To run them as the person who owns the project, with their quotas and file permissions, continue with :doc:`enable-login`. That page covers the helper and sudoers drop-in on the login nodes, which is the part to hand to the cluster administrators as :doc:`/reference/hpc-request`.

In short: a new install uses ``web.userSwitch = "sudo"``. The helper is ``/usr/libexec/nextpyp/user-processor``, owned by root with no setuid bit, and every invocation passes ``--expect-uid`` so a helper that did not switch users is refused. ``/etc/sudoers.d/nextpyp`` lets the service account run that one program as members of ``web.usersGroup``. Because nothing is setuid, a shared folder mounted ``nosuid`` does not matter. Every host behind ``slurm.host`` needs those files; compute nodes do not. An install that still has ``userSwitch = "setuid"`` keeps a helper copy per user under ``shared/user-processors``; there ``user-add`` stops with ``ERROR: /path/to/shared is mounted nosuid``, and ``nextpyp doctor`` says to run ``nextpyp migrate-user-switch``.

Getting help
------------

Getting ``nextPYP`` installed and working correctly can be tricky sometimes,
especially since everyone's needs are just a little different.
We've done our best to build an install process that's flexible enough to work in many different environments,
but sometimes things still might not work out perfectly.

If you have questions, need clarification on any of the installation options, or are just looking for a little
help getting through the installation, don't hesitate to reach out using one of the options listed in the :doc:`Getting help</help/known-issues>` section.
