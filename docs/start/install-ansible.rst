=======================
Installing with Ansible
=======================

Use this when you already install machines with Ansible. The role is ``deploy/ansible/roles/nextpyp`` in the nextPYP repository, with two example playbooks, ``deploy/ansible/workstation.yml`` and ``deploy/ansible/cluster.yml``. Prerequisites are on :doc:`install-web`.

What the role does
------------------

Read this before you commit a playbook. The role is small, and the installer does most of the work.

* It runs ``dnf install -y epel-release apptainer wget`` on Red Hat systems and ``apt-get install -y apptainer wget`` on Debian systems. On Debian and Ubuntu that command fails, because Apptainer is not in those repositories; install Apptainer in your own pre-task, or set ``PYP_INSTALL_DEPS=true`` for the installer in a modified role (see below).
* It creates the service account with ``useradd --system --user-group``, guarded by ``creates: /var/lib/nextpyp``. ``useradd`` does not create that path, so on a second run the task fails with ``user 'nextpyp' already exists``. Use ``ansible.builtin.user`` in your own pre-task and set ``nextpyp_create: "false"``.
* It creates ``nextpyp_storage`` and runs ``./install --non-interactive`` **in** ``nextpyp_install_dir``. It does not download ``./install`` or copy it from ``nextpyp_dist``; the file must already be there. A ``copy`` or ``get_url`` pre-task is the usual fix.
* The installer runs only when ``installed.toml`` in the install directory does not already record ``nextpyp_version``. It does not run ``nextpyp upgrade``; a version bump re-runs ``./install``, which exits with ``nextPYP is already installed. Nothing to do.`` Upgrade with ``nextpyp upgrade <version>`` (:doc:`upgrade`) in a task of your own.
* After the install it compares ``web.auth`` and ``pyp.binds`` with ``nextpyp config get`` and sets them with ``nextpyp config set`` when they differ, then notifies ``nextpyp restart``. No other setting is reconciled on later runs; ``nextpyp_webhost``, ``nextpyp_slurm_host``, and the rest are read only by the first ``./install``. The ``pyp.binds`` comparison is a substring test against the TOML array, so a colon-separated list of two or more folders is re-set, and the service restarted, on every run.
* It passes ``PYP_NONINTERACTIVE=1``, so the installer never asks. The command-line defaults from :ref:`install-command-line` apply: with ``nextpyp_fetch`` left at ``background`` and ``nextpyp_auth`` at ``login`` the role covers two of them, but it does not pass ``PYP_INSTALL_DEPS`` or the cluster folders.

Variables
---------

The role variables are lowercase ``nextpyp_*`` names, not the ``PYP_*`` names. Defaults are from ``defaults/main.yml``.

.. list-table::
   :header-rows: 1
   :widths: 26 20 18 36

   * - Variable
     - Default
     - Passed as
     - Notes
   * - ``nextpyp_version``
     - ``"0.7.4"``
     - version guard only
     - Compared with ``installed.toml``. Not passed to the installer.
   * - ``nextpyp_install_dir``
     - ``/opt/nextpyp``
     - ``chdir``
     - Must already contain ``install``.
   * - ``nextpyp_user``
     - ``nextpyp``
     - ``PYP_USER``
     - On a cluster, a directory account that already exists.
   * - ``nextpyp_create``
     - ``"true"``
     - ``PYP_CREATE``
     - A string, compared with ``== "true"``. A YAML boolean ``true`` does not match.
   * - ``nextpyp_storage``
     - ``/opt/nextpyp``
     - ``PYP_STORAGE``
     - Always passed. ``PYP_STORAGE`` puts every folder under one path and overrides the cluster folders, so the shipped role cannot produce a split cluster layout (see below).
   * - ``nextpyp_auth``
     - ``login``
     - ``PYP_AUTH``
     - Reconciled on later runs.
   * - ``nextpyp_profile``
     - ``workstation``
     - ``PYP_PROFILE``
     - Ignored by a non-interactive install. The layout follows the folder variables.
   * - ``nextpyp_fetch``
     - ``background``
     - ``PYP_FETCH``
     -
   * - ``nextpyp_remote``
     - ``"false"``
     - ``PYP_REMOTE``
     - ``"true"`` listens on the network.
   * - ``nextpyp_binds``
     - ``""``
     - ``PYP_BINDS``
     - Colon-separated. Reconciled on later runs.
   * - ``nextpyp_webhost``
     - ``""``
     - ``PYP_WEBHOST``
     - Required for a cluster: the URL compute nodes use to reach the website.
   * - ``nextpyp_domain``
     - ``""``
     - ``PYP_DOMAIN``
     - A name installs the HTTPS proxy.
   * - ``nextpyp_slurm_host``
     - ``""``
     - ``PYP_SLURM_HOST``
     - The SLURM login node. Setting it writes ``[slurm]``.
   * - ``nextpyp_slurm_local``
     - ``""``
     - ``PYP_SLURM_LOCAL``
     - ``"true"`` when the web server runs ``sbatch`` itself. ``cluster.yml`` sets this.
   * - ``nextpyp_slurm_path``
     - ``""``
     - ``PYP_SLURM_PATH``
     - Folder that contains ``sbatch`` on the login node.
   * - ``nextpyp_dist``
     - ``""``
     - ``PYP_DIST``
     - Folder of release files for an offline host. The installer then records ``version = "testing"``, so the version guard re-runs the installer on every play.

Not exposed by the role: ``PYP_INSTALL_DEPS``, ``PYP_GROUP``, ``PYP_LOCAL``, ``PYP_SHARED_DATA``, ``PYP_SHARED_EXEC``, ``PYP_SCRATCH``, ``PYP_QUEUES``, ``PYP_GPU_QUEUES``, ``PYP_ADMIN``, ``PYP_ADMIN_GROUP``, ``PYP_ALLOW_ROOT_OWNER``, ``PYP_USER_SWITCH``, ``PYP_USERS_GROUP``, ``PYP_STORAGE_OK``, ``PYP_HERE_OK``. A play that connects as ``root`` directly (no ``SUDO_USER``) needs ``PYP_ADMIN`` or ``PYP_ALLOW_ROOT_OWNER=true``, or the installer exits with code 8.

A cluster web server
--------------------

The shipped ``cluster.yml`` is a machine that runs ``sbatch`` locally and keeps every folder under ``nextpyp_storage``. For a web server that submits to a separate login node and needs the shared folders on a parallel filesystem, the shipped role is not enough: it always sets ``PYP_STORAGE`` and never passes ``PYP_SHARED_DATA``, ``PYP_SHARED_EXEC``, ``PYP_LOCAL``, or ``PYP_SCRATCH``. Until the role grows those variables, run the installer from a task of your own with the environment from the cluster example in :ref:`install-command-line`, and set the remaining keys with ``nextpyp config set`` tasks:

.. code-block:: yaml

   - name: cluster settings
     ansible.builtin.command: nextpyp config set {{ item.key }} {{ item.value | quote }}
     loop:
       - { key: web.webhost,      value: "http://nextpyp-web.example.org:8080" }
       - { key: slurm.host,       value: "slurm-login.example.org" }
       - { key: slurm.path,       value: "/usr/bin" }
       - { key: slurm.queues,     value: "common" }
       - { key: slurm.gpuQueues,  value: "gpu-a100:gpu-h100" }
     notify: restart nextPYP

Every key ``nextpyp config set`` accepts is listed by ``nextpyp config show``. Keys that are not in that list, such as ``slurm.key`` and ``[[slurm.login]]``, need ``nextpyp config edit``.

Checking a play
---------------

.. code-block:: shell

   ansible-playbook --check deploy/ansible/workstation.yml
   ansible-playbook --check deploy/ansible/cluster.yml

The three probe tasks (``recorded version``, ``current authentication``, ``current data folders``) do not set ``check_mode: false``, so in ``--check`` mode their output is empty and the play reports that it would run the installer and restart the service on a host that is already converged.

When the playbook finishes, :doc:`verify the install <verify>` using the administrator tab. For a cluster, continue with :doc:`attach-slurm`: the SSH key the installer made for the service account still has to be authorized on the login node, and the login-node helper installed there.
