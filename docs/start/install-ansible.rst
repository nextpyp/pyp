:orphan:

=======================
Installing with Ansible
=======================

.. note::

   This page is temporarily unpublished. The Ansible install path is not listed on Get started.

.. warning::

   The role is experimental. It runs the same ``./install --non-interactive`` described on :doc:`install-settings`, and has not been exercised against the rebuilt installer on a real host yet.

Use this when you already install your machines with Ansible and want nextPYP to fit into that workflow. The role is ``deploy/ansible/roles/nextpyp`` in the nextPYP repository, with two example playbooks, ``deploy/ansible/workstation.yml`` and ``deploy/ansible/cluster.yml``. Prerequisites are on :doc:`install`.

What the role does
------------------

Read this before you commit a playbook. Good news: the role is small, and the installer does most of the work.

* It creates ``nextpyp_install_dir``, reads the version recorded in ``installed.toml`` there, and, when none is recorded, downloads ``./install`` for ``nextpyp_version`` from ``nextpyp_www`` (or copies it from ``nextpyp_dist`` on an offline host) and runs ``./install --non-interactive`` in that directory.
* The installer does the rest: it installs Apptainer and wget when ``nextpyp_install_deps`` is ``"true"`` (EPEL on Red Hat, the Apptainer project's signed package archive on Ubuntu; on Debian, install Apptainer first, because the installer does not download a package and install it as root), creates the service account and the folders, writes ``config.toml``, installs the systemd units, and starts the service. There is no separate ``useradd`` or package task in the role.
* When ``installed.toml`` records a different version than ``nextpyp_version``, the role runs ``nextpyp upgrade <version> <nextpyp_upgrade_options>`` (default ``--drain --timeout 2h``; see :doc:`upgrade`). An empty ``nextpyp_upgrade_options`` leaves the installed version alone.
* After the install it compares ``web.auth`` and ``pyp.binds`` with ``nextpyp config get`` and sets them with ``nextpyp config set`` when they differ, then notifies ``nextpyp restart``. The folders are compared as a set, so a list that is already in place is not re-set. No other setting is reconciled on later runs; ``nextpyp_webhost``, ``nextpyp_slurm_host``, and the rest are read only by the first ``./install``. Change them later with ``nextpyp config set`` tasks of your own.
* It passes ``PYP_NONINTERACTIVE=1``, so the installer never asks. The role's defaults match the wizard's (``login``, ``background``, ``create``, ``install_deps``), so the command-line defaults note from :ref:`install-command-line` does not apply.

Variables
---------

Most playbooks only set a handful of these. The role variables are lowercase ``nextpyp_*`` names, not the ``PYP_*`` names. Each maps to one installer setting; an empty string leaves that setting unset so the installer's own default applies. Defaults are from ``defaults/main.yml``.

.. list-table::
   :header-rows: 1
   :widths: 26 20 18 36

   * - Variable
     - Default
     - Passed as
     - Notes
   * - ``nextpyp_version``
     - ``"0.7.4"``
     - download URL, ``nextpyp upgrade``
     - The release to install, and to upgrade to when ``installed.toml`` records another.
   * - ``nextpyp_www``
     - ``https://nextpyp.app/files/pyp``
     - download URL
     - ``./install`` is fetched from ``<www>/<version>/install``.
   * - ``nextpyp_dist``
     - ``""``
     - ``PYP_DIST``
     - Folder of release files on the host for an offline install (:doc:`install-offline`). ``./install`` is copied from there instead of downloaded.
   * - ``nextpyp_install_dir``
     - ``/opt/nextpyp``
     - ``chdir``
     - Created by the role.
   * - ``nextpyp_user``
     - ``nextpyp``
     - ``PYP_USER``
     - On a cluster, a directory account that already exists.
   * - ``nextpyp_group``
     - ``""``
     - ``PYP_GROUP``
     -
   * - ``nextpyp_admin``
     - ``""``
     - ``PYP_ADMIN``
     - The everyday login that owns the program files. Empty keeps the ``become`` user. A play that connects as ``root`` directly needs this or ``nextpyp_allow_root_owner: "true"``, or the installer stops before changing anything and exits with code 2.
   * - ``nextpyp_admin_group``
     - ``""``
     - ``PYP_ADMIN_GROUP``
     -
   * - ``nextpyp_allow_root_owner``
     - ``"false"``
     - ``PYP_ALLOW_ROOT_OWNER``
     -
   * - ``nextpyp_install_deps``
     - ``"true"``
     - ``PYP_INSTALL_DEPS``
     - The installer installs Apptainer and wget.
   * - ``nextpyp_create``
     - ``"true"``
     - ``PYP_CREATE``
     - A string, compared with ``== "true"``. A YAML boolean ``true`` does not match.
   * - ``nextpyp_storage``
     - ``/opt/nextpyp``
     - ``PYP_STORAGE``
     - One folder for the workstation layout. Set it to ``""`` and name the four cluster folders instead for a split layout.
   * - ``nextpyp_shared_data``, ``nextpyp_shared_exec``, ``nextpyp_local``, ``nextpyp_scratch``
     - ``""``
     - ``PYP_SHARED_DATA``, ``PYP_SHARED_EXEC``, ``PYP_LOCAL``, ``PYP_SCRATCH``
     - The cluster folders. ``cluster.yml`` shows the pattern.
   * - ``nextpyp_auth``
     - ``login``
     - ``PYP_AUTH``
     - Reconciled on later runs.
   * - ``nextpyp_profile``
     - ``workstation``
     - ``PYP_PROFILE``
     - The layout follows the folder variables. ``cluster`` also lets an ordinary login account be the service account, which a cluster needs.
   * - ``nextpyp_fetch``
     - ``background``
     - ``PYP_FETCH``
     -
   * - ``nextpyp_remote``
     - ``""``
     - ``PYP_REMOTE``
     - Empty means ``"true"`` when ``nextpyp_slurm_host`` is set (compute nodes must reach the website), otherwise this machine only. ``"true"`` listens on the network.
   * - ``nextpyp_binds``
     - ``""``
     - ``PYP_BINDS``
     - Colon-separated. Reconciled on later runs.
   * - ``nextpyp_webhost``
     - ``""``
     - ``PYP_WEBHOST``
     - For a cluster: the URL compute nodes use to reach the website. The installer defaults to ``http://<fqdn>:8080``.
   * - ``nextpyp_domain``
     - ``""``
     - ``PYP_DOMAIN``
     - A name installs the HTTPS proxy.
   * - ``nextpyp_trusted_proxies``
     - ``""``
     - ``PYP_TRUSTED_PROXIES``
     -
   * - ``nextpyp_slurm_host``
     - ``""``
     - ``PYP_SLURM_HOST``
     - The SLURM login node. Setting it writes ``[slurm]`` and creates the service account's SSH key.
   * - ``nextpyp_slurm_local``
     - ``""``
     - ``PYP_SLURM_LOCAL``
     - ``"true"`` when the web server runs ``sbatch`` itself.
   * - ``nextpyp_slurm_path``
     - ``""``
     - ``PYP_SLURM_PATH``
     - Folder that contains ``sbatch`` on the login node.
   * - ``nextpyp_upgrade_options``
     - ``"--drain --timeout 2h"``
     - ``nextpyp upgrade``
     - Options for the upgrade task. Empty disables it.

.. note::

   Not exposed by the role: ``PYP_USER_SWITCH``, ``PYP_USERS_GROUP``, ``PYP_STORAGE_OK``, ``PYP_HERE_OK``, ``PYP_MIRROR``. Set them in the task's ``environment`` in a copy of the role if you need them.

A cluster web server
--------------------

The shipped ``cluster.yml`` is a web server that submits to a separate login node and keeps the shared folders on a parallel filesystem:

.. code-block:: yaml

   - role: nextpyp
     vars:
       nextpyp_profile: cluster
       nextpyp_storage: ""
       nextpyp_shared_data: /nfs/nextpyp/shared
       nextpyp_shared_exec: /nfs/nextpyp/sharedExec
       nextpyp_local: /var/lib/nextpyp/local
       nextpyp_scratch: /scratch/nextpyp
       nextpyp_slurm_host: login.cluster.example.edu
       nextpyp_slurm_path: /usr/bin
       nextpyp_webhost: http://nextpyp.cluster.example.edu:8080
       nextpyp_auth: login
       nextpyp_remote: "true"

The service account must already exist in the directory with the same UID on the web server, the login nodes, and the shared filesystem, so create it before you run the play. Name CPU and GPU partitions in the :doc:`SLURM template </reference/templates>` after the install. Settings the role does not reconcile are changed later with ``nextpyp config set``. Every key ``nextpyp config set`` accepts is listed by ``nextpyp config show``. Keys that are not in that list, such as ``[[slurm.login]]``, need ``nextpyp config edit``.

Checking a play
---------------

.. code-block:: shell

   ansible-playbook --check deploy/ansible/workstation.yml
   ansible-playbook --check deploy/ansible/cluster.yml

It's a good habit to dry-run a play before applying it. The probe tasks (``recorded version``, ``current authentication``, ``current data folders``) run in ``--check`` mode too, so a host that is already converged reports no change. On a host that has never been installed, ``--check`` stops at the download, because the install directory was not created.

When the playbook finishes, continue with steps 4 and 5 on :doc:`install` using the administrator tab. For a cluster, continue with :doc:`attach-slurm`: the SSH key the installer made for the service account still has to be authorized on the login node, and the login-node helper installed there.
