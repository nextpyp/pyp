.. _troubleshooting:

===============
Troubleshooting
===============

Hopefully the services will start up perfectly and you can start using ``nextPYP`` right away.
If not, there are a few useful places to look for debugging information.

Messages from the installer
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``./install`` stops with one of these when something is missing. Each message says what to do; the notes below add the why.

``Apptainer is not installed.``
    A command-line install (any ``PYP_*`` setting on the command line) does not install Apptainer. Add ``PYP_INSTALL_DEPS=true``, or install it by hand as shown on :doc:`/start/install`.

``The storage folder is owned by root, but it should be owned your account``
    A regular-account install needs the storage folder to be owned by you. ``sudo chown "$USER": <folder>``, then ``./install --interactive``.

``Storage folder given by PYP_STORAGE not found``
    The folder does not exist and ``PYP_CREATE`` was not ``true``. Create the folder, or re-run with ``PYP_CREATE=true``.

``Could not create /path/to/storage.``
    ``PYP_CREATE=true`` was already set, and ``mkdir`` failed. The next line is the reason from ``mkdir``, usually permission denied. Create that folder as an account that can, give it to the installing account, then run ``./install`` again.

``/opt/nextpyp/data is not allowed as a data folder.``
    Data folders are extra microscopy directories opened inside the container. A path under ``/opt``, ``/usr``, ``/tmp``, or another system directory is refused, and ``config.toml`` is not written. Leave the question blank, or name the folder that holds the data.

``nextpyp cannot enter /home/you.``
    The storage folder is inside a directory the service account cannot search. A home directory is often mode ``750`` or ``700``, so only you can enter it. ``local``, ``shared``, and ``scratch`` are created by the service account, and ``mkdir`` then names that private directory instead of the folder it was asked to create. Choose a storage folder the account can enter, such as the install directory, or give the account search permission on the directory the message names.

``Using the answers saved in .wizard.env``
    A previous run saved its answers. ``./install --interactive`` asks again with those answers as the defaults. Delete ``.wizard.env`` to start from scratch.

``nextPYP is already installed. Nothing to do.``
    ``installed.toml`` exists, so the install finished. Change settings with ``nextpyp config set`` and upgrade with ``nextpyp upgrade``. ``./install --replace`` replaces the program files but keeps ``config.toml``. ``--force`` does the same.

``This folder already has an older nextPYP installation.``
    The folder has program files such as ``nextPYP.sif`` and no ``installed.toml``, so ``nextpyp upgrade`` cannot take over. ``./install`` stops instead of leaving those files in place. Run ``./install --replace``. The existing ``config.toml`` is kept. ``--force`` does the same. The replaced files are kept in ``.previous/<process id>/``. Put them back with ``nextpyp rollback --accept-migrated-db``. That keeps the current database. An older replace that left ``name.previous-<process id>`` beside the live file is restored by the same command.

``This install is running as root, and no everyday login was named.``
    You ran ``./install`` as root directly rather than through ``sudo``. Add ``PYP_ADMIN=<your login>``, or ``PYP_ALLOW_ROOT_OWNER=true`` to keep root ownership.

``Another install is running``
    A second ``./install`` found the lock of the first. Wait for it, or remove the stale lock the message names if that process is gone.

``This machine is aarch64.``
    The containers are built for ``x86_64`` only.

Console output
~~~~~~~~~~~~~~

Console output for ``systemd`` services is saved in the systemd journal. On an administrator install the unit is the system unit ``nextPYP``; on a regular-account install it is the user unit ``nextpyp``:

.. code-block:: bash

  sudo journalctl -u nextPYP          # administrator install
  journalctl --user -u nextpyp        # regular-account install

``nextpyp logs`` (``./nextpyp logs`` from the install folder on a regular-account install) prints the website log without needing to know which unit is in use.

.. note::

  ``journalctl`` shows the oldest part of the logs by default, but if you want to see newest part where recent
  errors are most likely to appear, navigate to the end of the log using the page-down or end keys.


Log files
~~~~~~~~~

The various stages of service startup are written to log files in the ``local/logs`` sub-folder of your installation folder, eg ``/nfs/data/apps/nextPYP/local/logs``.

* ``init.log``
    This log records the output of the application server apptainer container startup.
    It's the first process to run inside of the application server container and this log file should
    appear before any others.
    Errors here indicate that the apptainer container could not start successfully.

* ``superd``
    This log records the output of ``supervisord``, the init system inside of the application server container.
    It runs after ``init.log`` and starts up the database and HTTP server procceses inside of the container.
    Errors here indicate that the database and HTTP servers may have failed to start.

* ``mongod.log``
    This log records the output of the database, MongoDB. Errors here indicate that the database may be unable
    to operate successfully due to errors with the environment.

* ``hostprocessor``
    This log records the output of the ``hostprocessor`` process, a small shell script to help the application
    server launch processes outside of the apptainer container on the host OS. The ``hostprocessor`` is
    used by the application server to run compute jobs when no SLURM cluster is attached.

* ``micromon``
    This log records the output of the HTTP server and the application itself. Every time the application is
    started, it will print useful diagnostic information to the log. This information can help verify
    that configuration values are being applied correctly. Errors here can indicate that the HTTP server
    and application failed to start, and that certain requests to the application resulted in server-side errors.

    This log file is typically the last one to appear in the startup sequence. Its absence usually indicates
    that some earlier error (hopefully in one of the above logs) prevented the startup sequence from reaching
    this stage.


Frequently Asked Questions
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. admonition:: How do I fix the "Could not write info to setgroups: Permission denied" error when trying to start nextPYP?
  :collapsible:

  The full error reads:

   | ERROR  : Could not write info to setgroups: Permission denied
   | ERROR  : Error while waiting event for user namespace mappings: no event received

  This error is usually caused by an incomplete installation of `apptainer`_, the container runtime used by nextPYP.
  On some systems, apptainer needs to be granted additional permissions with kernel security modules, like `AppArmor`_.

  .. _apptainer: https://apptainer.org/
  .. _AppArmor: https://apparmor.net/

  To check if AppArmor is running on your system, run:

  .. code-block:: bash

    sudo systemctl status apparmor

  If the above command indicates no apparmor service is running (or even installed), then some security module
  other than AppArmor may be interfering with apptainer, but we don't know how fix this issue in that case.
  If the above command does indicate an active AppArmor service,
  then you can grant the necessary permissions to apptainer by creating an AppArmor profile.

  Create a file at ``/etc/apparmor.d/apptainer`` with the following content:

   | # Permit unprivileged user namespace creation for apptainer starter
   | abi <abi/4.0>,
   | include <tunables/global>
   | profile apptainer /usr/libexec/apptainer/bin/starter{,-suid}
   | flags=(unconfined) {
   |   userns,
   |   # Site-specific additions and overrides. See local/README for details.
   |   include if exists <local/apptainer>
   | }

  Double-check that the ``/usr/libexec/apptainer/bin/starter`` path above refers to your actual
  apptainer executable:

  .. code-block:: bash

    ls -al "/usr/libexec/apptainer/bin/starter"

  If the executable file does exist at that location, then the above AppArmor profile should work on your system.
  If no executable file exists at that location, then you'll have to try to find the correct location.
  Try a search command like:

  .. code-block:: bash

    find /usr -wholename "*/apptainer/bin/starter"

  Once you've found the correct location of the apptainer executable file, edit the path above in the AppArmor profile.

  Finally, to apply the new AppArmor profile, ask the AppArmor service to reload its configuration with:

  .. code-block:: bash

    sudo systemctl reload apparmor

  You should now be able to start your nextPYP service without encountering the original error.

  If you want to lean more, you can also `read the original apptainer docs`_ about how apptainer interacts with AppArmor.

  .. _read the original apptainer docs: https://github.com/apptainer/apptainer/blob/main/INSTALL.md#apparmor-profile-ubuntu-2310


Messages from the installer
~~~~~~~~~~~~~~~~~~~~~~~~~~~

These are the lines the installer and ``nextpyp doctor`` print. Search for the first line.

.. admonition:: ERROR: alice cannot open /data/shared.
  :collapsible:

  The full message continues: "A parent directory does not allow this account to search it, or the folder is missing." Then: "Give alice search permission on each parent. To start anyway, re-run with PYP_SKIP_PERMS_CHECK=true." The account name and the path are the ones from your install. ``nextpyp doctor`` then prints ``path:`` and a ``namei -l`` walk of that folder.

  The check is whether that account can open the folder, including every parent directory. A mode bit on the folder itself can look fine while a parent of ``700`` still blocks the service account. Give the service account search permission on each parent, or put the shared folder somewhere that account can already open. ``PYP_SKIP_PERMS_CHECK=true`` skips the check.

  ``nextpyp user-add`` refuses with the same line when the new user cannot open the shared data folder. A warning of the form ``bob cannot open /data/shared. Jobs for that user may fail.`` means an existing user-processor account is in that position. The upgrade still finishes.

.. admonition:: ERROR: This host already has nextPYP at /opt/nextpyp.
  :collapsible:

  The installer found ``/opt/nextpyp`` pointing at a different directory from the one where ``./install`` is running. A second run would rewrite the systemd unit for the install that is already there.

  Change to that directory and run ``nextpyp upgrade``. To keep a second copy on the same machine, set ``PYP_NEW_INSTALL=true``.

.. admonition:: Removed stale socket /path/local/sock/host-processor-999999
  :collapsible:

  ``nextpyp start`` deletes ``host-processor-*`` and ``user-processor-*`` sockets in ``local/sock`` whose process is no longer running, and prints this line for each one. A live process is left alone. The start then continues.

.. admonition:: WARN: The compute container did not see the GPU.
  :collapsible:

  ``nextpyp doctor --smoke`` runs ``nvidia-smi`` inside the compute container when this machine has an NVIDIA GPU (``nvidia-smi`` on ``PATH``, ``/dev/nvidia0``, or ``/proc/driver/nvidia``). This warning means that command failed. On an AMD machine the same smoke test runs the container with ``--rocm`` and checks ``/dev/kfd``. When that device is missing it prints ``WARN: The compute container did not see the AMD GPU.`` The website container and the compute container are reported separately: ``The website container did not run.`` and ``The compute container did not run.`` The AppArmor section above is the usual cause when no container starts. The smoke test then names one cause: a missing AppArmor profile, SELinux Enforcing, or a missing setuid starter. A GPU warning with the other two succeeding means the container started and did not see the device. When ``nvidia-smi`` succeeds, the smoke test prints ``GPU driver:`` and ``CUDA:``. When it fails, it says the driver inside the container must match the host driver. When the AMD check succeeds it prints ``AMD GPU: /dev/kfd is visible.`` ``PYP_NV=false`` skips the NVIDIA flag. ``PYP_NV=true`` forces it on. ``PYP_ROCM=false`` skips the AMD flag. ``PYP_ROCM=true`` forces it on. Put either line in ``install.env`` in the installation folder so the service picks it up; from your own shell, set it in the environment of the command.

.. admonition:: WARN: This machine has a GPU, but the website counted 0 GPUs.
  :collapsible:

  Standalone installs only. ``nextpyp doctor`` found a GPU on this machine, but the last ``available gpus:`` line the website wrote to ``local/logs/micromon`` says ``0``. Jobs that ask for a GPU will sit at ``The job is waiting for more resources to become available`` and never start; a new job that asks for one is now refused at submit time with ``This job asks for 1 GPU, but this standalone instance has 0``. The usual cause is a website container started without Apptainer's ``--nv`` flag, or without ``--rocm`` on an AMD machine. Add ``PYP_NV=true`` to ``install.env`` in the installation folder and run ``nextpyp restart``. On an AMD machine the same line is ``PYP_ROCM=true``. If the count stays at zero, set ``availableGpus`` under ``[standalone]`` in ``config.toml``; doctor then reports ``standalone GPUs: 0 (set by [standalone] availableGpus)`` and does not warn. The installer writes ``PYP_NV=true`` or ``PYP_ROCM=true`` itself when it finds that GPU, so a fresh install is normally not affected. See :ref:`the GPU entry in the computing reference<numgpus>`.

.. admonition:: WARN: The website answers on 10.1.2.5, which is outside the trusted list.
  :collapsible:

  Reverse-proxy login trusts the user header only from ``127.0.0.1`` and ``::1`` until ``web.trustedProxies`` names the proxy. Doctor prints this when the website answers on a host that is not in that list. A user header from that address is ignored. Set ``web.trustedProxies`` to the proxy address, or bind the website to ``127.0.0.1``. See :doc:`/start/enable-remote-access`.

.. admonition:: Not authenticated, access denied
  :collapsible:

  A config written before ``web.trustedProxies`` existed has no such entry. With ``web.auth`` set to ``reverse-proxy``, the website then trusts the user header only from ``127.0.0.1`` and ``::1``. A login from any other proxy is refused with ``Not authenticated, access denied``. ``./install`` prints this when it keeps that config, and the closing summary has a ``trustedProxies: missing`` line. Add the proxy address to ``web.trustedProxies`` in ``config.toml`` and restart nextPYP. See :doc:`/start/enable-remote-access`.

.. admonition:: WARN: /data/shared is mounted nosuid
  :collapsible:

  On a setuid install the full warning says setuid user-processors will not switch users. ``user-add`` stops with ``ERROR: /data/shared is mounted nosuid``. A sudo install does not use that bit. If sudo itself fails, the message names the cause. ``sudo: a terminal is required`` means ``requiretty`` is set; the drop-in must contain ``!requiretty``. ``The service account cannot run /usr/libexec/nextpyp/user-processor through sudo`` means the drop-in is missing. ``the user is not allowed to run the helper`` means the account is not in ``usersGroup``. A line containing ``pam_access`` or ``pam_limits`` is a PAM denial, not a missing group. ``sock/`` must be setgid and owned by the service group, or the website cannot connect to a daemon started by sudo. Diagnose with ``sudo -n -u nextpyp sudo -n -l -u alice /usr/libexec/nextpyp/user-processor`` and ``sudo -n -u alice /usr/libexec/nextpyp/user-processor --expect-uid UID check``.

.. admonition:: WARN: SELinux is Enforcing and restorecon is not installed.
  :collapsible:

  After copying ``nextpyp`` into ``/usr/bin``, the installer runs ``restorecon -v`` when ``getenforce`` reports ``Enforcing``. Without that label, systemd can fail the service with ``203/EXEC``. This warning means SELinux is enforcing and ``restorecon`` is not installed. Install ``policycoreutils`` and run ``restorecon -v /usr/bin/nextpyp`` and ``restorecon -v /usr/bin/nextpyp-host-processor``. Permissive and Disabled systems skip the relabel.

.. admonition:: start request repeated too quickly
  :collapsible:

  The ``nextPYP`` unit allows 3 starts in 60 seconds (``StartLimitIntervalSec=60``, ``StartLimitBurst=3``). After that, systemd stops trying and prints ``start request repeated too quickly``. Run ``nextpyp logs`` as root. That lists ``local/logs`` and prints the last 20 journal lines. A failed install start says ``nextPYP did not start`` and ``Run: nextpyp logs``.

.. admonition:: web.webhost is http://127.0.0.1:8080, but SLURM is configured.
  :collapsible:

  ``nextpyp doctor`` prints this when ``[slurm]`` is set and ``web.webhost`` is a loopback URL. A compute node cannot open that address on the web server. Set ``web.webhost`` to the URL the compute nodes use. ``nextpyp doctor --path /data/project`` reports which ``pyp.binds`` entry covers a folder and whether the compute container can read and write it. ``bind: none`` means the container cannot see that path.

.. admonition:: example.lab does not resolve.
  :collapsible:

  ``PYP_DOMAIN`` is the name Caddy uses for a public certificate. ``./install`` and ``nextpyp doctor`` warn ``example.lab does not resolve.`` or ``example.lab resolves to a private address.`` when that name has no public address. Caddy cannot obtain a certificate in either case. Use ``PYP_REMOTE=true`` and port 8080 instead of ``PYP_DOMAIN``.

.. admonition:: pyp.sif is a regular file. Do not replace it with wget -O.
  :collapsible:

  ``pyp.sif`` should be a symlink to ``pyp-<version>.sif``. ``wget -O containers/pyp.sif`` follows the symlink and truncates the versioned file while jobs still have it open. The versioned file is mode ``0444``. An account that can write the shared executables directory can still do that. Stop the download and run ``nextpyp upgrade`` so ``pyp.sif`` is a symlink again. If the size is still changing, doctor also says ``An old wget -O truncates the live container while jobs are using it.``

.. admonition:: Could not write in /data/containers. A disk quota is a likely cause.
  :collapsible:

  The upgrade writes a small probe file before copying the container or the database. ``df`` can still show free space when the account is over its quota. The same sentence is used when a download or a database snapshot cannot write. ``quota -s`` or ``lfs quota`` is printed when that command shows a use marked over the limit, such as ``26G*``. Raise the quota, or delete files charged to this account, and run the same command again.

.. admonition:: /data/containers is not responding (hung mount?)
  :collapsible:

  A check of free space, a directory, a file size, or the database snapshot stopped after 10 seconds. The path is named in the warning. This usually means the filesystem is not answering, for example a hung network mount. Unmount it or wait until it answers, then run the same command again.

.. admonition:: This machine's clock differs from the release server
  :collapsible:

  Before the download, the upgrade reads the ``Date`` header on ``SHA256SUMS``. This warning means the machine is more than five minutes away from that time. A certificate error then says ``This machine's clock makes the certificate look invalid.`` Set the clock and run the same command again. A certificate rejected for a missing CA still says ``update-ca-trust`` or ``ca-certificates``, and does not mention the clock.
