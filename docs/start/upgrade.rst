=======
Upgrade
=======

Use ``nextpyp upgrade`` to move a running install to a new version. Upgrades are staged, checked, and only then swapped in.

.. warning::

   Do **not** run ``./install`` again to upgrade. After ``installed.toml`` exists it stops with ``nextPYP is already installed. Nothing to do.`` and names ``nextpyp upgrade``. That is on purpose: it keeps the install script from overwriting a live container.

How to check downloads and signatures is on :doc:`security`. Database copies are on :doc:`backup-restore`.

.. tip::

   If you want a safety net before a big jump, make a database copy first with ``nextpyp backup-db``. The upgrade makes its own copy too, but one you made yourself is easy to find.


Upgrade to a new version
------------------------

On an administrator install use ``sudo``; on a regular-account install run ``./nextpyp`` from the install folder.

.. code-block:: shell

   nextpyp version
   nextpyp latest
   nextpyp upgrade 0.7.6

``nextpyp latest`` prints the newest published version. Pass that version to ``nextpyp upgrade``.

Here is what you'll see, in order:

#. The release is downloaded into a staging folder while the website stays up. Progress lines are numbered, for example ``[1/3] download 0.7.6``. Checksums are verified when the release includes ``SHA256SUMS``. A compute container already installed for this version is hashed against the ``pyp.sif`` line before it is kept. That match is stored beside the file. A later upgrade hashes it again only when the file or the checksum line changes. A file that does not match is downloaded again.
#. Release notes for versions after the one installed are printed. A note marked breaking must be accepted (``--yes`` when there is no terminal).
#. If jobs may be running, you choose how to handle them (see below).
#. The website is stopped, the database is copied, and only then are the new files swapped in.
#. ``nextpyp check`` runs, the website is started again, and a summary box made only of ``+``, ``-``, and ``|`` is printed.

A failed upgrade leaves the running version in place. If the new version misbehaves after it starts, undo it with ``nextpyp rollback``.

.. tip::

   Want to look before you leap? These forms change nothing live until you are ready. ``--prefetch`` is handy for getting the big download out of the way ahead of a maintenance window.

.. code-block:: shell

   nextpyp upgrade 0.7.6 --check      # report only
   nextpyp upgrade 0.7.6 --prefetch   # download and verify, change nothing live


Running jobs
------------

If jobs may be running, the upgrade won't surprise you. On a terminal it offers three choices:

* ``Pause new jobs and wait for running ones to finish (recommended)``
* ``Wait without pausing``
* ``Upgrade now; running jobs finish on the old version``

The recommended choice depends on the jobs. When a running job is pinned to a container that does not retry website calls, or when the job has no pinned container, drain is suggested. When every running job is pinned to a container that does retry, upgrading immediately is suggested. When drain is recommended, upgrading now asks you to type the version.

Flags for the same choices:

* ``--drain`` — pause new jobs and wait (same as the recommended option when drain is suggested).
* ``--wait-for-jobs`` — wait without pausing.
* ``--no-wait`` — upgrade immediately.
* ``--timeout 30m`` — required with a wait when there is no terminal.

.. note::

   Without a terminal, one of those is required when jobs may be running (a script or a cron job, for example). A wait also needs ``--timeout``.

On a terminal, a wait asks every 10 minutes, names each remaining job and its owner, and offers ``Keep waiting`` or ``upgrade now``. The same question is asked when ``--timeout`` is reached.

To see what the upgrade sees, run ``nextpyp activejobs``. It lists jobs the database has not finished, and the container each one is pinned to. The first line is the count and how many jobs are in each status. Each row shows the status changes and when they were recorded. When none are recent it prints ``No nextPYP jobs are running.``

.. note::

   ``activejobs`` does not ask SLURM. Only the last 30 days are listed as running. Older unfinished records are counted in one line and are not listed.

If you'd rather pause new jobs by hand, ``nextpyp maintenance on "upgrade"`` does that, and ``nextpyp maintenance off`` clears it.


Rollback
--------

.. code-block:: shell

   nextpyp rollback                   # program files only
   nextpyp rollback --with-db         # also restore the database snapshot

``--with-db`` puts back the database copy the upgrade made.

.. warning::

   Without a snapshot, rollback refuses unless you pass ``--accept-migrated-db``. The refusal is there because the newer version may already have migrated the database, and rolling back the program files alone would not undo that.

A downgrade to an older release is refused unless you set ``PYP_ALLOW_DOWNGRADE=true``.

.. note::

   ``./install --replace`` is a different path: it does not record a previous version for a normal rollback. It keeps replaced files under ``.previous/``. ``nextpyp rollback --accept-migrated-db`` puts the newest of those copies back. ``--with-db`` is refused for that path because the replace did not snapshot the database. See :doc:`install-settings`.


Disk space and the previous container
-------------------------------------

The compute container is stored as ``containers/pyp-<version>.sif`` with ``pyp.sif`` as a symlink, so a job that already has the file open keeps it. Keeping that previous container needs about twice the new container free, so check your free space first. On a terminal, when only the new container fits, the upgrade asks ``Continue without keeping the previous container? [y/N]``. The database snapshot is still kept. Without a terminal it exits 3 and says to re-run with ``PYP_KEEP_PREVIOUS=false``.

``nextpyp prune --when-idle`` deletes the previous container only when no job is still using it. When the last job pinned to an older container finishes, the website asks the host-processor to run that same command (using ``NEXTPYP_BIN``, which ``nextpyp start`` exports). On an administrator install the shared programs folder is often not writable by the service account; in that case run prune as the administrator, or set ``PYP_PRUNE_TIMER=true`` before installing so an hourly timer does it as the administrator. ``PYP_KEEP_PREVIOUS=false`` removes the previous container at the end of a successful upgrade when no job is using it.


An install from v0.6.5 or earlier
---------------------------------

An install from v0.6.5 or earlier has no ``installed.toml``, so it needs one extra step before ``nextpyp upgrade`` will work. Create the shared executables folder first (owned by the administrator, readable by the service account, not writable by it), set ``PYP_SHARED_EXEC`` to that folder, and run ``./install`` once from the install directory. If ``local`` or ``shared`` live outside that directory, symlink them to ``local`` and ``shared`` inside it before that run. When the old container layout is still present, the installer prints ``BUT WAIT`` and names the old ``pyp.sif`` to remove and the ``config.toml`` lines to update. After that run, ``installed.toml`` exists, and the next upgrade is ``nextpyp upgrade``.


Details
-------

.. dropdown:: Interrupted downloads and swaps

   Ctrl-C during a download exits 130 and prints ``paused at N GiB of M GiB; re-run the same command to resume``. The partial file is kept and the live files are not changed. If the window closes during the download, run the same command again. It resumes and prints ``resuming pyp.sif at N GiB of M GiB`` when the server told it the full size. A dropped download is retried 10 times, waiting 30 seconds between tries. If the server does not send ``Accept-Ranges: bytes``, the upgrade warns ``The release server does not advertise resume`` and ``A dropped connection will restart that file from byte 0.``

   The same goes for the swap: if the window closes during it, run the upgrade again. An interrupted swap is finished when the staged release matches ``SHA256SUMS``. The message is ``The interrupted swap was completed.`` When the staged release is not verified, the previous version is restored.

   A second install or upgrade is refused with ``Another install is in progress (pid N)``. On NFS the lock is the directory ``.install.lock.d``, because ``flock`` is unreliable there, and a lock whose process is gone is taken over.

.. dropdown:: What can block the swap

   Activation is refused while the system service, the user service, an Apptainer instance named ``nextPYP``, or a live processor socket is still running. ``nextpyp upgrade`` stops the website itself. The upgrade does not roll back on its own if the start after the swap fails; use ``nextpyp rollback`` if the new version does not come up cleanly.

   An upgrade runs ``nextpyp doctor --smoke`` after the swap (website ``java -version``, compute ``pyp --version`` with ``--pwd /tmp``, and ``nvidia-smi`` inside the compute container when this machine has it). When a container does not start, the upgrade restores the previous version if a database snapshot exists; otherwise it leaves the new files in place and tells you to run ``nextpyp rollback --accept-migrated-db``.

   .. note::

      A database larger than 50 GiB is not copied during an unattended upgrade. Run ``nextpyp backup-db`` first, or set ``PYP_BACKUP_DB_MAX_GB``. See :doc:`backup-restore`.

   Before the copy, the upgrade writes a small probe file in the container directory and in the database directory. If that write fails, it says a disk quota is a likely cause, even when ``df`` still reports free space. ``quota -s`` or ``lfs quota``, when installed, is printed when the account is over quota.

   The same check reads the release server's ``Date`` header. When this machine's clock is more than five minutes away, it warns ``This machine's clock differs from the release server``. A certificate error that says the certificate is not yet valid, or has expired, tells you to set the clock.

.. dropdown:: Containers, ``installed.toml``, and customized files

   ``containers/fetch-status.json`` records a container download (``downloading``, ``verifying``, ``verified``, or ``failed``). ``nextpyp fetch-status`` prints it. ``nextpyp start`` binds that file read-only, so the website can read the state and cannot change it.

   .. warning::

      Do not replace the compute container by hand with ``wget -O containers/pyp.sif``. That follows the symlink and truncates the live ``pyp-<version>.sif`` while jobs still have the file open. The versioned file is mode ``0444``, but an account that can write the shared executables directory can still replace it that way.

   If that happens by accident, ``nextpyp doctor`` will tell you. It warns ``pyp.sif is a regular file. Do not replace it with wget -O.`` When the size is still changing it also says ``An old wget -O truncates the live container while jobs are using it.`` The container folder comes from ``pyp.container`` when that path is set. The website container reports it with the ``container`` command. A legacy install whose container is not in ``sharedExec/containers`` is staged and swapped at that path.

   An ``installed.toml`` that cannot be parsed is treated as an unknown install, and ``nextpyp doctor`` says ``installed.toml could not be parsed``. ``installed.toml`` records a checksum for each file under ``workflows/``, ``templates/``, and ``cli/``. An upgrade that finds a different checksum leaves that file in place and writes the release copy next to it as ``<name>.new``. ``nextpyp doctor`` names those files. A file with no recorded checksum is replaced, which is what happens on the first upgrade after this record is added.

   After the new files are in place, the upgrade copies ``user-processor`` onto each setuid helper in ``shared/user-processors``. One account that cannot be refreshed is reported and does not undo the upgrade. Rollback does the same with the restored ``user-processor``. When that folder has no helpers, the step says so and continues.

.. dropdown:: Environment variables

   ``PYP_YES=1``
       Accepts a breaking release note the way ``--yes`` does.

   ``PYP_KEEP_PREVIOUS=false``
       Do not keep the previous compute container when disk is tight, or remove it at the end of a successful upgrade when no job is using it.

   ``PYP_BACKUP_DB=false`` / ``PYP_BACKUP_DB_MAX_GB``
       Skip the database copy, or raise the unattended size limit (default 50 GiB).

   ``PYP_NO_RETRY_CONTAINERS``
       Comma-separated list of container file names; a job pinned to one of them makes drain the suggested choice.

   ``PYP_NOTES_URL``
       Address of ``releases.toml`` when it is not the usual file on the release server.

   ``PYP_PRUNE_TIMER=true``
       Install an hourly ``nextPYP-prune.timer`` (set before installing).

   ``PYP_ALLOW_DOWNGRADE=true``
       Allow ``nextpyp upgrade`` to a version older than the one installed.

.. dropdown:: Getting help

   ``nextpyp support-bundle`` writes ``support-<timestamp>.tar.gz`` in the install directory and does not upload it. Passwords, mail settings, and proxy credentials are replaced with ``(redacted)``. Database backups are named in the archive and are not included. Review the file before you send it. See :doc:`operate` and :doc:`/help/troubleshooting`.
