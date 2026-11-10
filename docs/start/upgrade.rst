=======
Upgrade
=======

Use ``nextpyp upgrade``. Running ``./install`` again after ``installed.toml`` exists prints ``nextPYP is already installed. Nothing to do.`` and names ``nextpyp upgrade``.

An install from v0.6.5 or earlier
---------------------------------

An install from v0.6.5 or earlier has no ``installed.toml``. Create the shared executables folder first (owned by the administrator, readable by the service account, not writable by it), set ``PYP_SHARED_EXEC`` to that folder, and run ``./install`` once from the install directory. If ``local`` or ``shared`` live outside that directory, symlink them to ``local`` and ``shared`` inside it before that run. When the old container layout is still present, the installer prints ``BUT WAIT`` and names the old ``pyp.sif`` to remove and the ``config.toml`` lines to update. After that run, ``installed.toml`` exists, and the next upgrade is ``nextpyp upgrade``.

Upgrades are staged, checked, and swapped. A failed upgrade leaves the running version in place, and a bad new version can be undone with one command.

.. code-block:: shell

   nextpyp upgrade 0.7.6

Progress lines are numbered, for example ``[1/3] download 0.7.6``. That downloads the release into a staging folder while the website stays up, and checks ``SHA256SUMS`` when the release includes one. A file whose checksum does not match is deleted, including the versioned container behind the ``pyp.sif`` link, so the next run downloads it again instead of keeping the bad copy. It then asks what to do about running jobs, stops the service, copies the database, and only then swaps in the new version. The container is stored as ``containers/pyp-<version>.sif`` and ``pyp.sif`` is a symlink, so a job that already has the file open keeps it. Keeping that previous container needs about twice the new container free. On a terminal, when only the new container fits, the upgrade asks ``Continue without keeping the previous container? [y/N]``. The database snapshot is still kept. Without a terminal it exits 3 and says to re-run with ``PYP_KEEP_PREVIOUS=false``. The service is started again after ``nextpyp check``, and the upgrade does not roll back on its own if that start fails. A successful upgrade then prints a box made only of ``+``, ``-``, and ``|``. Activation is refused while the system service, the user service, an Apptainer instance named ``nextPYP``, or a live processor socket is still running. ``nextpyp upgrade`` stops the website itself. An interrupted swap is finished when the staged release matches ``SHA256SUMS``. The message is ``The interrupted swap was completed.`` When the staged release is not verified, the previous version is restored. A second install or upgrade is refused with ``Another install is in progress (pid N)``. On NFS the lock is the directory ``.install.lock.d``, because ``flock`` is unreliable there, and a lock whose process is gone is taken over. The box names the version, the folders, how to start and stop, and the transcript path.

``containers/fetch-status.json`` records a container download (``downloading``, ``verifying``, ``verified``, or ``failed``). ``nextpyp fetch-status`` prints it. ``nextpyp start`` binds that file read-only, so the website can read the state and cannot change it. ``nextpyp config diff`` compares the live configuration with ``local/pending/config.toml``. A changed secret is named and its value is hidden. ``nextpyp doctor`` prints a configuration summary from inside the website container. That summary names the listen address, authentication, and storage folders, and it does not include passwords or the mail command. ``nextpyp doctor --smoke`` runs the website container (``java -version``) and the compute container (``pyp --version``). When this machine has ``nvidia-smi``, it also runs that inside the compute container. An upgrade runs the same check after the swap and restores the previous version if a container does not start.

To ask for help, run ``nextpyp support-bundle``. It writes ``support-<timestamp>.tar.gz`` in the install directory and does not upload it. Passwords, mail settings, and proxy credentials are replaced with ``(redacted)``. Database backups are named in the archive and are not included. Review the file before you send it.

Before anything stops, the upgrade prints the release notes for versions after the one installed and up to the target. A note marked breaking must be accepted with ``--yes`` when there is no terminal. A missing notes file is reported and is not an error.

The job count comes from ``nextpyp activejobs`` when the website can answer, and each line names the container that job is pinned to. Otherwise it falls back to every job ``squeue`` can see. ``nextpyp prune --when-idle`` deletes the previous container only when that count is zero. When the last job pinned to an older container finishes, the website runs that same command. Set ``PYP_PRUNE_TIMER=true`` before installing to add an hourly ``nextPYP-prune.timer`` that runs the same command. Without that setting, no timer is installed. ``PYP_KEEP_PREVIOUS=false`` removes that previous container at the end of a successful upgrade when no job is using it. ``PYP_NO_RETRY_CONTAINERS`` is a comma-separated list of container file names; a job pinned to one of them makes drain the suggested choice. ``PYP_YES=1`` accepts a breaking release note the way ``--yes`` does. ``PYP_NOTES_URL`` is the address of ``releases.toml`` when it is not the usual file on the release server.

On a terminal the upgrade offers three choices: ``Pause new jobs and wait for running ones to finish (recommended)``, ``Wait without pausing``, and ``Upgrade now; running jobs finish on the old version``. When drain is recommended, upgrading now asks you to type the version. ``--drain`` pauses new jobs and waits. It is the suggested choice when a running job is pinned to a container that does not retry website calls, or when the job has no pinned container. When every running job is pinned to a container that does retry, upgrading immediately is the suggested choice. ``--no-wait`` upgrades immediately. Without a terminal, one of those (or ``--wait-for-jobs``) is required when jobs may be running, and a wait needs ``--timeout``, for example ``--timeout 30m``. On a terminal, a wait asks every 10 minutes, names each remaining job and its owner, and offers ``Keep waiting`` or ``upgrade now``. The same question is asked when ``--timeout`` is reached. ``--prefetch`` on its own only downloads.

A database larger than 50 GiB is not copied during an unattended upgrade. Run ``nextpyp backup-db`` first, or set ``PYP_BACKUP_DB_MAX_GB``. What to copy, and how to put a snapshot back, is on :doc:`backup-restore`. ``./install --check`` reports whether this machine can install nextPYP and changes nothing.

Useful forms:

.. code-block:: shell

   nextpyp upgrade 0.7.6 --check      # report only
   nextpyp upgrade 0.7.6 --prefetch   # download and verify, change nothing live
   nextpyp version
   nextpyp rollback                   # program files only
   nextpyp rollback --with-db         # also restore the database snapshot
   nextpyp maintenance on "upgrade"   # pause new jobs
   nextpyp maintenance off

``rollback`` without a database snapshot refuses to run unless you pass ``--accept-migrated-db``, because the database may have been migrated by the newer version. A downgrade is refused unless you set ``PYP_ALLOW_DOWNGRADE=true``.

``./install --replace`` does not record a previous version. It keeps the replaced program files in ``.previous/<process id>/`` (older runs left ``name.previous-<process id>`` beside the live file) and a replaced compute container in ``containers/.previous/<process id>/`` (or ``containers/pyp-previous-<process id>.sif``). ``nextpyp rollback --accept-migrated-db`` puts the newest of those copies back and moves the files this install wrote into ``.replaced/<timestamp>``. The database is kept. ``--with-db`` is refused for that path because the replace did not snapshot it.

Once an install has written ``installed.toml``, run upgrades with ``nextpyp upgrade``. Running the ``install`` script again stops and tells you to do that, so it cannot overwrite a live container. An old ``wget -O containers/pyp.sif`` follows that symlink and truncates the live ``pyp-<version>.sif`` while jobs still have the file open. The versioned file is mode ``0444``. An account that can write the shared executables directory can still replace it that way. ``nextpyp doctor`` warns ``pyp.sif is a regular file. Do not replace it with wget -O.`` When the size is still changing it also says ``An old wget -O truncates the live container while jobs are using it.`` The container folder comes from ``pyp.container`` when that path is set. The website container reports it with the ``container`` command. A legacy install whose container is not in ``sharedExec/containers`` is staged and swapped at that path.

An ``installed.toml`` that cannot be parsed is treated as an unknown install, and ``nextpyp doctor`` says ``installed.toml could not be parsed``. ``installed.toml`` records a checksum for each file under ``workflows/``, ``templates/``, and ``cli/``. An upgrade that finds a different checksum leaves that file in place and writes the release copy next to it as ``<name>.new``. ``nextpyp doctor`` names those files. A file with no recorded checksum is replaced, which is what happens on the first upgrade after this record is added.

Before the copy, the upgrade writes a small probe file in the container directory and in the database directory. If that write fails, it says a disk quota is a likely cause, even when ``df`` still reports free space. ``quota -s`` or ``lfs quota``, when installed, is printed when the account is over quota.

The same check reads the release server's ``Date`` header. When this machine's clock is more than five minutes away, it warns ``This machine's clock differs from the release server``. A certificate error that says the certificate is not yet valid, or has expired, tells you to set the clock.

After the new files are in place, the upgrade copies ``user-processor`` onto each setuid helper in ``shared/user-processors``. One account that cannot be refreshed is reported and does not undo the upgrade. Rollback does the same with the restored ``user-processor``. When that folder has no helpers, the step says so and continues.

Ctrl-C during a download exits 130 and prints ``paused at N GiB of M GiB; re-run the same command to resume``. The partial file is kept and the live files are not changed. If the window running an upgrade closes during the download, run the same command again. It resumes and prints ``resuming pyp.sif at N GiB of M GiB`` when the server told it the full size. A dropped download is retried 10 times, waiting 30 seconds between tries. If the server does not send ``Accept-Ranges: bytes``, the upgrade warns ``The release server does not advertise resume`` and ``A dropped connection will restart that file from byte 0.`` If it closes during the swap, run it again and the interrupted swap is undone from its journal before anything else happens.

Before the first run, compare the installer with the SHA-256 published on the documentation site. That value is not published on the file server that hosts the installer. ``./install --check`` prints the hash of the file you have. ``scripts/release-installer-hash.sh`` prints the hash of ``run/install`` when a release is built.

A published ``SHA256SUMS.asc`` is checked with ``gpg``. The installer trusts only the release-key fingerprint embedded in it, so you do not have to import anything: the public key is fetched from the release server next to the files, and a key whose fingerprint does not match the embedded one is refused. The release key is

.. code-block:: text

   nextPYP Release Signing
   rsa4096, created 2026-11-04, expires 2028-11-03
   B718 ABAD 58A8 687B F070  E4EF 6E7F B3FB 9344 BA32

and is published at ``https://nextpyp.app/files/pyp/nextpyp-archive-keyring.gpg`` (binary keyring, for ``apt`` and the installer) and ``https://nextpyp.app/files/pyp/RPM-GPG-KEY-nextpyp`` (armored, for ``dnf``). On a host without network access, place the keyring beside ``SHA256SUMS`` in the ``PYP_DIST`` directory or set ``PYP_RELEASE_KEYRING=/path/to/nextpyp-archive-keyring.gpg``. ``PYP_REQUIRE_SIGNATURE=true`` refuses a missing signature, a missing ``gpg``, a missing public key, or a rejected signature. A signature from any other key is refused either way.

To rotate the release key, add the new fingerprint beside the current one in ``run/lib/nextpyp-ops.sh`` (``NP_RELEASE_FINGERPRINT``), sign a release with the new key, publish the new key in both keyring files, and ship that installer. Remove the old fingerprint only after every supported release was signed by a key that is still listed.
