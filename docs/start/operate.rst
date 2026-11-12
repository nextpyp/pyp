=======
Operate
=======

Everyday commands for an install that is already running. Upgrades and rollback are on :doc:`upgrade`. A mistyped command is named, and the nearest command is suggested: ``nextpyp upgarde`` says ``Did you mean: nextpyp upgrade``.

On an administrator install use ``sudo nextpyp ...``. On a regular-account install run ``./nextpyp`` from the install folder.


Start, stop, and status
-----------------------

.. code-block:: shell

   nextpyp start
   nextpyp stop
   nextpyp restart
   nextpyp status
   nextpyp version
   nextpyp latest

``nextpyp status`` prints one screen: the service, the version, pending ``.new`` files, maintenance, the container download, a pending configuration, free space, and the database size. ``nextpyp status --json`` prints the same facts as JSON. ``nextpyp version`` prints the version recorded in ``installed.toml``. ``nextpyp latest`` prints the newest version number published in ``https://nextpyp.app/files/pyp/version-info.js``. The word ``latest`` in that file is the name of a directory, so the command prints the last version number in the list.

``nextpyp restart`` runs ``nextpyp check`` first. If that check fails, the website is left running. When the account running the command is not the service account, start, stop, and restart continue as the service account, because that account owns the sockets and the log files. ``nextpyp stop`` prints ``WARN: nextPYP is not running.`` when the website instance and its processors are already stopped. That warning is not an error, and ``nextpyp restart`` does not print it.


Check the install
-----------------

.. code-block:: shell

   nextpyp check
   nextpyp doctor
   nextpyp doctor -v
   nextpyp doctor --smoke

``nextpyp check`` confirms the installation folders and the shared-data folder, and prints their paths.

``nextpyp doctor`` prints ``doctor: ok`` or ``doctor: problems found`` on its first line. ``-v`` adds the installed version, kept containers, database size, log permissions, and a configuration summary (listen address, authentication, and storage folders; no passwords or the mail command). ``--smoke`` also runs the website container (``java -version``) and the compute container (``pyp --version``). When this machine has ``nvidia-smi``, the smoke test runs that inside the compute container.


Logs and a support bundle
-------------------------

.. code-block:: shell

   nextpyp logs
   nextpyp logs -f
   nextpyp support-bundle

``nextpyp logs`` prints the last 200 lines of ``local/logs/micromon``. ``nextpyp logs init``, ``superd``, ``hostprocessor``, or ``slurm`` selects that file instead (``init`` is ``logs/init.log``). ``-f`` follows the file. When it is run as root it also prints the last 20 lines of the ``nextPYP`` systemd journal.

``nextpyp support-bundle`` writes ``support-<timestamp>.tar.gz`` in the install directory and does not upload it. Passwords, mail settings, and proxy credentials are replaced with ``(redacted)``. Database backups are named in the archive and are not included. Only the three newest install transcripts are packed. Website logs under ``local/logs`` are still included, each cut to its last 2000 lines. Review the file before you send it. How the archive is assembled is on :doc:`security`.


Jobs, maintenance, and the database
-----------------------------------

.. code-block:: shell

   nextpyp activejobs
   nextpyp maintenance on "planned downtime"
   nextpyp maintenance off
   nextpyp prune --when-idle
   nextpyp backup-db

``nextpyp activejobs`` lists jobs the database has not finished, and the container each one is pinned to, when the website can answer. It does not ask SLURM, so a job stays recorded until the website writes an end. Only the last 30 days are listed as running. Older unfinished records are counted in one line and are not listed. The first line is the count and how many jobs are in each status. Each row shows the status changes and when they were recorded. When none are recent it prints ``No nextPYP jobs are running.`` ``maintenance on`` pauses new jobs and records who set it, when, and why. The website shows that text until ``maintenance off``. ``prune --when-idle`` deletes the previous container only when no job is still using it. ``backup-db`` copies ``local/db`` while the website stays up; see :doc:`backup-restore`.


Configuration
-------------

.. code-block:: shell

   nextpyp config show
   nextpyp config get web.auth
   nextpyp config set web.auth login
   nextpyp config add pyp.binds /data/raw
   nextpyp config remove pyp.binds /data/raw
   nextpyp config unset web.webhost
   nextpyp config diff
   nextpyp config validate
   nextpyp config edit
   nextpyp config apply
   nextpyp configure

``set`` keeps comments and other lines. An invalid value leaves the file unchanged. ``diff`` compares the live configuration with ``local/pending/config.toml``; a changed secret is named and its value is hidden. ``apply`` prints who saved the pending file and when, then applies it. ``validate`` warns on an unknown key. ``configure`` asks the post-install questions again and writes the pending file; it does not reinstall. A secret such as ``web.sendmail`` is set from the shell, not from the Setup tab.

The Setup tab is the first tab under Administration on your account page, and it stays there after installation. It lists the items that are still manual, including a newer release when one is published, and a form for the common settings. Saving the form writes the pending file. Authentication ``none`` disables the forms. The projects page shows a banner when no data folders are configured. Dismiss hides that banner in this browser.


Compute container download
--------------------------

A fresh install can start the website before the compute container has finished downloading. Jobs submitted before ``pyp.sif`` is verified are refused with ``container not ready``.

.. code-block:: shell

   nextpyp fetch-status
   nextpyp fetch-status --watch
   nextpyp fetch-containers

``fetch-status`` prints the state recorded in ``containers/fetch-status.json`` (``downloading``, ``verifying``, ``verified``, or ``failed``). ``--watch`` repeats that line until the download finishes. ``fetch-containers`` resumes the download. When that file is absent, it says no download is recorded.


Linked users
------------

These three commands run as root. The full procedure is on :doc:`linked-users`.

.. code-block:: shell

   sudo nextpyp user-add <username>
   sudo nextpyp user-remove <username>
   sudo nextpyp upgrade-users

``user-add`` refuses when that person cannot open the shared data folder, and when that folder is mounted ``nosuid``. A setuid helper on a ``nosuid`` filesystem would not switch users. ``nextpyp upgrade`` and ``nextpyp rollback`` run ``upgrade-users`` after the program files are in place. Each person is named. One account that cannot be refreshed is reported and does not undo the upgrade. When ``shared/user-processors`` exists but has no helpers, the step says so and continues.


Details
-------

.. dropdown:: Who can run a command

   Upgrade, rollback, maintenance, prune, backup-db, and support-bundle run as the install owner, as root, or as a member of the admin group recorded at install time. Start, stop, and restart also allow the service account. A support bundle writes a file in the install directory, so another account is refused before that file is created.

.. dropdown:: Start after an interrupted upgrade

   ``nextpyp start`` undoes an interrupted upgrade before it launches the website, when a swap journal is still present.

.. dropdown:: Transcripts and log rotation

   Install, upgrade, and rollback transcripts are separate files under the install directory, named ``logs/<command>-<timestamp>.log``. Only the 20 newest transcripts are kept. ``./uninstall --purge`` names those files and deletes them after you type ``purge``.

   Website logs under ``local/logs`` are capped by supervisord (50 MB, five backups) and by MongoDB's ``logRotate: reopen``. The installer writes ``nextpyp.logrotate`` for the host logrotate job.

.. dropdown:: ``nextpyp config migrate``

   ``nextpyp config migrate`` is available alongside the other ``config`` subcommands when an older configuration needs bringing forward.
