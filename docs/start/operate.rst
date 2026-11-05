=======
Operate
=======

These are the commands for an install that is already running. Upgrades, rollback, and release notes are on the :doc:`upgrade` page. A mistyped command is named, and the nearest command is suggested: ``nextpyp upgarde`` says ``Did you mean: nextpyp upgrade``.

Start, stop, and restart
------------------------

.. code-block:: shell

   nextpyp start
   nextpyp stop
   nextpyp restart

``nextpyp restart`` runs ``nextpyp check`` first. If that check fails, the website is left running. ``nextpyp start`` undoes an interrupted upgrade before it launches the website, when a swap journal is still present.

Check and doctor
----------------

``nextpyp check`` confirms the installation folders and the shared-data folder, and prints their paths.

``nextpyp doctor`` prints ``doctor: ok`` or ``doctor: problems found`` on its first line. ``nextpyp doctor -v`` adds the installed version, kept containers, database size, log permissions, and a configuration summary. The summary names the listen address, authentication, and storage folders. It does not include passwords or the mail command. ``nextpyp doctor --smoke`` also runs the website container (``java -version``) and the compute container (``pyp --version``). When this machine has ``nvidia-smi``, the smoke test runs that inside the compute container.

Logs and a support bundle
-------------------------

``nextpyp logs`` prints the last 200 lines of ``local/logs/micromon``. ``nextpyp logs init``, ``superd``, ``hostprocessor``, or ``slurm`` selects that file instead (``init`` is ``logs/init.log``). ``-f`` follows the file. When it is run as root it also prints the last 20 lines of the ``nextPYP`` systemd journal. Install, upgrade, and rollback transcripts are separate files under the install directory, named ``logs/<command>-<timestamp>.log``. Only the 20 newest transcripts are kept. ``./uninstall --purge`` names those files and deletes them after you type ``purge``.

``nextpyp support-bundle`` writes ``support-<timestamp>.tar.gz`` in the install directory and does not upload it. Passwords, mail settings, and proxy credentials are replaced with ``(redacted)``. Database backups are named in the archive and are not included. Only the three newest install transcripts are packed. Website logs under ``local/logs`` are still included, each cut to its last 2000 lines. Review the file before you send it.

Version, jobs, and the database
-------------------------------

``nextpyp version`` prints the version recorded in ``installed.toml``.

``nextpyp activejobs`` lists running and queued jobs and the container each one is pinned to, when the website can answer.

.. code-block:: shell

   nextpyp maintenance on "planned downtime"
   nextpyp maintenance off
   nextpyp prune --when-idle
   nextpyp backup-db

``maintenance on`` pauses new jobs and records who set it, when, and why. The website shows that text until ``maintenance off``. ``prune --when-idle`` deletes the previous container only when no job is still using it. ``backup-db`` copies ``local/db`` beside itself (or to a directory you name) and does not stop the website.

Configuration and the container download
----------------------------------------

``nextpyp config diff`` compares the live configuration with ``local/pending/config.toml``. A changed secret is named and its value is hidden.

``nextpyp fetch-status`` prints the container download state recorded in ``containers/fetch-status.json`` (``downloading``, ``verifying``, ``verified``, or ``failed``). When that file is absent, it says no download is recorded.

Accounts
--------

These three commands run as root:

.. code-block:: shell

   sudo nextpyp user-add <username>
   sudo nextpyp user-remove <username>
   sudo nextpyp upgrade-users

``user-add`` refuses when that person cannot open the shared data folder, and when that folder is mounted ``nosuid``. A setuid helper on a ``nosuid`` filesystem would not switch users. ``nextpyp upgrade`` and ``nextpyp rollback`` run ``upgrade-users`` after the program files are in place. Each person is named. One account that cannot be refreshed is reported and does not undo the upgrade. When ``shared/user-processors`` exists but has no helpers, the step says so and continues.

Who can run a command
---------------------

Upgrade, rollback, maintenance, prune, backup-db, and support-bundle run as the install owner, as root, or as a member of the admin group recorded at install time. Start, stop, and restart also allow the service account. A support bundle writes a file in the install directory, so another account is refused before that file is created.
