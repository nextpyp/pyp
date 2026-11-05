========================
Moving to another server
========================

Copy the install, then change the absolute paths in both records. ``installed.toml`` is the one ``nextpyp`` reads first. A path left at the old machine's location is the path the next command uses, even when ``config.toml`` already names the new folder.

Copy these trees, keeping the same owner for each:

- the install directory (``nextPYP.sif``, ``nextpyp``, ``installed.toml``, ``install.env``, ``workflows/``)
- ``local/``, which holds the database
- the shared data directory, which holds project files
- the shared exec directory (``config.toml`` and ``containers/pyp-<version>.sif``, with ``pyp.sif`` a symlink to the versioned file)

On the new host, edit ``installed.toml`` so ``localDir``, ``sharedDir``, and ``sharedExecDir`` are the new folders. Edit the same three locations in ``install.env`` (``PYP_LOCAL``, ``PYP_SHARED_DATA``, ``PYP_SHARED_EXEC``). Then edit ``config.toml`` for every absolute path it still has, including ``web.localDir``, ``web.sharedDir``, ``web.sharedExecDir``, ``pyp.container``, ``pyp.scratch``, ``pyp.binds``, ``slurm.templatesDir``, and ``web.webhost``. See :doc:`/reference/config`.

If the install directory itself moved, the systemd unit's ``ExecStart`` still names the old ``nextpyp``. Point it at the new path, then run ``systemctl daemon-reload``. A unit that starts ``/usr/bin/nextpyp`` is already independent of the install directory.

.. code-block:: shell

   nextpyp check
   nextpyp start

``nextpyp check`` prints the folders it resolved. Confirm they are the new ones before starting. What to copy for a database-only backup is on :doc:`backup-restore`.
