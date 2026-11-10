========================
Moving to another server
========================

Copy the install to the new machine, then point every absolute path at the new folders. ``installed.toml`` is the one ``nextpyp`` reads first. A path left at the old machine's location is the path the next command uses, even when ``config.toml`` already names the new folder.

What to copy for a database-only backup is on :doc:`backup-restore`.


1. Copy the trees
-----------------

Copy these, keeping the same owner for each:

- the install directory (``nextPYP.sif``, ``nextpyp``, ``installed.toml``, ``install.env``, ``workflows/``)
- ``local/``, which holds the database
- the shared data directory, which holds project files
- the shared exec directory (``config.toml`` and ``containers/pyp-<version>.sif``, with ``pyp.sif`` a symlink to the versioned file)


2. Edit the path records
------------------------

On the new host:

#. Edit ``installed.toml`` so ``localDir``, ``sharedDir``, and ``sharedExecDir`` are the new folders.
#. Edit the same three locations in ``install.env`` (``PYP_LOCAL``, ``PYP_SHARED_DATA``, ``PYP_SHARED_EXEC``).
#. Edit ``config.toml`` for every absolute path it still has, including ``web.localDir``, ``web.sharedDir``, ``web.sharedExecDir``, ``pyp.container``, ``pyp.scratch``, ``pyp.binds``, ``slurm.templatesDir``, and ``web.webhost``. See :doc:`/reference/config`.

If the install directory itself moved, the systemd unit's ``ExecStart`` may still name the old ``nextpyp``. Point it at the new path, then run ``systemctl daemon-reload``. A unit that starts ``/usr/bin/nextpyp`` is already independent of the install directory.


3. Check and start
------------------

.. code-block:: shell

   nextpyp check
   nextpyp start

``nextpyp check`` prints the folders it resolved. Confirm they are the new ones before starting.
