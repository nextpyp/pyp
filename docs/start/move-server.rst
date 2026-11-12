========================
Moving to another server
========================

Moving takes two parts: copy the install to the new machine, then point every absolute path at the new folders.

.. warning::

   ``installed.toml`` is the one ``nextpyp`` reads first. A path left at the old machine's location is the path the next command uses, even when ``config.toml`` already names the new folder. If a command goes looking for the old machine's folders, check ``installed.toml`` first.

If all you need is a database-only backup, you don't need this page. See :doc:`backup-restore`.


1. Copy the trees
-----------------

Copy these, keeping the same owner for each:

- the install directory (``nextPYP.sif``, ``nextpyp``, ``installed.toml``, ``install.env``, ``workflows/``)
- ``local/``, which holds the database
- the shared data directory, which holds project files
- the shared exec directory (``config.toml`` and ``containers/pyp-<version>.sif``, with ``pyp.sif`` a symlink to the versioned file)

.. tip::

   Stop the website on the old machine before you copy ``local/``, so the database is quiet while it moves.


2. Edit the path records
------------------------

On the new host, work through these in order:

#. Edit ``installed.toml`` so ``localDir``, ``sharedDir``, and ``sharedExecDir`` are the new folders.
#. Edit the same three locations in ``install.env`` (``PYP_LOCAL``, ``PYP_SHARED_DATA``, ``PYP_SHARED_EXEC``).
#. Edit ``config.toml`` for every absolute path it still has, including ``web.localDir``, ``web.sharedDir``, ``web.sharedExecDir``, ``pyp.container``, ``pyp.scratch``, ``pyp.binds``, ``slurm.templatesDir``, and ``web.webhost``. See :doc:`/reference/config`.

.. note::

   ``web.webhost`` is the URL of the website as seen from a compute node, so it needs to change if the web server's hostname does. It is not the same setting as ``web.host``, which is the address the website binds to on the web server.

If the install directory itself moved, the systemd unit's ``ExecStart`` may still name the old ``nextpyp``. Point it at the new path, then run ``systemctl daemon-reload``. A unit that starts ``/usr/bin/nextpyp`` is already independent of the install directory.


3. Check and start
------------------

.. code-block:: shell

   nextpyp check
   nextpyp start

``nextpyp check`` prints the folders it resolved. Confirm they are the new ones before you start.
