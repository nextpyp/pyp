==================
Backup and restore
==================

The live database is ``local/db``. You can copy it while the website is running, or rely on the copy an upgrade makes before it starts the new version. Either way, a copy is cheap insurance, so it's worth taking one before anything risky.


Make a database copy
--------------------

.. code-block:: shell

   nextpyp backup-db
   nextpyp backup-db /path/to/db-copy

With no path, the copy is ``local/db.manual-<timestamp>``. The website stays up while it runs. The copy uses a reflink when the filesystem can make one, so it shares disk blocks with the original until something changes. ``nextpyp doctor`` prints the database size and whether a snapshot would be instant.

.. warning::

   Keep the copy somewhere outside the install directory if you may run ``./uninstall --purge`` later. A plain uninstall leaves ``local/``, including ``local/db.previous-*``, ``local/db.failed-*``, and ``local/db.manual-*``. ``./uninstall --purge`` deletes those folders after you type ``purge``.


The copy an upgrade makes
-------------------------

``nextpyp upgrade`` copies ``local/db`` to ``local/db.previous-<old-version>`` after the website has stopped and before the new version starts.

.. note::

   The copy is skipped when ``PYP_BACKUP_DB=false``, when there is not enough free space, or when the database is larger than ``PYP_BACKUP_DB_MAX_GB`` (50 by default) and nobody is at a terminal to accept it. In that last case, run ``nextpyp backup-db`` first.

If the new version doesn't work out, you can put the upgrade's copy back:

.. code-block:: shell

   nextpyp rollback --with-db
   nextpyp rollback --accept-migrated-db

``--with-db`` puts ``local/db.previous-<old-version>`` back as ``local/db`` and moves the database written by the newer version aside to ``local/db.failed-<version>-<timestamp>``, so nothing is thrown away.

.. warning::

   With no snapshot, rollback refuses until you pass ``--accept-migrated-db``. That option restores the program files and leaves the current database as it is, which may already have been migrated by the newer version.

See :doc:`upgrade` for the rest of the rollback story.


What else to keep
-----------------

A database copy is enough to return to the previous version on the same machine. If you want a copy of the whole install, you'll need these too:

- ``config.toml`` in the shared exec directory
- ``installed.toml`` in the install directory
- ``nextPYP.sif`` and ``containers/pyp-<version>.sif``
- the shared data directory, which holds project files

.. note::

   The paths inside ``config.toml`` are absolute, and ``installed.toml`` is read first, so a move has to change both. If you're copying the install to a new machine, follow :doc:`move-server`.
