==============
Manual install
==============

Pass ``PYP_USER``, ``PYP_STORAGE``, and the cluster folders on the command line when you already know them. The download, and the workstation and cluster settings, are the **I'm using an administrator account** tab on :doc:`install-wizard`. The regular-account steps are the other tab on that page.

``PYP_CREATE=true`` creates a storage folder that is not there yet. A folder on a disk smaller than the installer's minimum is refused until you set ``PYP_HERE_OK=true`` for the install directory or ``PYP_STORAGE_OK=true`` for the storage directory.

When ``./install`` finishes, :doc:`verify the install <verify>`.
