==============
Manual install
==============

Pass ``PYP_USER``, ``PYP_STORAGE``, and the cluster folders on the command line when you already know them. ``./install`` can ask for the same settings instead: see :doc:`install-wizard`. A machine without internet access uses a folder of release files instead of the download. See :doc:`install-offline`. Prerequisites, including the service account, are on :doc:`install-web`.

``PYP_CREATE=true`` creates a storage folder that is not there yet. A folder on a disk smaller than the installer's minimum is refused until you set ``PYP_HERE_OK=true`` for the install directory or ``PYP_STORAGE_OK=true`` for the storage directory.

First, create the folder where ``nextPYP`` will be installed. This folder should be on the local
filesystem of the web server machine. Something like ``/opt/nextPYP`` works well.

This folder won't need huge amounts of free space, but you'll need at least a few hundred megabytes or so
for the executable files.

.. warning::

   While you can install ``nextPYP`` to a networked folder, doing so often comes with performance penalties,
   since reading files from remote folders can be much slower than a local folder. For the best performance,
   install ``nextPYP`` to a folder in the web server's local filesystem. A good choice is ``/opt`` which is
   traditionally used in Linux for optional software.

This folder should be owned by `root` or your administrator account.
The installation folder should *not* be owned (or be writatble by) by the service account,
for security reasons.

Navigate to the folder in a shell session:

.. code-block:: bash

   sudo mkdir -p /opt/nextPYP
   cd /opt/nextPYP

Then, download the installation script:

.. code-block:: bash

   sudo wget https://nextpyp.app/files/pyp/latest/install

.. note::

   Other versions can be installed by downloading an installation script by its version number.
   In the URL above, replace ``latest`` with the desired version number.
   For example, if you wanted to specifically install version ``0.5.0``, you would download the
   installation script at ``https://nextpyp.app/files/pyp/0.5.0/install``.

Feel free to inspect the installation script. It's meant to be fairly readable. Once you're confident that
it does what you want, mark it executable:

.. code-block:: bash

   sudo chmod u+x install

The installation script has a few different settings, configured as environment variables, to handle different
needs during installation. Choose the scenario below that describes your computing hardware to
explain the settings you'll need for installation.

.. tab-set::
   :sync-group: install_web_hardware

   .. tab-item:: Desktop workstation
      :sync: workstation

      To install on a typical workstation, you'll need to set the ``PYP_USER`` and ``PYP_STORAGE`` settings.

      * ``PYP_USER``
          The name of the service account from :ref:`the prerequisites <prerequisites>`, probably ``nextpyp``.

      * ``PYP_STORAGE``
          This folder will be used to hold all of nextPYP's data files and requires a lot of storage space.
          Set this setting to a folder on storage device with at least a terabyte of capacity.
          Ideally, this storage device is a large-capacity SSD or hard drive that is attached directly to your
          workstation and mounted in the local filesystem.

          This folder should exist, but it should be empty before installation. The installer will create
          subfolders in this folder to hold different kinds of data.

          The folder path might look something like: ``/large-storage/nextpyp``.

          Finally, the folder should be owned by ``root``. If it doesn't exist already, you can create it with:

          .. code-block:: bash

             sudo mkdir -p "/large-storage/nextpyp"

      Once you've decided what values to use for these settings, run the installer like this:

      .. code-block:: bash

         sudo PYP_USER="service_acct" PYP_STORAGE="/large-storage/nextpyp" ./install

   .. tab-item:: Compute cluster
      :sync: cluster

      For a cluster installation, there are several required settings, and a few optional ones.
      They're all described in detail below.

      * ``PYP_USER`` (required)
          The name of the service account. The service account should be an unprivileged user for security reasons.
          This user should also have read and write access to any filesystems shared with the cluster.

      * ``PYP_GROUP`` (optional)
          The group of the service account. By default, the installer will try using a group with the same name as the
          account. If the installer fails with an error like: ``$username is not a valid group``, then you'll need to
          set ``PYP_GROUP`` explicitly: eg, ``PYP_GROUP=services``

      * ``PYP_LOCAL`` (optional)
          The local folder holds mainly the nextPYP database files, so it should be in fast local
          storage. A storage device like an NVME or an SSD is ideal here.

          Without this setting, the installer will place the local folder under the installation folder.
          If the storage device serving your installation folder has at least a hundred gigabytes of space,
          the default is probably fine.

          If not, then you'll want to set this setting to a folder with more space.
          In that case, set ``PYP_LOCAL`` to a folder that already exists and is owned
          by the service account, eg, ``PYP_LOCAL="/nvme/nextPYP"``.

      * ``PYP_SHARED_DATA`` (required)
          This folder holds all the data that is shared between the web server and the compute nodes in the cluster.
          Set this setting to a folder on your networked filesystem (e.g., NFS) that has lots of free space --
          at least a few terabytes. Over time, this folder can grow very large --
          potentially tens or hundreds of terabytes, or even more.

          This folder should already exist and by owned by the service account,
          eg, ``PYP_SHARED_DATA="/nfs/users/service_acct/nextPYP/data"``.

      * ``PYP_SHARED_EXEC`` (required)
          This folder holds executable files and configuration shared between the web server and the compute nodes.

          This folder should already exist and be owned by an administrator account, *not* the service account.
          The service account should have read-only access to this folder. For security, the service account must *not*
          have write access to the executable and configuration files here.

          Pick a folder on your networked filesystem that already exists and has at least a few tens of gigabytes
          of space, eg, ``PYP_SHARED_EXEC="/nfs/nextPYP/exec"``. The executable files stored here are container images
          which can get pretty big.

      * ``PYP_SCRATCH`` (required)
          This folder holds temporary data for computations on the compute nodes. It should be hosted on fast local
          storage devices like NVME drives or SSDs *on each compute node, not networked storage*.
          The web server has no need to access this folder.

          This folder should have hundreds of gigabytes of free space.

          .. warning::

             On many systems, ``/tmp`` may not be large enough. If you want to use ``/tmp`` as scratch,
             verify it has enough space first.

          This folder should already exist and be writable by the service account,
          eg, ``PYP_SCRATCH=/scratch/nextPYP``

      Choose the settings according to your needs and then send them as environment variables to the installer.
      For example, setting a couple of the settings for the installer would look like this:

      .. code-block:: bash

         sudo PYP_USER="service_acct" PYP_SHARED_DATA="/nfs/nextPYP/data" ./install

      .. note::

         Create any folders referenced by the installation settings before running the installer.
         The installer will not create these folders for you.

The install script will download the rest of the needed software components and set them up.
Total download sizes are in the tens of gigabytes, so on a fast internet connection,
the installation script would need at least a few minutes to finish.

When ``./install`` finishes, check the website and bind your data folders. Both are on :doc:`install-web`.
