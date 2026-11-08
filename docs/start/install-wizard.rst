===============
With the wizard
===============

On a terminal, ``./install`` asks a short list of questions and saves the answers. Use this when you would rather answer those questions than install a package or pass every folder on the command line. To set every path yourself, see :doc:`install-manual`. A machine without internet access uses a folder of release files instead of the download. See :doc:`install-offline`. Prerequisites, including a current browser, are on :doc:`install-web`.

Download and run
----------------

Create the folder where ``nextPYP`` will be installed.
The location can be anywhere you have write access and also has lots of free space available.
You'll probably want at least one terabyte to start. Assuming you have a generous storage quota in
your home folder, try ``~/nextPYP``:

.. code-block:: bash

   cd ~/
   mkdir nextPYP
   cd nextPYP

Then, download the installation script:

.. code-block:: bash

   wget https://nextpyp.app/files/pyp/latest/install

Feel free to inspect the installation script. It's meant to be fairly readable. Once you're confident that
it does what you want, mark it executable:

.. code-block:: bash

   chmod u+x install

Finally, run the installation script to install ``nextPYP``:

.. code-block:: bash

   ./install

The install script will download the rest of the needed software components and set them up.
Total download sizes are in the tens of gigabytes, so on a fast internet connection,
the installation script would need at least a few minutes to finish.

``PYP_CREATE=true`` creates a storage folder that is not there yet. A folder on a disk smaller than the installer's minimum is refused until you set ``PYP_HERE_OK=true`` for the install directory or ``PYP_STORAGE_OK=true`` for the storage directory.

Settings
--------

On a terminal, with none of these settings already set, ``./install`` asks a short list of questions. ``./install --yes`` accepts the defaults. ``./install --non-interactive`` never asks. ``PYP_NONINTERACTIVE=1`` does the same. ``PYP_PROFILE=workstation`` or ``PYP_PROFILE=cluster`` selects the preset. ``PYP_YES=1`` accepts the defaults.

The first question is the install directory.

``PYP_INSTALL_DIR``
    Default ``/opt/nextpyp``. A folder under Downloads or ``/tmp`` is named as not permanent.

``PYP_STORAGE``
    The workstation data disk.

``PYP_BINDS``
    A colon-separated list of data folders (``pyp.binds``).

``PYP_REMOTE``
    ``true`` listens on the network and requires ``PYP_AUTH=login`` unless ``PYP_REMOTE_UNAUTHENTICATED_OK=true``.

``PYP_AUTH``
    ``none``, ``login``, or ``reverse-proxy``.

``PYP_WEBHOST``
    The URL the cluster uses.

``PYP_DOMAIN``
    Installs the HTTPS proxy and opens ports 80 and 443.

``PYP_SLURM_HOST`` and ``PYP_SLURM_PATH``
    Configure SLURM.

``PYP_SLURM_LOCAL``
    ``true`` means this machine is the controller, so no SSH key is generated.

``PYP_QUEUES`` and ``PYP_GPU_QUEUES``
    Colon-separated partition names.

``PYP_FETCH``
    ``background`` starts the website before the compute container finishes and enables the download unit. ``foreground`` waits for that download. A fresh interactive install uses the background download.

``PYP_MIRROR``
    An alternate file server with the same layout.

``PYP_DOWNLOAD_LIMIT``
    Passed to wget as ``--limit-rate``.

``PYP_SUDO``
    ``doas`` uses doas wherever the installer would call sudo.

``PYP_USER_SERVICE``
    ``true`` installs a systemd user unit and enables linger.

``PYP_CONTAINER_SOURCE``
    An existing ``pyp.sif`` to adopt.

``PYP_CLI_SHARE``
    ``true`` points a CLI install at the web copy.

``PYP_WEB_INSTALL``
    The web install a CLI install should share.

Confirmed answers are saved in ``.wizard.env`` in the directory where ``./install`` was started. The next ``./install`` uses those answers and does not ask again. ``./install --interactive`` asks again, with the saved answers as the defaults. A setting given on the command line wins over the saved file.

When ``./install`` finishes, check the website and bind your data folders. Both are on :doc:`install-web`.
