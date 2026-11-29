:orphan:

==================================
Installing without internet access
==================================

.. note::

   This page is temporarily unpublished. The offline install path is not listed on Get started.

Use this when the machine that will run nextPYP is air-gapped, or otherwise cannot reach the release server. Prerequisites are on :doc:`install`. That machine does not download ``./install``. The release tarball already contains it.

Build the bundle on a connected machine
---------------------------------------

On a machine that can reach the release server, ``scripts/release-bundle.sh`` writes ``nextpyp-<version>-dist.tar.gz`` beside a release directory. The tarball holds:

* the installer
* ``nextPYP.sif``
* the programs
* PYP's code (``pyp-code.tar.gz``)
* the workflows
* ``default.peb``
* ``SHA256SUMS``

``pyp.sif`` is **not** inside the tarball, so don't forget it. Download it on that connected machine, put it next to the tarball, and carry both to the offline machine. Unpacking does not expand a 40 GB container.

On the offline machine
----------------------

#. Unpack the tarball.
#. Put ``pyp.sif`` beside the unpacked files.
#. Run the ``./install`` that came out of the tarball:

   .. code-block:: shell

      ./install --verify-dist
      PYP_DIST=/path/to/unpacked ./install

``--verify-dist`` checks every file ``SHA256SUMS`` names and changes nothing. A missing or altered file is refused. After the check, point the installer at that folder; it does not contact the release server:

.. code-block:: shell

   PYP_DIST=/path/to/release ./install

``PYP_DIST`` is a ``PYP_*`` setting, so it turns the wizard's questions off. Either:

* pass the other settings on the command line (``PYP_AUTH=login``, ``PYP_FETCH=background``, ``PYP_CREATE=true``, and the folders), as described in :ref:`install-command-line`, or
* add ``--interactive`` to be asked.

.. note::

   Apptainer cannot be downloaded on this machine; ``PYP_INSTALL_DEPS`` does not help here, so install Apptainer first. An install from ``PYP_DIST`` records ``version = "testing"`` in ``installed.toml`` rather than the release number.

What ``PYP_DIST`` expects
-------------------------

``PYP_DIST`` must be a directory. If it is missing, the installer prints ``Folder not found:`` and the path. The same variable works for ``nextpyp upgrade``. It is a one-time folder and is not written into ``install.env``.

Every file named in ``SHA256SUMS`` is installed, including a workflow that is not in the built-in list. A copy that was stopped continues on the next run.

The folder needs every file that ``SHA256SUMS`` lists, with ``pyp.sif`` beside the others. The bundle made by ``scripts/release-bundle.sh`` holds exactly those, minus ``pyp.sif``. The ones you will recognise:

- ``install``, ``install-cli`` and ``uninstall`` (short scripts)
- ``lib/nextpyp-core`` (the ``nextpyp`` program, which does the work) and ``nextpyp`` (the script that runs it)
- ``nextPYP.sif``, ``host-processor``, ``user-processor``
- ``workflows/``, ``templates/`` and ``cli/``
- ``SHA256SUMS`` and ``SHA256SUMS.asc``

``./install`` checks the program against the hash stamped into ``./install``, and the program checks every file against ``SHA256SUMS`` and the signature before anything is installed, so a file missing from the folder stops the install before it changes the machine. ``lib/nextpyp-core verify-dist <folder>`` runs the same check by itself. The key is inside the program; no keyring file is needed. See :doc:`security`.

With ``PYP_DIST`` the compute container is copied during the install, whatever ``PYP_FETCH`` says: a download service started later would not know where the folder is.

Proxies and services
--------------------

If the machine uses a proxy for anything else, ``http_proxy`` and ``https_proxy`` from the environment are saved in ``install.env`` so later commands can read them. An install from ``PYP_DIST`` does not need them. ``PYP_WWW`` is the base URL of a version's files. The default is ``https://nextpyp.app/files/pyp/`` plus the version.

The ``nextPYP`` service and ``nextPYP-fetch`` load that file with ``EnvironmentFile=-``. A systemd service does not inherit the shell, and the leading hyphen means a missing file does not stop the service. The installer writes the file before it starts ``nextPYP``. It writes ``nextPYP-fetch`` and does not start it.

When ``./install`` finishes, continue with steps 4 and 5 on :doc:`install`.
