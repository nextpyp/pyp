==================
Verify the install
==================

Every install ends here: ``./install`` from the wizard, the command line, Ansible, or a folder of release files, and a package install once ``sudo nextpyp configure`` has run. Check that the website answers, bind your data folders, then log in.

Which tab is mine?
------------------

A ``./install`` run as your own account, without ``sudo``, is the **regular user account** tab. ``./install`` run with ``sudo`` or as root, a package install, and an Ansible install are the **administrator account** tab.

On a regular-account install the ``nextpyp`` command is not on ``PATH``. Run it as ``./nextpyp`` from the install folder (``~/nextPYP`` in the examples), or by its full path. On an administrator install ``nextpyp`` is in ``/usr/bin``; run it with ``sudo``.

Check the website
-----------------

.. tab-set::
  :sync-group: install_web_user

  .. tab-item:: I'm using a regular user account
    :sync: user

    When you answered ``Y`` to *Start nextPYP when you log in*, the installer already started the website as a systemd user service. Check it:

    .. code-block:: bash

      systemctl --user status nextpyp

    ``Active: active (running)`` means it is up. Running ``./nextpyp start`` on a running install is harmless; it prints ``nextPYP is already running (pid N)`` and, on a terminal, waits for the website and prints ``Website is answering.`` and ``Open: http://127.0.0.1:8080/``.

    If you answered ``n``, or the service is not running, start it yourself from the install folder:

    .. code-block:: bash

      cd ~/nextPYP
      ./nextpyp start

    A successful start prints lines like these, then ``Website is answering.``:

    .. code-block:: text

      Reading config.toml using CLI tool ...
      Host Processor started pid=1291 (/home/alice/nextPYP/host-processor)
      Configuring environment ...
      Starting apptainer container ...
      INFO:    instance started successfully
      Website is answering.
      Open: http://127.0.0.1:8080/

    ``./nextpyp stop`` stops it. ``./nextpyp logs`` shows the website log, and ``journalctl --user -u nextpyp`` shows the service output.

  .. tab-item:: I'm using an administrator account
    :sync: admin

    The installer created a ``systemd`` service named ``nextPYP`` and started it. Check it with:

    .. code-block:: bash

      sudo systemctl status nextPYP

    ``Active: active (running)`` means it is up. The process list shows an Apptainer instance named ``nextPYP``, ``mongod`` (the database), and a ``java`` process (the website). ``sudo nextpyp start``, ``stop``, and ``restart`` control it; ``sudo nextpyp logs`` shows the website log, and ``sudo journalctl -u nextPYP`` shows the service output.

    On a package install, the service is enabled by ``sudo nextpyp configure``, not by the package itself.

Then test the website from the shell:

.. code-block:: bash

  wget http://localhost:8080 -O -

A working website answers ``HTTP request sent, awaiting response... 200 OK`` followed by a short HTML page whose title is ``nextPYP``. If you get ``Connection refused`` or an error page instead, the website did not start; see :doc:`troubleshooting</help/troubleshooting>` for where the logs are.

Log in
------

If you are sitting at the machine, or using a remote desktop, open http://localhost:8080 in a browser. Over SSH, the website is not reachable from your laptop yet: remote access is off by default. Either forward the port for now, ``ssh -L 8080:localhost:8080 <server>`` and then open http://localhost:8080 on your laptop, or :doc:`enable remote access <enable-remote-access>`.

A wizard install uses login mode. The first page you see creates the administrator account: fill in the form and click :bdg-primary:`Create Administrator`. A command-line install that did not set ``PYP_AUTH=login`` opens the website directly with no accounts; :doc:`enable-login` turns login on.

Bind your data folders
----------------------

nextPYP runs inside :term:`containers <container>`, which see only the folders they are given. Until you :term:`bind` your data folders, the website cannot see your microscope data, and the Projects page shows a banner saying no data folders are configured.

Add each folder with ``nextpyp config add``. The command checks the path, writes the ``pyp.binds`` setting, and tells you to restart.

.. tab-set::
  :sync-group: install_web_user

  .. tab-item:: I'm using a regular user account
    :sync: user

    .. code-block:: bash

       cd ~/nextPYP
       ./nextpyp config add pyp.binds /mnt/data/raw
       ./nextpyp config add pyp.binds /mnt/data/projects
       ./nextpyp restart

  .. tab-item:: I'm using an administrator account
    :sync: admin

    .. code-block:: bash

       sudo nextpyp config add pyp.binds /mnt/data/raw
       sudo nextpyp config add pyp.binds /mnt/data/projects
       sudo nextpyp restart

    The website and its jobs run as the :term:`service account`, so that account must be able to read the folders. A home folder on Ubuntu is mode ``750`` and is not readable by other accounts; keep data outside ``/home``, or open it with ``setfacl -m u:nextpyp:rx <folder>`` on each folder on the path.

Folders under ``/opt``, ``/usr``, ``/var``, ``/etc``, ``/srv``, ``/run``, and the other system directories are refused. ``nextpyp config get pyp.binds`` prints the list. ``nextpyp config remove pyp.binds /mnt/data/raw`` takes one folder back out.

``nextpyp configure`` asks for the data folders, remote access, and the authentication mode together, and writes a pending file. Nothing changes until you apply it:

.. code-block:: bash

   nextpyp configure
   nextpyp config apply
   nextpyp restart

On a package install, ``sudo nextpyp configure`` is the command that sets the storage folder and starts the website; it does not set ``pyp.binds``. Use ``sudo nextpyp config add`` for the data folders.

``nextpyp restart`` checks the configuration first and leaves the website running if the check fails. These commands edit ``config.toml`` for you. There are many other settings; see the :doc:`configuration file</reference/config>`.

Next steps
----------

The website is running on this machine, computing on this machine, and reachable from this machine. That is the complete install for one person at a workstation.

* :doc:`Follow a tutorial </tutorials/index>` to process a first dataset.
* :doc:`Operate </start/operate>` has the everyday commands: start, stop, restart, logs, and ``fetch-status`` for the compute-container download.
* :doc:`Enable remote access </start/enable-remote-access>` if you will use the website from another computer. Do this before attaching a SLURM cluster.
* :doc:`Attach a SLURM cluster </start/attach-slurm>` to run jobs on a cluster. If you installed with the cluster folders (``PYP_SHARED_DATA`` and ``PYP_SHARED_EXEC``), finish that page.
* :doc:`Enable multiple users </start/enable-login>` to give several people their own projects, and to run jobs as those people.

Which account owns what is described on :doc:`security`.
