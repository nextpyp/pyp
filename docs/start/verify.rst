==================
Verify the install
==================

Every install ends here: a package, or ``./install`` from the wizard, the command line, Ansible, or a folder of release files. Start the website, then bind the data folders.

Check the website
-----------------

A package install, and any ``./install`` run as root, uses the administrator tab. An install run as your own account uses the regular-account tab. Ansible follows whichever account ran the playbook.

.. tab-set::
  :sync-group: install_web_user

  .. tab-item:: I'm using a regular user account
    :sync: user

    Now that ``nextPYP`` is installed, you can start the service and see if it works.

    To start the ``nextPYP`` website, run:

    .. code-block:: bash

      ./nextpyp start

    If the startup process is successful, your console should show a message similar to:

    .. code-block::

      Reading config.toml using CLI tool ...
      Host Processor started pid=1291 (/media/micromon/run/host-processor)
      Configuring environment ...
      Starting singularity container ...
      INFO:    instance started successfully

    To stop the ``nextPYP`` website, run:

    .. code-block:: bash

      ./nextpyp stop

  .. tab-item:: I'm using an administrator account
    :sync: admin

    Among other things, the installer created a ``systemd`` deamon named ``nextPYP`` to start and stop the
    application automatically. The daemon should be running now. Check it with:

    .. code-block:: bash

      sudo systemctl status nextPYP

    If all went well, you should be greeted with a response similar to the following.

    .. code-block::

      ● nextPYP.service - nextPYP
        Loaded: loaded (/usr/lib/systemd/system/nextPYP.service; enabled; vendor preset: disabled)
        Active: active (running) since Thu 2022-08-11 10:14:57 EDT; 4h 5min ago
      Main PID: 2774 (starter-suid)
          Tasks: 91 (limit: 23650)
        Memory: 708.3M
        CGroup: /system.slice/nextPYP.service
                ├─2774 Singularity instance: nextpyp [nextPYP]
                ├─2775 sinit
                ├─2793 /bin/sh /.singularity.d/startscript
                ├─2796 /bin/sh /opt/micromon/init.sh
                ├─2802 /usr/bin/python2 /usr/bin/supervisord -c /etc/supervisor/supervisord.conf
                ├─2893 /bin/sh /opt/micromon/bin/micromon.sh
                ├─2894 /usr/bin/mongod --config /tmp/mongod.conf
                └─2895 java -Xmx2048M @bin/classpath.txt io.ktor.server.netty.EngineMain


You can test that the ``nextPYP`` website is running directly from the shell:

.. code-block:: bash

  wget http://localhost:8080 -O -

Executing this command should return a response like the following:

.. code-block::

    --2023-11-15 11:46:35--  http://localhost:8080/
    Resolving localhost (localhost)... ::1, 127.0.0.1
    Connecting to localhost (localhost)|::1|:8080... connected.
    HTTP request sent, awaiting response... 200 OK
    Length: 353 [text/html]
    Saving to: ‘STDOUT’

    -                                    0%[                                                                 ]       0  --.-KB/s               <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1, shrink-to-fit=no">
        <title>nextPYP</title>
        <link rel="icon" type="image/png" href="favicon.png">
        <script type="text/javascript" src="main.bundle.js"></script>
    </head>
    <body>
    <div id="mmapp"></div>
    </body>
    </html>
    -                                  100%[================================================================>]     353  --.-KB/s    in 0s

    2023-11-15 11:46:35 (47.7 MB/s) - written to stdout [353/353]

If you get errors instead of something similar to the responses above, then the application did not start up successfully.
You can look for clues as to what went wrong by checking the various log files.
See :doc:`troubleshooting</help/troubleshooting>` for more details.

If you're logged into the server locally (e.g., with a keyboard and a monitor or some kind of
remote desktop software like VNC), then you can visit the website in your browser now at http://localhost:8080.

.. note::

  If you're logged into the server remotely over SSH, you won't be able to visit the website in your browser just yet.
  Remote network access to the website is disabled by default.
  To enable remote access, head to `Next steps`_ once the website is up.


Bind your data folders
----------------------

nextPYP uses `containerization`_ technology to help keep the install process as simple as we can make it,
but that comes with some tradeoffs.
One tradeoff is that since containerized apps operate inside of an isolated virtual filesystem,
these apps can't see all of the files in your real filesystem by default.
Meaning, nextPYP won't be able to see your Cryo-EM/ET data by default either.

.. _containerization: https://en.wikipedia.org/wiki/Containerization_(computing)

To get nextPYP to see your data, add each folder with ``nextpyp config``. The command checks the path, writes ``pyp.binds``, and tells you to restart. Run it as the account that owns the install. A package install uses ``sudo``.

.. code-block:: bash

   nextpyp config add pyp.binds /big-storage/cryo-data
   nextpyp config add pyp.binds /other-big-storage/cryo-data
   nextpyp restart

``nextpyp config get pyp.binds`` prints the list. ``nextpyp config remove pyp.binds /big-storage/cryo-data`` takes one folder back out.

``nextpyp configure`` asks for the same folders, separated by colons, and writes a pending file. Nothing changes until you apply it:

.. code-block:: bash

   nextpyp configure
   nextpyp config apply
   nextpyp restart

On a package install, ``sudo nextpyp configure`` asks for the storage folder and writes ``/etc/nextpyp/install.env``. It does not set ``pyp.binds``. Use ``nextpyp config add`` for the data folders.

``nextpyp restart`` checks the configuration first and leaves the website running if the check fails. These commands edit ``config.toml``. You do not need to open that file. There are many other settings. See the :doc:`configuration file</reference/config>`.


Which user runs what
--------------------

Four accounts show up in an install. The administrator owns the program files. The service account runs the website.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Account
     - What it does
   * - Administrator
     - Owns ``nextPYP.sif``, ``nextpyp``, and the containers. Runs ``nextpyp upgrade``, ``rollback``, ``maintenance``, ``prune``, ``backup-db``, and ``doctor``. The name is recorded in ``installed.toml``. Anyone in ``PYP_ADMIN_GROUP`` can run those same commands.
   * - Service account
     - The systemd unit runs the website as this account. It owns ``local/`` (the database and the website logs) and the shared data folder. ``nextpyp start``, ``stop``, and ``restart`` also allow this account.
   * - Website user
     - Uses the website and owns their own projects. On a cluster, ``sudo nextpyp user-add <username>`` lets the website become that person. With ``web.userSwitch = "sudo"`` the switch is ``sudo`` to the user, and the helper is ``/usr/libexec/nextpyp/user-processor``. An older install uses a setuid copy under ``shared/user-processors`` until ``nextpyp migrate-user-switch``.
   * - Root
     - Creates the service account and the folders it must own, copies ``nextpyp`` into ``/usr/bin``, and writes the systemd unit. ``user-add``, ``user-remove``, and ``upgrade-users`` run as root. A direct root login is asked which everyday account should own the program files. See :doc:`security`.


Next steps
----------

You can start using the application right away. By default, it's installed in single-user mode,
runs computation jobs on the local server, and is only accessible locally. This is the simplest configuration
for the application, but you can enable other configurations using the linked instructions below.

* :doc:`Enable remote access</start/enable-remote-access>`

  If you're not logged into the server locally (e.g., with a keyboard and monitor or some kind of
  remote desktop software like VNC), then you'll need to enable remote access to use the website from the network.
  Follow these instructions to configure remote network access. Do this before attaching a SLURM cluster.

* :doc:`Attach a SLURM cluster </start/attach-slurm>`

  For large processing jobs, using a compute cluster can speed up results significantly.
  These instructions show how to attach a SLURM cluster to your installation.
  If you installed ``nextPYP`` using the ``PYP_SHARED_DATA`` and ``PYP_SHARED_EXEC`` options,
  you'll want to follow this step to connect ``nextPYP`` to your SLURM cluster.

* :doc:`Enable multiple users </start/enable-login>`

  If you need to allow different people to use the application, but want them to have
  separate projects and storage locations, follow these instructions to set up multi-user mode.
