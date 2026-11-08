==================
Verify the install
==================

Once ``./install`` finishes, start the website, bind the data folders, and confirm which account does what.

Check the website
-----------------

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

To get nextPYP to see your data, you'll have to "bind" your data path(s) into the container's filesystem.
You can do this by adding your data folder paths to the nextPYP configuration file.

The installer created a configuration file for you called ``config.toml`` and there's a symlink to it in
your installation folder. The configuration file is written in a configuration language called TOML_.
TOML is pretty similar to JSON, if that's familiar to you, but TOML is a bit nicer to use for this kind of thing.

.. _TOML: https://toml.io/en/

To add (aka "bind") your data folders into nextPYP's container,
edit the ``config.toml`` file with your favorite text editor.
Under the ``[pyp]`` section of the configuration file, look for a line that looks like this:

.. code-block:: toml

    binds = []

In, TOML, ``[]`` is an empty array (or list), so by default the binds list is empty.
To bind your data folder(s), add the paths (as strings) to the list. That might look something like this:

.. code-block:: toml

    binds = ['/path/to/my/data']

Or this:

.. code-block:: toml

    binds = [
      '/big-storage/cryo-data',
      '/other-big-storage/cryo-data'
    ]

After making changes to your configuration file, restart the application to apply the changes.
``nextpyp restart`` checks the configuration first and leaves the website running if the check fails.

.. code-block:: bash

   nextpyp restart

There are many other configuration options beyond the ones described here.
See the :doc:`full documentation for the configuration file</reference/config>`
to learn about all of the other configurable settings.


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
  Follow these instructions to configure remote network access.

* :doc:`Enable multiple users </start/enable-login>`

  If you need to allow different people to use the application, but want them to have
  separate projects and storage locations, follow these instructions to set up multi-user mode.

* :doc:`Attach a SLURM cluster </start/attach-slurm>`

  For large processing jobs, using a compute cluster can speed up results significantly.
  These instructions show how to attach a SLURM cluster to your installation.
  If you installed ``nextPYP`` using the ``PYP_SHARED_DATA`` and ``PYP_SHARED_EXEC`` options,
  you'll want to follow this step to connect ``nextPYP`` to your SLURM cluster.
