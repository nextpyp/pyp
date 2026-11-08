=====================
Enable multiple users
=====================

The :doc:`base installation instructions </start/install-web>` install a complete working application for
a single person.

If, after you've installed the base application, you want to allow multiple people to access it,
these instructions will show you how to enable login accounts.


Step 1: Configuration
---------------------

A wizard install already uses login mode, and so does a command-line install that set ``PYP_AUTH=login``. ``nextpyp config get web.auth`` shows the current mode. If it is ``none``, change it to ``login`` and restart. Use ``sudo`` on an administrator install, or ``./nextpyp`` from the install folder on a regular-account install.

.. code-block:: bash

   sudo nextpyp config set web.auth login
   sudo nextpyp restart

``nextpyp restart`` checks the configuration first and leaves the website running if the check fails.

``reverse-proxy`` is the other login mode. The website then trusts the user header only from ``web.trustedProxies``. That list and the doctor warning are on :doc:`enable-remote-access`.


Step 2: Setup
-------------

When in ``login`` mode, the application will require some first-time setup to create
the first administrator account.

Open the application website in your browser. Then change the url in the address bar
by replacing the ``/#/dashboard`` part (the **Projects** homepage; the route is still ``/dashboard``)
with ``/#/admin``. This will load the hidden administration page.

For example, if you access the website at the url ``https://nextpyp.myorganization.org``, then the URL
for the administrator page will be ``https://nextpyp.myorganization.org/#/admin``.

Once on the page, you will be greeted with a page like the following.

.. figure:: ../images/first_time_setup.webp

Fill out the form, click :bdg-primary:`Create Administrator`, and you'll make the first administrator account.

.. tip::

  See the :doc:`Administration</reference/admin>` section for information on how to create and manage users and groups in ``nextPYP``.

From now on, to access the website, you'll need to login with your account name and password.


Optional: Connect nextPYP users to Operating System users
---------------------------------------------------------

Starting with v0.7.0, ``nextPYP`` allows you to connect user accounts to the operating system.
When a connected user runs a job in ``nextPYP``:

* The job processes will run as the connected operating system user, rather than the service account.
* The files created by the job will be owned by the operating system user, rather than the service account.
* The user's jobs will respect any resource quota system that your computing center may have in place for that user,
  like filesystem storage limits, or SLURM resource privileges.
* File sharing between users will be controlled by the filesystem configuration, rather than ``nextPYP`` configuration,
  so it will be possible to prevent users from accessing each others files when browsing the filesystem directly.

This needs three things in place, then one command per person.

**How it works.** A new install has ``web.userSwitch = "sudo"``. The service account runs one helper program, ``/usr/libexec/nextpyp/user-processor``, through ``sudo`` as the target user. ``/etc/sudoers.d/nextpyp`` allows exactly that: one program, one invoking account, as members of one group (``web.usersGroup``, ``nextpyp-users`` by default). The helper is owned by root, is not setuid, and refuses to run as root or as a system account. The same three files are needed on every SLURM login node, because ``sbatch`` runs there. Compute nodes do not need them. An older install uses a setuid copy per user under ``shared/user-processors``; ``nextpyp migrate-user-switch`` moves it to sudo.

#. **Install the helper, the group, and the sudoers drop-in.**

   The exact files are on :doc:`/reference/hpc-request`, which is written to be handed to the cluster administrators for the login nodes. An administrator ``./install`` applies these three steps on the web server itself, after the systemd units are in place; its transcript shows them as ``[root]`` lines, and ``sudo nextpyp doctor`` reports if any is missing. A user-mode install cannot, so there they are installed by hand with the same commands. The operating-system accounts to be linked must resolve on the web server (``id <username>`` works there) as well as on the login nodes, with the same UIDs.

#. **Let the website become that operating-system user.**

   While logged into the web server, run:

   .. code-block:: bash

     sudo nextpyp user-add <username>

   where ``<username>`` is the operating system user (not the ``nextPYP`` user). When the users group is local, this adds the person to it; a directory group is edited in the directory instead, and the command says so. It then runs ``sudo -n -u <username> /usr/libexec/nextpyp/user-processor --expect-uid <uid> check`` on the web server and prints any PAM or sudoers denial as sudo wrote it. The Admin :bdg-primary:`Check` button in the next step repeats that check per login address.

   ``user-add`` refuses when that person cannot open the shared data folder: ``ERROR: alice cannot open /data/shared.`` On an older setuid install it also refuses a shared folder mounted ``nosuid``: ``ERROR: /data/shared is mounted nosuid``, because a setuid helper there would not switch users. See :doc:`troubleshooting</help/troubleshooting>`.

   ``sudo nextpyp user-remove <username>`` takes the person out of the group again (and on a setuid install removes their helper copy).

#. **Link the nextPYP user to the operating-system user.**

   In ``nextPYP``, on the :doc:`administration page</reference/admin>`, go to the "Users" tab. Pick a user you'd like to associate with
   an operating system user and edit that user. In the "OS Username" box, enter the name of the operating
   system username and then click :bdg-primary:`Check`.

   If the helper is missing, has the wrong ownership, or sudo refuses the switch, on the web server or on a login node,
   the check fails and the UI says which host and why.
   Otherwise, the check passes. For a passed check, your screen should look similar to the following:

   .. figure:: ../images/user_processor_check_pass.webp
     :height: 400
     :align: center

     The edit user panel showing a successful ``user-processor`` executable check.

   Click :bdg-primary:`Save` to save your changes to the user.
   Once saved, the association between two user accounts is complete.
   The new account settings will take effect **the next time that user creates a project**.

   .. warning::

     Unfortunately, operating system user changes cannot be retroactively applied to any existing projects for the user,
     since the files in an existing project have already been created.

   To break the association between a ``nextPYP`` user and an operating system user, remove the username
   from the "OS Username" box and :bdg-primary:`Save` your changes. Again, the account (dis)association will only
   take effect the next time that user creates a new project.


Reverse proxy and the compute RPC
---------------------------------

``web.auth = "reverse-proxy"`` trusts ``web.authHeader`` (``X-userid`` unless you change it) only from ``web.trustedProxies``. Compute jobs call the website at ``/pyp``. That path uses its own token, not the browser login. The proxy must forward ``/pyp`` without an interactive login page.

The proxy must also drop any ``X-userid`` header the browser sent, and then set the header itself. A client that is allowed to supply the header can choose which account it uses.

.. code-block:: nginx

   location /pyp {
       proxy_pass http://127.0.0.1:8080;
       proxy_set_header X-userid "";
   }

   location / {
       proxy_pass http://127.0.0.1:8080;
       proxy_set_header X-userid $remote_user;
   }

.. code-block:: apache

   <Location /pyp>
       ProxyPass http://127.0.0.1:8080/pyp
       RequestHeader unset X-userid
   </Location>

   <Location />
       ProxyPass http://127.0.0.1:8080/
       RequestHeader set X-userid expr=%{REMOTE_USER}
   </Location>

Getting help
------------

Getting ``nextPYP`` installed and working correctly can be tricky sometimes,
especially since everyone's needs are just a little different.
We've done our best to build an install process that's flexible enough to work in many different environments,
but sometimes things still might not work out perfectly.

If you have questions, need clarification on any of the installation options, or are just looking for a little
help getting through the installation, don't hesitate to reach out using one of the options listed in the :doc:`Getting help</help/known-issues>` section.
