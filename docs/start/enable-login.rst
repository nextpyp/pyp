=====================
Enable multiple users
=====================

The :doc:`base installation instructions </start/install-web>` install a complete working application for
a single person.

If, after you've installed the base application, you want to allow multiple people to access it,
these instructions will show you how to enable login accounts.


Step 1: Configuration
---------------------

In the ``config.toml`` file in your installation folder,
change the ``web.auth`` setting from ``none`` to ``login``.

.. code-block:: toml

    [web]
    auth = 'login'

After making changes to your configuration file, restart the application.
``nextpyp restart`` checks the configuration first and leaves the website running if the check fails.

.. code-block:: bash

   nextpyp restart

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

Connecting a ``nextPYP`` user to an operating system user requires an administrator to perform a couple steps:

#. Let the website become that operating-system user.

   ``nextpyp user-add <username>`` adds the person to the users group when that group is local, then runs
   ``sudo -n -u <username> /usr/libexec/nextpyp/user-processor --expect-uid <uid> check`` on the web host and
   on each login node. A PAM denial is printed as sudo wrote it. A directory group is not edited here; the
   command says where to add the person. The Admin Check button reports the same failure per login address.
   An older setuid install still creates ``shared/user-processors/user-processor-<username>``.
   ``nextpyp migrate-user-switch`` moves that install to sudo and deletes the copies only after the checks pass.

   While logged into the machine where ``nextPYP`` is installed, run:

   .. code-block:: bash

     sudo nextpyp user-add <username>

   where ``<username>`` is the name of the operating system user (not the ``nextPYP`` user).

   ``user-add`` refuses when that person cannot open the shared data folder. The message is ``ERROR: alice cannot open /data/shared.`` It also refuses when that folder is mounted ``nosuid``: ``ERROR: /data/shared is mounted nosuid``. A setuid helper there would not switch users. See :doc:`troubleshooting</help/troubleshooting>`.

   Similarly, you can remove a ``user-processor`` executable with the comnand:

   .. code-block:: bash

     sudo nextpyp user-remove <username>

#. Configure the ``nextPYP`` user to use the new executable.

   In ``nextPYP``, on the :doc:`administration page</reference/admin>`, go to the "Users" tab. Pick a user you'd like to associate with
   an operating system user and edit that user. In the "OS Username" box, enter the name of the operating
   system username and then click :bdg-primary:`Check`.

   If the ``user-processor`` executable file does not exist or not have the right filesystem settings,
   the check will fail and the UI will display detailed reasons why.
   Otherwise, the check will pass. For a passed check, your screen should look similar to the following:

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
