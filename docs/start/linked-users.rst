========================
Run jobs as each OS user
========================

On an administrator install, you can connect nextPYP user accounts to operating-system users. When a connected user runs a job:

* The job processes run as that operating-system user, rather than the service account.
* The files created by the job are owned by that user, rather than the service account.
* The user's jobs respect any resource quota system your computing center has for that user, like filesystem storage limits or SLURM resource privileges.
* File sharing between users is controlled by the filesystem, rather than nextPYP configuration, so people can be prevented from reading each others' files when browsing the filesystem directly.

A regular-account install cannot do this: the website already runs as your login, and the helper and sudoers rule are only installed by a root run.


What to put in place
--------------------

A new install has ``web.userSwitch = "sudo"``. The service account runs one helper program, ``/usr/libexec/nextpyp/user-processor``, through ``sudo`` as the target user. ``/etc/sudoers.d/nextpyp`` allows exactly that: one program, one invoking account, as members of one group (``web.usersGroup``, ``nextpyp-users`` by default). The helper is owned by root, is not setuid, and refuses to run as root or as a system account. The same three files are needed on every SLURM login node, because ``sbatch`` runs there. Compute nodes do not need them. An older install uses a setuid copy per user under ``shared/user-processors``; ``nextpyp migrate-user-switch`` moves it to sudo.

Which account does what is tabulated on :doc:`security`.

#. **Install the helper, the group, and the sudoers drop-in.**

   The exact files are on :doc:`/reference/hpc-request`, which is written to be handed to the cluster administrators for the login nodes. An administrator ``./install`` applies these three steps on the web server itself, after the systemd units are in place; its transcript shows them as ``[root]`` lines, and ``sudo nextpyp doctor`` reports if any is missing. The operating-system accounts to be linked must resolve on the web server (``id <username>`` works there) as well as on the login nodes, with the same UIDs.

#. **Let the website become that operating-system user.**

   While logged into the web server, run:

   .. code-block:: bash

     sudo nextpyp user-add <username>

   where ``<username>`` is the operating system user (not the nextPYP user). When the users group is local, this adds the person to it; a directory group is edited in the directory instead, and the command says so. It then runs ``sudo -n -u <username> /usr/libexec/nextpyp/user-processor --expect-uid <uid> check`` on the web server and prints any PAM or sudoers denial as sudo wrote it. The Admin :bdg-primary:`Check` button in the next step repeats that check per login address.

   ``user-add`` refuses when that person cannot open the shared data folder: ``ERROR: alice cannot open /data/shared.`` On an older setuid install it also refuses a shared folder mounted ``nosuid``: ``ERROR: /data/shared is mounted nosuid``, because a setuid helper there would not switch users. See :doc:`troubleshooting</help/troubleshooting>`.

   ``sudo nextpyp user-remove <username>`` takes the person out of the group again (and on a setuid install removes their helper copy).

#. **Link the nextPYP user to the operating-system user.**

   In nextPYP, on the :doc:`administration page</reference/admin>`, go to the "Users" tab. Pick a user you'd like to associate with an operating system user and edit that user. In the "OS Username" box, enter the name of the operating system username and then click :bdg-primary:`Check`.

   If the helper is missing, has the wrong ownership, or sudo refuses the switch, on the web server or on a login node, the check fails and the UI says which host and why. Otherwise, the check passes:

   .. figure:: ../images/user_processor_check_pass.webp
     :height: 400
     :align: center

     The edit user panel showing a successful ``user-processor`` executable check.

   Click :bdg-primary:`Save` to save your changes. The association takes effect **the next time that user creates a project**.

   .. warning::

     Operating system user changes cannot be applied to existing projects for the user, because those files were already created under a different owner.

   To break the association, remove the username from the "OS Username" box and :bdg-primary:`Save`. That also takes effect the next time the user creates a new project.
