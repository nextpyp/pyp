========================
Run jobs as each OS user
========================

On an administrator install, you can connect nextPYP user accounts to operating-system users. When a connected user runs a job:

* The job processes run as that operating-system user, rather than the service account.
* The files created by the job are owned by that user, rather than the service account.
* The user's jobs respect any resource quota system your computing center has for that user, like filesystem storage limits or SLURM resource privileges.
* File sharing between users is controlled by the filesystem, rather than nextPYP configuration, so people can be prevented from reading each others' files when browsing the filesystem directly.

A regular-account install cannot do this: the website already runs as your login, and the helper and sudoers rule are only installed by a root run.


How the website becomes that user
---------------------------------

Three backends are available. ``web.userSwitch`` chooses the one on the web host (``setuid`` or ``sudo``). ``slurm.userSwitch`` chooses the one on hosts behind ``slurm.host`` (``setuid``, ``sudo``, or ``sshkey``). When ``slurm.userSwitch`` is unset, it follows ``web.userSwitch``. Which account does what is tabulated on :doc:`security`.

**setuid** (default)
  A per-user copy of ``user-processor`` lives under ``shared/user-processors``, owned by that person, with the setuid bit. The service account runs that copy and becomes the person. No sudoers rule is needed. The shared data folder must not be mounted ``nosuid``. On a cluster, login nodes use the same copies when they see the same shared folder. This is the mode nextPYP used for linked users before the sudo backend, and the one to keep unless your site forbids setuid on that filesystem.

**sudo**
  One root-owned helper at ``/usr/libexec/nextpyp/user-processor`` is run through ``sudo -u <user>``. ``/etc/sudoers.d/nextpyp`` allows the service account to run exactly that program as members of ``web.usersGroup`` (``nextpyp-users`` by default). The helper is not setuid, so a shared folder mounted ``nosuid`` is fine. Every SLURM login node needs the same three files; see :doc:`/reference/hpc-request`. Compute nodes do not.

**sshkey** (login nodes only)
  Set ``slurm.userSwitch = "sshkey"``. The web host stays on setuid or sudo. On the login node, SSH as the linked person runs the helper through an ``authorized_keys`` forced command. Per-user keys live under ``shared/os-users/<user>/``. The administration page and the user's own account page show the line to append to that person's ``~/.ssh/authorized_keys``. Install ``/usr/libexec/nextpyp/user-processor`` on each login node; the sudoers drop-in and users group are not used for this backend.

A new install writes ``web.userSwitch = "setuid"`` when ``PYP_USER_SWITCH`` is unset. To choose explicitly at install time:

.. code-block:: bash

  PYP_USER_SWITCH=setuid ./install
  PYP_USER_SWITCH=sudo ./install

Afterwards, ``sudo nextpyp config set web.userSwitch setuid`` (or ``sudo``) updates the key; restart the website after changing it. ``nextpyp migrate-user-switch`` moves an existing setuid install to sudo. To go back to setuid, set the key and run ``user-add`` again for each person.


Add each person
---------------

#. **Prepare the host for the mode you chose.**

   **setuid.** Confirm the shared data folder is not mounted ``nosuid``. An administrator install already created ``shared/user-processors`` with the right ownership. On a cluster, every login node must see that same folder. The operating-system accounts to be linked must resolve on the web server (``id <username>`` works there) as well as on the login nodes, with the same UIDs.

   **sudo.** Install the helper, the group, and the sudoers drop-in on the web server and on every SLURM login node. An administrator ``./install`` with ``web.userSwitch = "sudo"`` does the web server after the systemd units are in place; its transcript shows those steps as ``[root]`` lines, and ``sudo nextpyp doctor`` reports if any is missing. For login nodes that are not the web host, use :doc:`/reference/hpc-request`.

   **sshkey.** Keep setuid or sudo on the web host. Install the helper on every login node (the ``nextpyp-login`` package, ``sudo nextpyp install-login-node``, or by hand). Set ``slurm.userSwitch`` to ``sshkey`` with ``nextpyp config set`` or ``nextpyp config edit``.

#. **Let the website become that operating-system user.**

   While logged into the web server, run:

   .. code-block:: bash

     sudo nextpyp user-add <username>

   where ``<username>`` is the operating system user (not the nextPYP user).

   On a **setuid** install this creates ``shared/user-processors/user-processor-<username>`` with the setuid bit, then proves the switch with ``--expect-uid``. On a **sudo** install it adds the person to ``web.usersGroup`` when that group is local (a directory group is edited in the directory instead, and the command says so), then runs ``sudo -n -u <username> /usr/libexec/nextpyp/user-processor --expect-uid <uid> check`` and prints any PAM or sudoers denial as sudo wrote it. The Admin :bdg-primary:`Check` button in the next step repeats that check per login address.

   ``user-add`` refuses when that person cannot open the shared data folder: ``ERROR: alice cannot open /data/shared.`` On a setuid install it also refuses a shared folder mounted ``nosuid``: ``ERROR: /data/shared is mounted nosuid``, because a setuid helper there would not switch users. See :doc:`troubleshooting</help/troubleshooting>`.

   ``sudo nextpyp user-remove <username>`` undoes the add (and on a setuid install removes their helper copy).

#. **Link the nextPYP user to the operating-system user.**

   In nextPYP, on the :doc:`administration page</reference/admin>`, go to the "Users" tab. Pick a user you'd like to associate with an operating system user and edit that user. In the "OS Username" box, enter the name of the operating system username and then click :bdg-primary:`Check`.

   If the helper is missing, has the wrong ownership, or the switch is refused, on the web server or on a login node, the check fails and the UI says which host and why. Otherwise, the check passes:

   .. figure:: ../images/user_processor_check_pass.webp
     :height: 400
     :align: center

     The edit user panel showing a successful ``user-processor`` executable check.

   Click :bdg-primary:`Save` to save your changes. The association takes effect **the next time that user creates a project**.

   .. warning::

     Operating system user changes cannot be applied to existing projects for the user, because those files were already created under a different owner.

   To break the association, remove the username from the "OS Username" box and :bdg-primary:`Save`. That also takes effect the next time the user creates a new project.

   For **sshkey** on the login node, open the linked user's account page (or the admin edit panel after the OS username is saved) and append the shown forced-command line to that person's ``~/.ssh/authorized_keys`` on each login host. Click :bdg-primary:`Check` again to verify.
