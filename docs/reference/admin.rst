==============
Administration
==============

Open the administration page by clicking your account name in the upper-right corner of any ``nextPYP`` page,
then choosing :bdg-primary:`Administration`.

That link only appears if your user has administrative privileges.
If you do not see it, ask a ``nextPYP`` administrator for help.

.. tip::

  You can also jump straight there by editing the browser URL: replace everything from the first ``/`` onward with ``/#/admin``.

The admin page looks something like this:

.. figure:: ../images/reference_admin.webp

  The administration page.

From here you manage groups and users, edit cluster submission templates, run diagnostics, and inspect jobs.


Create a new group
------------------

.. nextpyp:: To add a new group
    :collapsible: open

    - Open the :fa:`layer-group` ``Groups`` tab and click :bdg-primary:`+ Add Group`

    - Enter a name and click :bdg-primary:`Save`

    .. figure:: ../images/reference_admin_group.webp
        :alt: Add group dialog
        :width: 350


Create a new user
-----------------

.. nextpyp:: To add a new user
    :collapsible: open

    - Open the :fa:`users` ``Users`` tab and click :bdg-primary:`+ Add User`

    - Set ``User ID`` and ``Display Name``

    - Enable the permissions the user needs (``EditSession`` allows launching **Sessions**)

    - Assign one or more groups

    .. figure:: ../images/reference_admin_user.webp
        :alt: Add user dialog
        :width: 350

The ``Users`` table includes a **Display name** column. Filter the list by permission and by group when the table grows large. Cluster templates are also listed under **Your Account** for users who can run jobs.


Edit cluster templates
----------------------

.. nextpyp:: To manage SLURM cluster templates in the UI
    :collapsible: open

    - Open the :fa:`file-code` ``Templates`` tab

    - Click :bdg-primary:`Add Cluster Template` (or edit an existing row)

    - Set ``Filename`` (for new templates), ``Title``, ``Description``, optional ``Comment``, and the Pebble ``Template body``

    - Click :bdg-primary:`Save`

Template language, front-matter, and variables are documented in :doc:`/reference/templates`.
Editing templates here updates the files ``nextPYP`` reads on the next job launch; you do not need to restart the daemon for ordinary template edits.


.. admonition:: Tips

    - Edit or delete groups and users with the :fa:`edit` and :fa:`trash` controls
    - If you use ``nextPYP``'s reverse-proxy authentication, create a one-time login link with :fa:`sign-in-alt`
    - Filter users by permission or group instead of scrolling a long table

.. note::

    Two additional tabs help with installation troubleshooting.
    The :fa:`microscope` ``PYP`` tab checks that the website can reach ``PYP`` over RPC.
    The :fa:`user-cog` ``Jobs`` tab helps diagnose running jobs.
