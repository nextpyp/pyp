======
Alarms
======

Alarms send you a short message when something you care about finishes or fails —
a project run, a session daemon, a project transfer, or a filesystem running low on space —
without watching the website.

You choose the destination (Slack, Microsoft Teams, Discord, and/or email) and which events
each destination should receive. Settings are per user: your choices do not affect anyone else.


Open the Alarms tab
-------------------

1. Sign in to ``nextPYP``.
2. Open **Your Account** from the account menu (your name / user icon in the navbar).
3. Open the :fa:`bell` **Alarms** tab.

Turn on ``Enable alarms`` at the top of the panel. That master switch gates every channel;
leave it off and nothing is sent, even if a channel is configured.


Channels
--------

Each channel has its own enable toggle, destination, event list, and test button.
Configure Slack, Teams, Discord, and email independently — you can use one channel or several.

.. tab-set::

   .. tab-item:: Slack

      #. Create a `Slack Incoming Webhook <https://api.slack.com/messaging/webhooks>`_ in Slack
         and copy the URL (``https://hooks.slack.com/services/...``).
      #. On the ``Slack`` tab, turn on ``Enable Slack``.
      #. Paste the URL into ``Webhook URL``.
      #. Turn on the events you want for this channel.
      #. Click :fa:`save` :bdg-primary:`Save`, then :fa:`paper-plane` :bdg-primary:`Send Slack test`.

   .. tab-item:: Teams

      #. Create a Teams `Teams Incoming Webhook <https://learn.microsoft.com/en-us/microsoftteams/platform/webhooks-and-connectors/how-to/add-incoming-webhook>`_
         (or a Power Automate workflow URL) and copy it.
      #. On the ``Teams`` tab, turn on ``Enable Teams``.
      #. Paste the URL into ``Webhook URL``.
      #. Turn on the events you want for this channel.
      #. Click :fa:`save` :bdg-primary:`Save`, then :fa:`paper-plane` :bdg-primary:`Send Teams test`.

   .. tab-item:: Discord

      #. Create a channel `Webhook <https://support.discord.com/hc/en-us/articles/228383668-Intro-to-Webhooks>`_
         in Discord and copy the URL (``https://discord.com/api/webhooks/...``).
      #. On the ``Discord`` tab, turn on ``Enable Discord``.
      #. Paste the URL into ``Webhook URL``.
      #. Turn on the events you want for this channel.
      #. Click :fa:`save` :bdg-primary:`Save`, then :fa:`paper-plane` :bdg-primary:`Send Discord test`.

   .. tab-item:: Email

      #. On the ``Email`` tab, turn on ``Enable email``.
      #. Enter the address that should receive messages in ``Email address``.
      #. Turn on the events you want for this channel.
      #. Click :fa:`save` :bdg-primary:`Save`, then :fa:`paper-plane` :bdg-primary:`Send email test`.

      .. note::

         Email delivery needs ``web.sendmail`` on the server (see :ref:`alarms-admin` below).
         If that command is missing, the test reports ``Email is not configured (web.sendmail)``.


Saved webhook URLs are shown masked (host plus the last few characters). To replace one,
paste a new full URL and save. :bdg-primary:`Clear webhook` / :bdg-primary:`Clear email`
removes the destination for that channel.


Events
------

Every channel has the same event toggles. Only events you turn **on** for that channel are sent there.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Event
     - When it fires
   * - ``Project run succeeded``
     - A project run finishes successfully.
   * - ``Project run failed``
     - A project run finishes as failed.
   * - ``Project job failed``
     - One block/job inside a run fails (you may still get a run-level message later).
   * - ``Session daemon finished``
     - The main session daemon (``streampyp``) ends. Sub-daemons do not send a separate alarm.
   * - ``Session job failed``
     - A non-daemon session cluster job fails.
   * - ``Transfer finished``
     - A project export/import transfer finishes successfully.
   * - ``Transfer failed or canceled``
     - A project transfer fails or is canceled.
   * - ``Filesystem low space``
     - A monitored filesystem drops below the administrator's free-space threshold
       (see :ref:`alarms-admin`).

Messages include a short summary and a link back to the project or session
(using ``web.publicUrl`` when set, otherwise ``web.webhost``, with a ``/#/…`` SPA path).


Test and save
-------------

:fa:`paper-plane` **Send … test** saves your current settings first, then posts a test message
on that channel only. The master ``Enable alarms`` switch and that channel's own enable toggle
must both be on, and a destination must already be saved.

Use :fa:`save` :bdg-primary:`Save` when you change destinations or events without running a test.


.. _alarms-admin:

For administrators
------------------

Users configure their own destinations under **Your Account** → :fa:`bell` **Alarms**.
Two server settings affect whether some alarms can leave the machine.

**Email (``web.sendmail``)**

Set the sendmail-compatible command path so the website can hand off alarm email.
Treat it as a secret and set it from the shell (see :doc:`/start/operate`), for example:

.. code-block:: shell

   nextpyp config set web.sendmail /usr/sbin/sendmail
   nextpyp config apply

Without this value, Slack / Teams / Discord still work; only the email channel fails.

**Filesystem low-space thresholds (``[[web.filesystem]]``)**

Disk monitoring is optional. When you define one or more ``[[web.filesystem]]`` tables with a
``lowSpaceAlert`` block, ``nextPYP`` watches free space on those paths. If free space falls below
``gib``, every user who enabled ``Filesystem low space`` on an active alarm channel is notified,
at most once per ``hrs`` for that filesystem (default interval is 6 hours when ``hrs`` is not positive).

.. code-block:: toml

   [[web.filesystem]]
   path = "/nfs/nextpyp/shared"
   name = "shared data"
   lowSpaceAlert = { gib = 500, hrs = 6, email = "ops@example.org" }

``path`` and ``name`` identify the mount; ``gib`` and ``hrs`` control the threshold and cooldown.
The ``email`` field is required by the configuration schema; delivery for this event goes to users
who opted in under **Alarms**, not to that address alone.

See :doc:`/reference/config` for the full option reference.


Tips
----

* Turn on only the events you want — a busy project can produce many run and job messages.
* Webhook URLs are secrets. Prefer the in-app field (values are masked when reloaded) over sharing
  them in chat or tickets.
* If a test fails, read the toast: common causes are the master switch off, the channel disabled,
  a missing destination, an invalid webhook URL, or ``web.sendmail`` unset for email.
* Links in alarm messages use ``web.publicUrl`` when set, otherwise ``web.webhost``,
  plus a ``/#/…`` path. If the host part is wrong for browsers, set ``web.publicUrl``
  (see :doc:`/start/operate`) so recipients can open the project or session from the message.
