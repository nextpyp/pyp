
====================
Enable remote access
====================

The :doc:`base installation instructions </start/install-web>` install a complete working application for people using
``nextPYP`` on their local computer in a way that is secure by default.

If, after you've installed the base application, you want to allow access from over a network,
these instructions will show you how to do so securely, for a few different network configurations.


Option 1: Access within a trusted private network only
------------------------------------------------------

Choose this option if your server is not reachable from the internet,
and you'd like to access it from the local private network.

.. warning::

    If you follow these instructions, but your server *is* reachable from the public
    internet, this configuration will leave your system in an insecure state and at higher
    risk of a security compromise! Only choose this option if you're sure the server is not
    reachable from outside of your trusted private network.

Instructions
~~~~~~~~~~~~

**Already done?** If you answered ``n`` to *Will people use nextPYP only from this computer?* in the wizard, or passed ``PYP_REMOTE=true`` on the command line, the installer already set ``web.host``, required login, and opened port 8080 in ``firewalld`` or ``ufw``. Skip to :doc:`attach-slurm` or go back to :doc:`verify`.

**Otherwise** set the two values:

* ``web.host = 0.0.0.0`` — listen on every network interface.
* ``web.auth = login`` — a website on the network without login lets anyone on that network use it; a command-line install without ``PYP_AUTH=login`` has no login yet.

Run these with ``sudo`` on an administrator install, or as ``./nextpyp`` from the install folder on a regular-account install:

.. code-block:: bash

   sudo nextpyp config set web.host 0.0.0.0
   sudo nextpyp config set web.auth login
   sudo nextpyp restart

``nextpyp restart`` checks the configuration first and leaves the website running if the check fails.

If the machine runs a firewall, open port 8080:

.. tab-set::
  :sync-group: install_web_os

  .. tab-item:: Debian-based Linux (including Ubuntu)
    :sync: debian

    .. code-block:: bash

       sudo ufw allow 8080/tcp

  .. tab-item:: RedHat-based Linux (including CentOS and Rocky Linux)
    :sync: rhel

    .. code-block:: bash

       sudo firewall-cmd --permanent --add-port=8080/tcp
       sudo firewall-cmd --reload

Then open http://hostname:8080 in your web browser, where ``hostname`` is the network name of the server. The raw IP address works too, e.g. http://10.0.0.5:8080. If login was just turned on, the first page creates the administrator account.


Option 2: Access through untrusted networks, like the public internet
---------------------------------------------------------------------

Choose this option if you'd like to use your website from an untrusted network, like the public internet.

Prerequisites
~~~~~~~~~~~~~

* Domain name
    Accessing the app website from an untrusted network requires your server to have a domain name, e.g., ``myserver.myorganization.org``. This method of allowing remote access will not work with raw IP addresses. If ``PYP_DOMAIN`` does not resolve, or every address it resolves to is private, ``./install`` and ``nextpyp doctor`` warn that Caddy cannot obtain a public certificate. Use ``PYP_REMOTE=true`` and port 8080 instead.

* Administrator account
    Installing an HTTP reverse proxy server requires ``root`` access on the web server machine.


Instructions
~~~~~~~~~~~~

To allow people to access your app web site securely, we'll install the reverse proxy HTTP server
that is bundled with ``nextPYP``. If you gave the wizard a public domain name, or passed ``PYP_DOMAIN`` on the command line, the installer already did this; check with ``sudo systemctl status nextPYP-rprox`` below.

``install-rprox`` is downloaded by ``./install``. A :doc:`package <install-package>` install does not include it.

First, navigate to the folder where you installed the application, e.g. ``/opt/nextpyp``:

.. code-block:: bash

  cd /opt/nextpyp

Then inspect the installation script for the reverse proxy at ``install-rprox``.
It's fairly simple. Once you're confident that it does what you want, mark it executable
and run it with administrator privileges.
You'll need to supply your server's domain name as the ``$PYP_DOMAIN`` environment variable.

.. code-block:: bash

    sudo chmod u+x install-rprox
    sudo PYP_DOMAIN=myserver.myorganization.org ./install-rprox

.. note::

    The domain name must be resolvable from the public internet, so shortcuts like ``localhost`` won't work here.
    Raw IP addresses also won't work here. The value must be a real domain name from the public internet DNS.

The install script will download the rest of the needed software components and set them up.
Assuming fast download speeds, the installation script should finish in a few minutes.


Check installation results
~~~~~~~~~~~~~~~~~~~~~~~~~~

Among other things, the installer created a ``systemd`` deamon named ``nextPYP-rprox`` to start and stop the
reverse proxy automatically. The daemon should be running now. Check it with:

.. code-block:: bash

  sudo systemctl status nextPYP-rprox

If all went well, you should be greeted with a response similar to the following:

.. code-block::

    ● nextPYP-rprox.service - nextPYP-rprox
         Loaded: loaded (/lib/systemd/system/nextPYP-rprox.service; enabled; vendor preset: enabled)
         Active: active (running) since Thu 2023-11-16 21:44:24 UTC; 21s ago
       Main PID: 3101 (starter)
          Tasks: 22 (limit: 4558)
         Memory: 58.1M
            CPU: 221ms
         CGroup: /system.slice/nextPYP-rprox.service
                 ├─3101 "Apptainer instance: root [reverse-proxy]"
                 ├─3102 appinit "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" "" ""
                 └─3125 caddy run --config /var/www/reverse-proxy/Caddyfile

You should be able to visit your website at the URL https://myserver.myorganization.org, where
``myserver.myorganization.org`` is the domain name you used in ``$PYP_DOMAIN``.

If not, there are a few useful places to look for debugging information. See :doc:`troubleshooting</help/troubleshooting>` for more details.

.. note::

    The correct URL when using the reverse proxy will start with ``https`` rather than ``http``
    and not include a port number suffix like ``:8080``.
    No port number should be added to the URL when using the reverse proxy to access the website.


Who the website trusts
~~~~~~~~~~~~~~~~~~~~~~

With ``web.auth`` set to ``reverse-proxy``, the user header is honored only from addresses in ``web.trustedProxies``. The default is ``127.0.0.1`` and ``::1``, which is a proxy running on this machine.

.. code-block:: toml

   [web]
   auth = 'reverse-proxy'
   trustedProxies = [ '127.0.0.1', '::1' ]

While that list is still the default, the installer binds the website to ``127.0.0.1``. With ``PYP_AUTH=reverse-proxy``, ``PYP_REMOTE=true`` is refused until ``PYP_TRUSTED_PROXIES`` names the proxy. ``PYP_AUTH`` is the authentication mode and ``PYP_HOST`` is the bind address; ``PYP_AUTH=reverse-proxy`` still follows this rule.

``nextpyp doctor`` prints ``WARN: The website answers on 10.1.2.5, which is outside the trusted list.`` when the site answers on an address that is not in the list. A user header from that address is ignored. Set ``web.trustedProxies`` to the proxy address. See :doc:`security`.


Firewall configuration
~~~~~~~~~~~~~~~~~~~~~~

When ``./install`` is given ``PYP_REMOTE=true`` or ``PYP_DOMAIN``, it opens the needed ports:

* port 8080 for remote access without the proxy
* ports 80 and 443 when ``PYP_DOMAIN`` installs the reverse proxy

It uses ``firewalld`` when that is active, otherwise ``ufw``, and prints ``No firewalld or ufw is active`` when neither is. Changing ``web.host`` afterwards does not re-run this; open the ports yourself then, as shown under Option 1. Cloud security groups and a site firewall are separate from the machine's own firewall.


Getting help
------------

Getting ``nextPYP`` installed and working correctly can be tricky sometimes,
especially since everyone's needs are just a little different.
We've done our best to build an install process that's flexible enough to work in many different environments,
but sometimes things still might not work out perfectly.

If you have questions, need clarification on any of the installation options, or are just looking for a little
help getting through the installation, don't hesitate to reach out on our `GitHub discussions <https://github.com/orgs/nextpyp/discussions>`_ board.
