========
Security
========

This page walks through what to check before you run the installer, which accounts do what, and what the installer trusts after that.


Check the installer
-------------------

Before the first run, compare the installer with the SHA-256 published on the documentation site.

.. warning::

   Compare against the documentation site, not the file server. That value is not published on the file server that hosts the installer, so a hash from the same place as the file proves nothing.

.. code-block:: shell

   ./install --check

That prints ``Installer SHA-256`` for the file you have. When the release ``SHA256SUMS`` lists ``install``, ``./install`` refuses to continue if that hash does not match, or if the manifest has no ``install`` line. ``scripts/release-installer-hash.sh`` prints the hash of ``run/install`` when a release is built.

Downloads use ``https://`` only. ``PYP_WWW`` or ``PYP_NOTES_URL`` set to ``http://`` is refused with ``Refusing to download over a connection that is not HTTPS.``

.. tip::

   If your machine has no internet, point the installer at a local folder of release files with ``PYP_DIST``.


Which user runs what
--------------------

Four accounts show up in an administrator install. On a regular-account install they are all the same person, so you can skip the table.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Account
     - What it does
   * - Administrator
     - The login that ran ``sudo ./install`` (or ``PYP_ADMIN``). Owns ``nextPYP.sif``, ``nextpyp``, and the containers. Runs ``nextpyp upgrade``, ``rollback``, ``maintenance``, ``prune``, ``backup-db``, and ``doctor``. The name is recorded in ``installed.toml``. Anyone in ``PYP_ADMIN_GROUP`` can run those same commands.
   * - Service account
     - The systemd unit runs the website as this account (``nextpyp`` by default). It owns ``local/`` (the database and the website logs) and the shared data folder. ``nextpyp start``, ``stop``, and ``restart`` also allow this account. On a cluster, the SSH connection to the login node is always made as this account, so that account is usually a directory (LDAP) login with the same UID everywhere—not only a local ``nologin`` system user. The installer accepts a directory login when ``PYP_PROFILE=cluster`` (or ``PYP_ALLOW_LOGIN_SERVICE=true``). That account cannot turn maintenance on or write the container download status; those files are written by the administrator. When the service account is also the recorded owner, as on a user-mode install, it may still write them.
   * - Website user
     - Uses the website and owns their own projects. Without a link to an operating-system user, their jobs run as the service account. On a cluster, ``sudo nextpyp user-add <username>`` lets the website become that person. The default is ``web.userSwitch = "setuid"``: a per-user setuid helper under ``shared/user-processors``. ``sudo`` uses ``/usr/libexec/nextpyp/user-processor`` through sudoers; ``slurm.userSwitch = "sshkey"`` is for login nodes only. See :doc:`linked-users`.
   * - Root
     - Creates the service account and the folders it must own, copies ``nextpyp`` into ``/usr/bin``, and writes the systemd unit. ``user-add``, ``user-remove``, and ``upgrade-users`` run as root.


Manifest signature
------------------

A published ``SHA256SUMS.asc`` is checked with ``gpg``. The installer trusts only the release-key fingerprint embedded in it. You don't have to import anything: the public key is fetched from the release server next to the files, and a key whose fingerprint does not match the embedded one is refused.

The release key is

.. code-block:: text

   nextPYP Release Signing
   rsa4096, created 2026-11-04, expires 2028-11-03
   B718 ABAD 58A8 687B F070  E4EF 6E7F B3FB 9344 BA32

and is published at ``https://nextpyp.app/files/pyp/nextpyp-archive-keyring.gpg`` (binary keyring, for ``apt`` and the installer) and ``https://nextpyp.app/files/pyp/RPM-GPG-KEY-nextpyp`` (armored, for ``dnf``).

.. tip::

   On a host without network access, place the keyring beside ``SHA256SUMS`` in the ``PYP_DIST`` directory or set ``PYP_RELEASE_KEYRING=/path/to/nextpyp-archive-keyring.gpg``.

If you want a missing signature to stop the install, set ``PYP_REQUIRE_SIGNATURE=true``. It refuses a missing signature, a missing ``gpg``, a missing public key, or a rejected signature. A signature from any other key is refused either way.


Reverse-proxy login
-------------------

With ``web.auth`` set to reverse-proxy, the user header is honored only from addresses in ``web.trustedProxies``. The default is ``127.0.0.1`` and ``::1``. A config from before this entry existed has no ``trustedProxies`` line, so a reverse-proxy login says ``Not authenticated, access denied`` until the entry names the proxy.

.. note::

   If you see ``Not authenticated, access denied`` after setting up a reverse proxy, check ``web.trustedProxies`` first. Setting the list, the doctor warning, and the nginx and Apache examples are on :doc:`enable-remote-access`.

.. warning::

   Anyone who can supply the user header from a trusted address can choose which account they use. Only list proxies you control, and make sure the proxy drops any header the browser sent.


Support bundle
--------------

``nextpyp support-bundle`` writes ``support-<timestamp>.tar.gz`` in the install directory and does not upload it. The archive is assembled in a private directory in that same folder, mode ``0700``, and that directory is removed after the archive is written. The archive contains ``installed.toml``, the doctor report, a redacted ``config.toml`` and ``install.env``, host and disk information, the status of the nextPYP units, and the last 2000 lines of each log. Passwords, mail settings, and proxy credentials are replaced with ``(redacted)``. Database backups and previous config files are named in ``backups.txt`` and are not included.

.. tip::

   Open the archive and review it before you send it to anyone.


Details
-------

.. dropdown:: What the installer sanitizes from the network

   A release note and its before-upgrade line are printed with terminal escapes and other control characters removed, and each line is limited to 500 characters. A comment in ``SHA256SUMS`` is not printed and is not used as a file name. ``version-info.js`` is accepted only as a list of version numbers, such as ``var versions = ["0.7.6", "latest"];``. It is never executed. A file that is not that list is ignored.

.. dropdown:: How the signature check is isolated

   The check uses a private gpg home inside the install directory, mode ``0700``, and removes it when the check finishes. It does not use ``~/.gnupg``. The release check writes the server's error text and response headers in that same directory, mode ``0600``, and removes those files when the check finishes.

.. dropdown:: How ``nextpyp upgrade`` runs itself

   ``nextpyp upgrade`` copies itself into the install directory before it replaces any files. That copy is mode ``0600`` and is removed when the command finishes. It is not written under ``/tmp``. A root upgrade gives the copy to the administrator and continues it with ``bash``, because that mode is not executable. The switch uses ``setpriv``, so it does not ask for a password on a second ``sudo``. Calls back into ``nextpyp`` during the same upgrade (``check``, ``start``, ``stop``, ``activejobs``, background fetch) also use ``bash`` when that private copy is not executable, so a post-activate check does not fail with ``Permission denied``.

.. dropdown:: What runs as root, and how those steps are staged

   Root is used for the service account itself, for folders that account must own, for the copies of ``nextpyp`` and ``nextpyp-host-processor`` in ``/usr/bin`` (or ``/usr/local/bin`` when ``/usr/bin`` is read-only), and for the systemd unit. Each of those steps is printed with a ``[root]`` prefix before it runs. A copy into ``/usr/bin`` or a unit directory is hashed again immediately before it is installed. The bytes are staged beside the root step, mode ``0600``, and that copy is removed after the step. It is not placed in ``/tmp``.

   ``./install --print-root-steps`` prints those steps as a script you can review. ``./install --dry-run`` prints the plan and changes nothing. Direct root logins are asked which everyday account should own the program files. ``PYP_ADMIN`` is the non-interactive form. ``PYP_ALLOW_ROOT_OWNER=true`` keeps the program files owned by root. Otherwise the first upgrade of a root-owned install gives those program files to the administrator and says this happens once. It does not change ``local/`` or ``shared/``. ``nextpyp doctor`` reports ``layout: root-owned``, ``layout: admin-owned``, or mixed ownership. ``PYP_ADOPT_HARDLINK=true`` links a file the administrator already owns instead of copying it. ``PYP_RELEASE_FINGERPRINT`` replaces the embedded fingerprint; several fingerprints are separated by commas.

.. dropdown:: Rotating the release key

   Add the new fingerprint beside the current one in ``run/lib/nextpyp-ops.sh`` (``NP_RELEASE_FINGERPRINT``), sign a release with the new key, publish the new key in both keyring files, and ship that installer. Remove the old fingerprint only after every supported release was signed by a key that is still listed.
