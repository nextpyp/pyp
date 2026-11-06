
========
Releases
========

This document describes how nextPYP developers in the Bartesaghi Lab should prepare new releases.


.. note::

  This is a very WIP document and is far from complete.


Versioning
==========

Increment the version number for nextPYP in the ``/nextpyp.toml`` file.

We'll refer to this new version number through the rest of this document as ``$VERSION``.

The commit the change to the pyp repo. Then add a tag to the commit with the form ``v$VERSION``.


Building
========

Build the release distribution files with the Micromon build and copy them into
``/nfs/bartesaghilab/www/files/pyp/$VERSION``. Then record the note and the installer hash
before signing.

``scripts/release-notes.sh`` appends one ``[[release]]`` block to the cumulative
``releases.toml``. ``nextpyp upgrade`` prints the notes for versions after the one installed
and up to the target. A note with ``breaking = true`` must be accepted with ``--yes`` when
there is no terminal. ``--bundle-dir`` also writes that directory's own ``releases.toml``.

.. code-block:: bash

   scripts/release-notes.sh /nfs/bartesaghilab/www/files/pyp/releases.toml \
     --version "$VERSION" \
     --summary "What changed" \
     --before "Read the upgrade page" \
     --breaking \
     --bundle-dir "/nfs/bartesaghilab/www/files/pyp/$VERSION"

A version already in the file is refused. The summary and the before-upgrade line cannot contain a double quote.

``scripts/release-installer-hash.sh`` prints the SHA-256 of ``run/install``. Publish that value on the documentation site, not on the file server that hosts the installer. ``./install --check`` prints the hash of the file an administrator has.

Checksums and signature
=======================

Every release directory under ``/nfs/bartesaghilab/www/files/pyp`` carries ``SHA256SUMS`` and
``SHA256SUMS.asc``. The installer treats ``SHA256SUMS`` as the list of files to download and refuses
a signature that does not come from the release key. After the release files are in place (and
again after every ``nightly`` rebuild, since that directory is rewritten), run from the ``next``
checkout:

.. code-block:: bash

  scripts/release-sign.sh /nfs/bartesaghilab/www/files/pyp/$VERSION

The script writes the checksums (skipping ``docs/``), signs them with the release subkey from
``~/.gnupg-nextpyp-release``, and verifies the result with the published keyring only, the way the
installer does.

Release key
-----------

The release key is ``nextPYP Release Signing``, fingerprint
``B718 ABAD 58A8 687B F070 E4EF 6E7F B3FB 9344 BA32``, rsa4096, expiring 2028-11-03. The public
key is published as ``/nfs/bartesaghilab/www/files/pyp/nextpyp-archive-keyring.gpg`` (binary; apt
and the installer) and ``RPM-GPG-KEY-nextpyp`` (armored; dnf). The installer embeds the primary
fingerprint in ``run/lib/nextpyp-ops.sh`` (``NP_RELEASE_FINGERPRINT``).

The primary (master) key stays on the release manager's own machine and is never copied to NFS.
The login node holds only a **signing subkey**, so unattended signing is possible and a compromise
of the login node is handled by revoking that subkey while the embedded fingerprint stays valid.

One-time setup of the signing subkey:

1. On the machine with the master key, add a signing subkey and re-export the public key, because
   verifiers need the subkey's public half:

   .. code-block:: bash

     FPR=B718ABAD58A8687BF070E4EF6E7FB3FB9344BA32
     gpg --quick-add-key $FPR ed25519 sign 1y
     gpg --export $FPR > nextpyp-archive-keyring.gpg
     gpg --export --armor $FPR > RPM-GPG-KEY-nextpyp
     gpg --export-secret-subkeys --armor $FPR > nextpyp-signing-subkey.asc

   Copy the two public files over the ones in ``/nfs/bartesaghilab/www/files/pyp/``.

2. Copy ``nextpyp-signing-subkey.asc`` to the login node and import it into a dedicated gpg home
   (not ``~/.gnupg``):

   .. code-block:: bash

     H=~/.gnupg-nextpyp-release
     mkdir -m 700 $H
     umask 077
     read -rsp 'passphrase: ' P && printf '%s' "$P" > $H/passphrase && unset P && echo
     gpg --homedir $H --batch --pinentry-mode loopback --passphrase-file $H/passphrase \
         --import nextpyp-signing-subkey.asc
     gpg --homedir $H --list-secret-keys     # expect "sec#" (master absent) and one "ssb"
     shred -u nextpyp-signing-subkey.asc

   The login node has no ``pinentry``, so a plain ``--import`` fails with "No pinentry" after
   importing only the public half; the loopback form above is what succeeds. The subkey carries
   the master key's passphrase, and ``release-sign.sh`` reads ``$H/passphrase`` (mode 600). Delete
   the ``.asc`` on the master machine as well once the import is confirmed.

3. Sign one directory and verify with the published keyring:

   .. code-block:: bash

     scripts/release-sign.sh /nfs/bartesaghilab/www/files/pyp/nightly

The subkey expires after a year: repeat step 1 with ``--quick-set-expire`` or a new subkey, re-export
the public files, and re-import on the login node. If the login node is compromised, revoke the
subkey on the master machine (``gpg --edit-key $FPR``, ``key N``, ``revkey``), re-export the public
files, and import a fresh subkey; installers already shipped keep working because they pin the
primary fingerprint.

Rotating the primary key: add the new fingerprint beside the old one in ``NP_RELEASE_FINGERPRINT``,
ship a release signed by the new key, publish both public keys for one cycle, then drop the old
fingerprint.


Documentation
=============

Build the documentation for nextPYP either manually, or by using the GitLab CI system.
When the documentation build is finished, copy the contents of the output ``html`` directory
to ``/nfs/bartesaghilab/www/files/pyp/$VERSION/docs``.

Add ``$VERSION`` to the array in ``/nfs/bartesaghilab/www/files/version-info.js``.

Create a symlink so the new documentation can see the ``versions-info.js`` file:

.. code-block:: bash

  cd /nfs/bartesaghilab/www/files/pyp
  ln -s versions-info.js $VERSION/docs/_static/

.. note::

  Be sure to replace ``$VERSION`` in the above commands with your actual version.
  Or just define the ``$VERSION`` environment variable in your shell session. That would work too.


Packages
========

``./gradlew packageDistro`` runs ``run/packaging/build-packages.sh``. It needs ``nfpm`` on ``PATH`` (https://github.com/goreleaser/nfpm/releases). The RPM and DEB land in ``build/dist/``. They contain the installer, ``nextpyp``, the processors, the units, sysusers, and tmpfiles. They do not contain a container.

The post-install scriptlet runs ``systemd-sysusers``, ``systemd-tmpfiles --create``, ``daemon-reload``, and ``restorecon`` when SELinux is Enforcing. It prints ``sudo nextpyp configure``. It does not use the network and it does not start a service. The pre-install scriptlet records the previous version and refuses a downgrade unless ``PYP_ALLOW_DOWNGRADE=true``.

On the login node, where ``~/.gnupg-nextpyp-release`` exists, ``bash run/packaging/publish-distro.sh`` signs the RPM, builds the dnf and apt repositories with ``run/packaging/repotools.sif``, and copies them to ``/nfs/bartesaghilab/www/files/pyp``. ``./gradlew publishDistro`` runs that script. The signing key fingerprint is ``B718ABAD58A8687BF070E4EF6E7FB3FB9344BA32``. The script builds ``run/packaging/repotools.sif`` from ``repotools.def`` when that image is not already present.

One-time key setup, recorded here rather than in the repository: ``gpg --quick-generate-key "nextPYP Release Signing <lab address>" rsa4096 sign 2y``. Export the public key to ``www/files/pyp/RPM-GPG-KEY-nextpyp`` and ``www/files/pyp/nextpyp-archive-keyring.gpg``. The private key stays off NFS.

Offline bundle
==============

``scripts/release-bundle.sh <release-directory>`` writes ``nextpyp-<version>-dist.tar.gz`` next to that directory. ``pyp.sif`` is downloaded beside the tarball and is not packed inside it.
