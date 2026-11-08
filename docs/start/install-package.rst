==============
From a package
==============

On Rocky and other Red Hat systems, and on Debian and Ubuntu, a package is the usual install. The package contains the programs and the systemd units. It does not contain the containers, it does not use the network, and it does not start nextPYP.

.. code-block:: shell

   dnf config-manager --add-repo https://nextpyp.app/files/pyp/rpm/nextpyp.repo
   dnf install nextpyp

   # Debian and Ubuntu: install run/packaging/nextpyp.sources
   # and the keyring, then:
   apt install nextpyp

The signing key fingerprint is ``B718ABAD58A8687BF070E4EF6E7FB3FB9344BA32``. After the package is installed:

.. code-block:: shell

   sudo nextpyp configure

That writes ``/etc/nextpyp/install.env``, downloads the website container, and enables the website and the compute-container download. ``nextPYP-fetch`` does not start until that file names storage with at least 80 GiB free. An air-gapped host sets ``PYP_DIST`` in the same file. A later upgrade is ``dnf upgrade nextpyp`` or ``apt install nextpyp``, not ``./install`` and not ``nextpyp upgrade``. See :doc:`upgrade`.

Other systems, and an install without root, use :doc:`install-wizard` or :doc:`install-manual`. Prerequisites are on :doc:`install-web`. When ``nextpyp configure`` finishes, check the website and bind your data folders there too.
