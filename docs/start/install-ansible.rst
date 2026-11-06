=======================
Installing with Ansible
=======================

The role is ``deploy/ansible/roles/nextpyp``. Its variables use the same names as the installer settings: storage, authentication, profile, fetch mode, binds, SLURM, and ``PYP_DIST``.

.. code-block:: shell

   ansible-playbook --check deploy/ansible/workstation.yml
   ansible-playbook --check deploy/ansible/cluster.yml

The workstation playbook is a single machine with login authentication. The cluster playbook sets a local SLURM controller. The installer runs only when ``installed.toml`` does not already record the requested version.

On a later run the role does not write ``config.toml``. It runs ``nextpyp config get`` and, when the value differs, ``nextpyp config set``. A change notifies ``nextpyp restart``.
