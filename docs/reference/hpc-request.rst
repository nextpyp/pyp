========================
Request for the HPC team
========================

Send this page when the cluster login nodes are not the machine that runs the nextPYP website. The helper is needed on the web host and on every host behind ``slurm.host``. Compute nodes do not run it. ``slurmd`` already becomes the user who submitted the job.

What we need
------------

nextPYP submits ``sbatch``, ``squeue``, and ``scancel`` as the person who owns the project. The service account may run one program, as members of one group, with no extra environment and no shell.

Please install one of these. The package is the one we prefer.

**Package.** Install ``nextpyp-login``. It contains:

* ``/usr/libexec/nextpyp/user-processor``, mode ``0755``, owner root
* the group named by the site (``nextpyp-users``, or a directory group the lab already controls)
* ``/etc/sudoers.d/nextpyp``, mode ``0440``

**By hand.** The same three items. The drop-in is exactly::

    Defaults!/usr/libexec/nextpyp/user-processor !requiretty, !use_pty, env_reset
    nextpyp ALL=(%nextpyp-users) NOPASSWD: /usr/libexec/nextpyp/user-processor

Replace ``nextpyp`` with the service account and ``nextpyp-users`` with the group. Check the file with ``visudo -cf /etc/sudoers.d/nextpyp`` before installing it.

**One file, if you accept a sudoers rule that names a path on the shared filesystem.** Install only the drop-in, and point the path at ``<sharedExecDir>/user-processor``. That path must be owned by the service account or root and must not be group- or world-writable. Many sites refuse this. The package does not.

What the rule does not allow
-----------------------------

One absolute program. One invoking account. One Runas group. ``NOPASSWD``. No ``SETENV``. No shell. The helper refuses uid 0, uids below ``UID_MIN``, and a switch that did not happen. Job environment arrives only as ``--env NAME=VALUE`` arguments the helper checks.

The login-node interface is version 1: ``run``, ``check``, ``--expect-uid``, ``--env``, ``--quiet``, and ``--version``. A later nextPYP does not need this package reinstalled unless we publish a security fix. ``user-processor --version`` prints ``user-processor 1``.

If ``slurm.host`` is a round-robin name, install the package on every address. A single SSH can land on a node that has it while its sibling does not.

Removing it
-----------

Delete ``/etc/sudoers.d/nextpyp`` and, if you created it, the local group. The package removes the same files. Shared data is not touched.

Group membership
----------------

If the group is a local ``nextpyp-users``, adding a person later is ``gpasswd -a <user> nextpyp-users``. ``gpasswd`` works for LDAP accounts. If the group is a directory group the lab already controls, membership is changed in that directory, not on the cluster. No further root ticket is required for either case.

Sudo records every invocation, including the arguments. ``--env`` values are in that log.
