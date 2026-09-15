============
Introduction
============
.. |python-badge| image:: https://img.shields.io/badge/Python-3.13-blue
   :target: https://www.python.org
   :alt: Python 3.13
   :height: 20

.. |version-badge| image:: https://img.shields.io/badge/version-0.7.4-red
   :alt: version 0.7.4
   :height: 20

.. |license-badge| image:: https://img.shields.io/badge/License-BSD_3--Clause-lime.svg
   :target: https://github.com/nextpyp/pyp/blob/main/LICENSE
   :alt: BSD 3-Clause License
   :height: 20

|python-badge| |version-badge| |license-badge|

PYP is a comprehensive package for Single-Particle Analysis (SPA) and Cryo-Electron Tomography (TOMO) image processing.

The software is developed and maintained by the `Bartesaghi Lab <http://cryoem.cs.duke.edu>`_ at `Duke University <http://www.duke.edu>`_.

Documentation
=============

The `documentation <https://nextpyp.app/files/pyp/latest/docs/index.html>`_ contains installation instructions and tutorials for Single-Particle and Tomography.

Development
===========

Use Python 3.13 for development. Before opening a merge request, run the
correctness-focused Flake8 checks locally and resolve any new findings::

    python -m pip install flake8==7.1.2
    python -m flake8 .                         # check the entire repository
    python -m flake8 path/to/modified_file.py  # or check only modified files

The Flake8 CI job is currently allowed to fail while existing findings are
being addressed, but new code should not add further lint issues.
