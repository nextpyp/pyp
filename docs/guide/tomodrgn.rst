========================
Heterogeneity (tomoDRGN)
========================

``nextPYP`` supports running `tomoDRGN <https://github.com/bpowell122/tomodrgn>`_ on existing tomography projects

Requirements
------------

- An existing :bdg-secondary:`3D refinement` or :bdg-secondary:`Particle refinement` (legacy) block with a successful consensus refinement
- Access to a GPU

tomoDRGN workflow
-----------------

``nextPYP`` follows the general protocol described in the `tomoDRGN documentation <https://bpowell122.github.io/tomodrgn/index.html>`_

Preparation
~~~~~~~~~~~~

#. Since tomoDRGN uses particle projections extracted from the tilt-series data, we first need to generate these particles stacks. This is done in the upstream refinement block (:bdg-secondary:`3D refinement` or :bdg-secondary:`Particle refinement`), by going to the **Extraction** tab and selecting the option ``Save particle stacks``
#. Click :fa:`play` **Run** 

Learn structural heterogeneity
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Once the particle stacks have been generated, we can proceed to run tomoDRGN:

#. Click on ``Particles`` (output of the refinement block) and select :bdg-secondary:`tomoDRGN (train-vae)`
#. Select the ``Input file (*.star)`` by navigating to the ``stacks`` directory in the default location from the upstream block and selecting the file ``*_particles.star``
#. Adjust tomoDRGN parameters as needed according to the `Command Usage <https://bpowell122.github.io/tomodrgn/command_usage/index.html>`_ instructions
#. Click :fa:`play` **Run**. This will run tomoDRGN's ``train-vae`` and ``convergence-vae`` commands
#. Check the results by navigating to the :bdg-secondary:`tomoDRGN (train-vae)` block

Analyze structural heterogeneity (analyze)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The next step is to analyze the results using standard latent space analysis:

#. Click on ``DRGN Model`` (output of the :bdg-secondary:`tomoDRGN (train-vae)` block) and select :bdg-secondary:`tomoDRGN (analyze)`
#. Adjust any tomoDRGN parameters as needed according to the `Command Usage <https://bpowell122.github.io/tomodrgn/command_usage/index.html>`_ instructions

#. Click :fa:`play` **Run**. This will run tomoDRGN's ``analyze`` command
#. Check the results by navigating to the :bdg-secondary:`tomoDRGN (analyze)` block

Analyze structural heterogeneity (analyze-volumes)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Results can also be analyzed using standard volume space analysis:

#. Click on ``DRGN Model`` (output of the :bdg-secondary:`tomoDRGN (train-vae)` block) and select :bdg-secondary:`tomoDRGN (analyze-volumes)`
#. Adjust any tomoDRGN parameters as needed according to the `Command Usage <https://bpowell122.github.io/tomodrgn/command_usage/index.html>`_ instructions

#. Click :fa:`play` **Run**. This will run tomoDRGN's ``analyze-volumes`` command
#. Check the results by navigating to the :bdg-secondary:`tomoDRGN (analyze-volumes)` block

Select particle subsets (filter-star)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. warning::
    
    This feature is currently under development. In the meantime, to filter particles after the tomoDRGN analysis, please follow the steps in the `Isolate particle subsets <https://bpowell122.github.io/tomodrgn/tutorials/isolate_particle_subsets.html>`_ tutorial and re-import the results into ``nextPYP``.

#. Click on ``DRGN Particles`` (output of the :bdg-secondary:`tomoDRGN (analyze)` or :bdg-secondary:`tomoDRGN (analyze-volumes)` blocks) and select :bdg-primary:`tomoDRGN (filter-star)`
#. Select the classes you want to keep as a comma separated list
#. Click :fa:`play` **Run**. This will run tomoDRGN's ``filter-star`` command

Further refine selected particles
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

#. Click on ``Particles`` (output of the :bdg-secondary:`tomoDRGN (filter-star)` block) and select :bdg-primary:`Particle refinement`
#. Set the neccesary parameters

#. Click :fa:`play` **Run**
#. Check the results by navigating to the :bdg-primary:`Particle refinement` block

.. figure:: ../images/tomoDRGN_workflow.webp
    :alt: tomoDRGN workflow

    Blocks required to run tomoDRGN workflow