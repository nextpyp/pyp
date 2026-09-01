:hide-navigation:
:hide-toc:

====================================
End-to-end cryo-EM/ET image analysis
====================================

.. container:: nextpyp-hero

   .. container:: nextpyp-hero-tagline

      Turn raw cryo-EM/ET data into high-resolution structures in a single application.
      Built by the `Bartesaghi Lab <http://cryoem.cs.duke.edu>`_, ``nextPYP`` combines
      established tools with `in-house methods <https://cryoem.cs.duke.edu/research/methods/>`_
      behind a block-based web interface that scales from a single server to a cluster.

   .. container:: nextpyp-hero-actions

      .. button-ref:: /start/index
         :ref-type: doc
         :color: primary
         :class: nextpyp-cta

         Get started

      .. button-ref:: /tutorials/index
         :ref-type: doc
         :color: primary
         :outline:
         :class: nextpyp-cta

         Follow a tutorial

   .. figure:: images/hero_project_view.webp
      :alt: A nextPYP project shown as a graph of connected processing blocks, with the job
            queue and a live log alongside
      :class: nextpyp-hero-shot

Main features
=============

.. grid:: 1 2 2 3
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`mouse-pointer` Ease of use

      A fully-featured web GUI with an intuitive block-based architecture.

   .. grid-item-card:: :fa:`route` End-to-end

      Raw cryo-EM/ET data to high-resolution structures in one app.

   .. grid-item-card:: :fa:`cube` High resolution

      Advanced 3D refinement and classification to get the most out of your data.

   .. grid-item-card:: :fa:`server` Scalability

      A small storage footprint and distributed computing for large datasets.

   .. grid-item-card:: :fa:`bolt` On-the-fly processing

      Analyze micrographs and tilt-series in real time, during acquisition.

   .. grid-item-card:: :fa:`plug` Portability

      Easy to install and configure, and interoperable with external packages.

..
   Card temporarily hidden. It is parked here rather than commented out in place
   because sphinx-design requires every child of a grid to be a grid item, and a
   comment inside the grid raises "All children of a 'grid-row' should be
   'grid-item'". To restore it, move the directive below back into the grid above,
   between "End-to-end" and "High resolution".

   .. grid-item-card:: :fa:`crosshairs` Particle picking suite

      Cellular pattern mining plus a full suite of 2D and 3D picking tools.

See :doc:`What's new</about/changelog>` for the latest features.

Where to next
=============

.. grid:: 1 2 2 2
   :gutter: 3
   :class-container: nextpyp-cards

   .. grid-item-card:: :fa:`download` Get started
      :link: /start/index
      :link-type: doc

      Install ``nextPYP`` on your own hardware, then attach a SLURM cluster when you need to
      scale out.

   .. grid-item-card:: :fa:`graduation-cap` Tutorials
      :link: /tutorials/index
      :link-type: doc

      Take a public dataset from raw data to a final structure using single-particle
      cryo-EM or sub-tomogram averaging.

   .. grid-item-card:: :fa:`book-open` User guide
      :link: /guide/index
      :link-type: doc

      Reference material for every stage of a project, from pre-processing to post-processing.

   .. grid-item-card:: :fa:`terminal` Reference
      :link: /reference/index
      :link-type: doc

      Configuration options, compute resources, administration, and the command-line interface.

.. container:: nextpyp-citation

   **Citing nextPYP**

   Liu, HF., Zhou, Y., Huang, Q., Piland, J., Jin, W., Mandel, J., Du, X., Martin, J.,
   Bartesaghi, A., `nextPYP: a comprehensive and scalable platform for characterizing protein
   variability in-situ using single-particle cryo-electron tomography
   <https://www.nature.com/articles/s41592-023-02045-0>`_. Nat Meth, 20:1909–1919 (2023).

.. container:: nextpyp-funders

   Supported by NIH/NIGMS (R01-GM141223, R35-GM163737), NIH/NIAID (U54-AI170752), the Chan
   Zuckerberg Initiative (2021-234602), and Duke University.

.. toctree::
   :hidden:
   :maxdepth: 2

   start/index
   tutorials/index
   guide/index
   reference/index
   help/index
   about/index
