Notebook guide
==============

ForestFlow notebooks are paired Jupytext Python files and Jupyter notebooks.
Paths are case-sensitive: the supported directory is
``notebooks/Tutorials``.

Start here
----------

``notebooks/Tutorials/Tutorial_archive.ipynb``
   Load ``GadgetArchive3D``, inspect training and testing snapshots, and
   compare measured P3D and P1D with an Arinyo fit.

``notebooks/Tutorials/Tutorial_emulator.ipynb``
   Load a pretrained emulator with ``load_emulator`` (the Gaussian process
   ``forest_mpg_gp`` used in analyses, or the cINN ``forest_mpg_cinn`` of the
   2025 paper), predict Arinyo coefficients, and compute spectra.

``notebooks/Tutorials/Tutorial_Arinyo.ipynb``
   Evaluate the analytic Arinyo model and vary its coefficients.

``notebooks/Tutorials/Tutorial_Pcross.ipynb``
   Compute transverse cross-power. Install the ``px`` optional dependencies.

``notebooks/Tutorials/Tutorial_priors.ipynb``
   Arinyo, cosmological, and IGM priors (``forestflow.priors``; install the
   ``priors`` optional dependencies).

Focused tutorials
-----------------

``notebooks/covariance``
   Finite-volume P1D and joint P3D-P1D Gaussian covariance exercises.

``notebooks/Tutorials/Tutorial_training.ipynb`` and ``notebooks/Tutorials/training``
   Emulator input preparation and leave-one-out validation. These workflows
   require training data and are not needed for ordinary prediction.

``notebooks/arinyo_gp``
   Training (``01_train``), prediction, validation, leave-one-out validation,
   and speed tests of the Gaussian-process emulator ``forest_mpg_gp``.

``notebooks/arinyo_fits/Arinyo_fit_mpg.ipynb``
   Supported MP-Gadget Arinyo-fitting example: one snapshot, hybrid P3D
   averaging, residual plots, and an optional per-simulation batch loop. See
   :doc:`fitting` for the corresponding command-line workflow.

``notebooks/arinyo_fits/Arinyo_fit_precision.ipynb``
   Validate saved corrected Arinyo fits for central, seed, their combined
   measurement, and the 30-simulation hypercube residual summary.

Other directories
-----------------

``notebooks/Figures_CM2025``
   Figures of the 2025 ForestFlow paper (cINN emulator) from paper-specific
   data products.

``notebooks/Figures_CM2026``
   Figures of the 2026 analysis: priors, bias and beta, LaCE versus
   ForestFlow P1D.

``notebooks/model``
   Model-level checks (P3D rebinning).

``notebooks/emulator``
   Emulator covariance (``compute_cov``) and derivative diagnostics, and the
   convergence of the P3D-to-P1D quadrature
   (``convergence_p1d_quadrature``). ``Emulator_precision.ipynb`` compares the
   emulator against saved ``arinyo_fixp3d`` fits for testing and training
   simulations.

``notebooks/emulator/sampling_convergence.py``
   cINN only: compare latent samplers, realization counts, and coefficient aggregation
   choices through coefficient, P1D, and optional likelihood diagnostics.
   Use the measured convergence results to assess a sampling configuration.

``notebooks/developers``
   Exploratory, historical, or maintenance workflows; APIs and external paths
   here may not be supported.

Synchronize one pair after editing its Python source with:

.. code-block:: console

   jupytext --sync notebooks/Tutorials/Tutorial_emulator.py

Run ``make notebooks`` from the repository root to synchronize every
non-checkpoint notebook.
