API reference
=============

Conventions and paths
---------------------

.. autosummary::
   :toctree: generated

   forestflow.conventions
   forestflow.paths

Emulators
---------

The Gaussian process (``arinyo_gp``) is the emulator used by cup1d and
lya_interface; the cINN modules (``p3d_cinn``, ``network``, ``training``) are
kept for the figures of the 2025 ForestFlow paper.

.. autosummary::
   :toctree: generated

   forestflow.emulator.loading
   forestflow.emulator.labels
   forestflow.emulator.arinyo_gp
   forestflow.emulator.p1d
   forestflow.emulator.covariance
   forestflow.emulator.bundle
   forestflow.emulator.p3d_cinn
   forestflow.emulator.network
   forestflow.emulator.training

Model, statistics, and archives
-------------------------------

.. autosummary::
   :toctree: generated
   :recursive:

   forestflow.model
   forestflow.statistics
   forestflow.archive

Fitting, priors, and utilities
------------------------------

.. autosummary::
   :toctree: generated
   :recursive:

   forestflow.fitting
   forestflow.priors
   forestflow.utils

Plotting
--------

.. autosummary::
   :toctree: generated

   forestflow.plots.style
   forestflow.plots.params_z
   forestflow.plots.test_sims
   forestflow.plots.motivate_model
   forestflow.plots.covariance
   forestflow.plots.l1O_p1d
   forestflow.plots.l1O_p3d
