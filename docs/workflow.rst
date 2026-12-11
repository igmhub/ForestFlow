End-to-end workflow
===================

This guide follows one ForestFlow prediction from simulation data to P3D and
P1D. Loading the archive is useful for inspection and validation but is not
required merely to evaluate the pretrained emulator.

Data flow
---------

.. graphviz::

   digraph forestflow_workflow {
       graph [rankdir=LR, bgcolor="transparent"];
       node [shape=box, style="rounded,filled", fillcolor="#eef4fb"];
       Archive [label="GadgetArchive3D\nsimulation P3D/P1D"];
       Inputs [label="cosmology + IGM\ninput mapping"];
       Emulator [label="ArinyoGPEmulator (GP)\nor P3DEmulator (cINN)"];
       Coefficients [label="Arinyo coefficient\nmapping"];
       Model [label="ArinyoModel +\nlinear theory"];
       Spectra [label="P3D_Mpc / P1D_Mpc"];
       Validation [label="leave-one-out\nresidual covariance"];
       Archive -> Inputs [label="training/validation"];
       Inputs -> Emulator;
       Emulator -> Coefficients;
       Coefficients -> Model;
       Model -> Spectra;
       Archive -> Validation;
       Spectra -> Validation;
   }

1. Inspect the archive
----------------------

``GadgetArchive3D`` extends the LaCE archive with measured P3D, P1D,
and precomputed Arinyo fits:

.. code-block:: python

   from forestflow.archive.gadget_archive import GadgetArchive3D

   archive = GadgetArchive3D()
   training = archive.training_data
   testing = archive.get_testing_data("mpg_central")
   sample = testing[0]
   print(sample["z"], sample["cosmo_params"])

Archive entries use ``k_iMpc``, ``k3d_iMpc``, ``P1D_Mpc``, and
``P3D_Mpc``; historical files with keys such as ``k_Mpc`` and ``p1d_Mpc`` are
translated when loaded (see :doc:`conventions`).

2. Load the emulator
--------------------

.. code-block:: python

   from forestflow.emulator import load_emulator

   emulator = load_emulator("forest_mpg_gp")      # Gaussian process
   # emulator = load_emulator("forest_mpg_cinn")  # cINN, needs the [cinn] extra
   print(emulator.input_labels)
   print(emulator.output_labels)

Both emulators map the same six inputs to the eight Arinyo coefficients. The GP
is deterministic and does not need torch; the cINN averages latent
realizations. ``input_labels`` is the authoritative normalized input order.
Prefer a mapping over a positional array.

3. Predict Arinyo coefficients
------------------------------

The compressed cosmology must describe the same cosmology supplied to the
Arinyo model:

.. code-block:: python

   from lace.cosmo import cosmology

   z = 3.0
   cosmo = cosmology.Cosmology()
   linear_parameters = cosmo.get_linP_Mpc_params(z=z, kp_Mpc=0.7)
   emulator_input = {
       "Delta2_p": linear_parameters["Delta2_p"],
       "n_p": linear_parameters["n_p"],
       "mF": 0.23,
       "sigT_Mpc": 0.10,
       "gamma": 1.21,
       "kF_Mpc": 14.2,
   }
   arinyo = emulator.evaluate(emulator_input)

The result is keyed by ``emulator.output_labels``. Inputs outside the
training domain are extrapolations; inspect the archive training sample before
interpreting them.

For several redshifts or parameter points, pass a list of dictionaries. The
emulator then evaluates them in one batch instead of making one Python call per
redshift:

.. code-block:: python

   inputs_by_redshift = [input_at_z2, input_at_z3, input_at_z4]
   arinyo_by_redshift = emulator.evaluate(inputs_by_redshift)

Each returned value has one entry per input dictionary. For the cINN, the
latent draws are set by ``seed`` (default 0); repeated calls with the same
batch size, ``Nrealizations`` and seed reuse the deterministic latent sample
tensor.

Long minimization or sampling runs with the cINN can also compile the neural
network once (``compile_model`` is ignored by the GP):

.. code-block:: python

   emulator = load_emulator("forest_mpg_cinn", compile_model=True)
   emulator.evaluate(inputs_by_redshift)  # compiles this input shape
   arinyo_by_redshift = emulator.evaluate(inputs_by_redshift)  # reuses it

The first call for a new input shape pays the compilation cost. Compilation is
therefore opt-in and is most useful when later calls keep the same number of
redshifts. The portable model saved on disk remains the ordinary PyTorch model.

4. Compute P3D and P1D
----------------------

.. code-block:: python

   import numpy as np
   from forestflow.model.arinyo import ArinyoModel

   model = ArinyoModel(cosmo)
   linear = model.linear.get_linear_theory([z])
   k_iMpc = np.geomspace(0.1, 4.0, 80)
   mu = np.linspace(0.0, 1.0, 6)
   k2d_iMpc, mu2d = np.meshgrid(k_iMpc, mu, indexing="ij")

   P3D_Mpc = model.P3D_Mpc_k_mu(
       linear, z, k2d_iMpc, mu2d, arinyo
   )
   P1D_Mpc = model.P1D_Mpc(linear, z, k_iMpc, arinyo)

The outputs match their input grid shapes. For velocity coordinates use
:func:`forestflow.statistics.p1d.P1D_kms` with ``k_ikms`` and
``dkms_diMpc = H(z)/(1+z)``.

5. Interpret uncertainty
------------------------

``P3DEmulator.evaluate`` (cINN) averages latent realizations. Increasing
``Nrealizations`` reduces Monte Carlo noise in that mean; their scatter is
not automatically a calibrated prediction error, and ``evaluate`` does not
return a covariance. The GP prediction is the posterior mean.

For emulator uncertainty, use leave-one-simulation-out residuals from
``forestflow.emulator.covariance``. Their covariance describes prediction residuals
over the validated simulations. Gaussian-noise helpers and the covariance
tutorials instead estimate finite-volume/sample variance. These uncertainties
answer different questions and should not be interchanged without an explicit
analysis model.

Continue with :doc:`tutorials`, consult :doc:`conventions` for array and
unit contracts, and use :doc:`api` for individual functions.

What ForestFlow provides to the cup1d likelihood
------------------------------------------------

cup1d (native) and lya_interface (Cobaya) use the Gaussian-process emulator
``forest_mpg_gp`` through ``cup1d.emulator.factory.Emulator`` (cup1d YAML
``emulator_label: forest_mpg_gp``). The full evaluation chain, with the YAML
key behind every choice, is described in the cup1d documentation, page
"How the likelihood is evaluated" (``cup1d/docs/likelihood_evaluation.rst``).
The cINN (``forest_mpg_cinn``) is not accepted by cup1d; it is kept to
reproduce the figures of the 2025 ForestFlow paper (``notebooks/Figures_CM2025``).

Arinyo coefficients
   ``Emulator`` builds :class:`forestflow.emulator.P1DEmulator`, which loads
   ``data/gp_emulators/forest_mpg_gp.pkl`` with
   :func:`forestflow.emulator.load_emulator`
   (:class:`forestflow.emulator.arinyo_gp.ArinyoGPEmulator`). The inputs are
   ``Delta2_p``, ``n_p``, ``mF``, ``sigT_Mpc``, ``gamma`` and ``kF_Mpc``; the
   outputs are the eight Arinyo coefficients ``bias``, ``bias_eta``, ``q1``,
   ``q2``, ``kvav``, ``av``, ``bv`` and ``kp``.
   :meth:`~forestflow.emulator.P1DEmulator.evaluate_arinyo` returns them with
   the shape of the inputs (scalar, ``(n_z,)`` or ``(n_batch, n_z)``); the GP
   prediction is the deterministic posterior mean.

   For a prepared NumPy/JAX inference path, call
   ``ArinyoGPEmulator.numerical_state(xp=...)`` once after loading the trusted
   bundle. ``forestflow.emulator.arinyo_gp_numerics`` evaluates the same
   fitted constant-times-Matérn-5/2 posterior mean from frozen training
   inputs, posterior coefficients and transformation statistics. The input
   transform is ``transf_stand`` (log ``Delta2_p`` then standardization);
   output inversion restores the stored standardization and the ``bias`` and
   ``kvav`` log transforms. Training, sklearn objects and GP variance remain
   on the host. Enable JAX float64 before exporting JAX arrays.

Domain metadata
   Stored in the bundle: pivot of the linear-power inputs ``kp_iMpc = 0.7``
   1/Mpc, P3D and P1D fitting cuts ``kmax_3d_iMpc = 4.5`` and
   ``kmax_1d_iMpc = 6.0`` 1/Mpc, and ``zmax = 4.6``. cup1d raises if the
   largest data wavenumber at any redshift, converted with the fiducial
   ``H(z)/(1+z)``, exceeds ``kmax_1d_iMpc`` (``check_emulator_k_range``), or if
   a data redshift is outside ``[2.0, zmax]`` (``Emulator.check_redshifts``).
   (``P1DEmulator.kmax_Mpc`` is LaCE's ``CH24_mpgcen_gpr`` value, used only to
   smooth simulation mocks.)

Linear theory per cosmology
   cup1d calls ``P1DEmulator.set_cosmology`` once with its fiducial LaCE
   cosmology, which builds the :class:`forestflow.model.arinyo.ArinyoModel`.
   For each trial point it passes the LaCE cosmology of that point (a
   ``RescaledCosmology`` of the fiducial when the background is unchanged);
   :meth:`forestflow.model.linear.LinearTheory.get_linear_theory_batch`
   wraps one cosmology per batch row. Linear power and growth rate come from
   LaCE (no second Boltzmann call); for rescalings of the fiducial the
   fiducial power on each ``(z, k)`` grid is cached and multiplied by the
   analytic primordial ratio, and large ``k`` grids are tabulated on 2000
   log-spaced points (``n_k_table``) and interpolated. Because every point
   needs its own linear power, ``Emulator.batches`` is False for ForestFlow
   and cup1d's emcee evaluates walkers one at a time.

P3D to P1D projection
   ``P1DEmulator.emulate_p1d_Mpc(zs, k_iMpc, inputs, cosmologies=...,
   integrator=...)`` evaluates
   ``P1D(k_par) = 1/(2 pi) int dk_perp k_perp P3D(k, mu)`` with
   :meth:`ArinyoModel.P1D_Mpc <forestflow.model.arinyo.ArinyoModel.P1D_Mpc>`.
   cup1d builds the quadrature from the top-level ``projection`` block of its
   YAML (:func:`cup1d.theory.projection.make_integrator`; the same block is
   passed by lya_interface to the Cobaya theory):

   ``rule: k_mu`` (default)
      :class:`forestflow.statistics.p1d.P1DIntegratorKMu`: split
      Gauss-Legendre rule in ``ln k`` at fixed ``k_par``, keys
      ``k_perp_min_iMpc`` (cup1d default 1e-4), ``k_perp_max_iMpc`` (100),
      ``k_split_iMpc`` (0.4), ``n_low`` (32) and ``n_high`` (32).
      ``|Delta chi2| <= 0.025`` on DESI DR1 against a converged reference
      (``notebooks/emulator/convergence_p1d_quadrature.py``).

   ``rule: k_perp``
      :class:`forestflow.statistics.p1d.P1DIntegrator`: rule in
      ``ln k_perp``, keys ``k_perp_min_iMpc``, ``k_perp_max_iMpc``,
      ``n_k_perp`` (99) and ``method`` (``simpson`` or ``gauss_legendre``).
      ForestFlow's own default lower limit for this class is 1e-3 1/Mpc; the
      cup1d defaults YAML sets 1e-4 for both rules.

   Keys of the other rule are ignored, keys of neither rule raise, and a
   missing or empty block gives ``P1DIntegratorKMu()``. With
   ``metal_model_type: Kaiser`` cup1d also projects the Lya-metal
   cross-terms in the same pass (``Emulator.p1d_and_metal_moments_Mpc``,
   ``cup1d.theory.projection.fused_projection_Mpc``) with the same quadrature.

Emulator covariance
   ``data/covariance/l1O_cov_forest_mpg_gp.npy`` holds the relative
   leave-one-out covariance of the GP on a ``(z, k_iMpc)`` grid, written by
   ``notebooks/emulator/compute_cov.py``
   (:func:`forestflow.emulator.covariance.data_for_l10_forest`). cup1d reads
   it from the ForestFlow checkout, maps it onto the data bins, multiplies it
   by the outer product of the smooth data P1D and by ``cov_factor.val_emu``
   squared, and keeps the structure selected by ``emu_cov_type``.

Training a new emulator
-----------------------

The GP is trained in ``notebooks/arinyo_gp/01_train.py``
(:func:`forestflow.emulator.train_arinyo_gp`). For the cINN
(``scripts/training_emulators``), with ``train=True`` and ``use_val_set=True``, every improvement in
validation negative log likelihood snapshots the model state. After training,
ForestFlow restores and saves the minimum-validation-loss state instead of the
final epoch. Metadata records the zero-based ``best_epoch`` and
``best_validation_loss``, and loading exposes both as emulator attributes.
Without validation, the final epoch is saved and
``best_validation_loss`` is ``None``.
