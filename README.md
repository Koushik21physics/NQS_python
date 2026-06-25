# NQS_python

Sample research code for neural-network quantum states applied to the Bose-Hubbard model.

## Overview

This repository contains a compact TensorFlow-based neural-network quantum state (NQS) / variational Monte Carlo script for the one-dimensional Bose-Hubbard model. The code combines:

- a neural-network ansatz for the logarithm of the wavefunction
- Metropolis sampling over bosonic occupation-number configurations
- local-energy evaluation for the Bose-Hubbard Hamiltonian
- variational optimization using sampled local energies

The script is useful as a readable reference implementation for understanding the structure of NQS calculations, even though it is written in an older TensorFlow 1 style and does not run unchanged on modern TensorFlow installations.

## Repository contents

- `1d_NQS.py`: 1D Bose-Hubbard neural-network quantum state / variational Monte Carlo script

## Model and method

The current code is set up for:

- a one-dimensional lattice with periodic boundary conditions
- fixed particle number
- onsite interaction `U`
- hopping amplitude `J`
- Monte Carlo sampling over occupation-number basis states

The neural-network ansatz uses a single hidden layer and is trained using the standard variational Monte Carlo gradient estimator based on local-energy fluctuations.

## Notes on compatibility

- The script uses TensorFlow 1 APIs such as `tf.placeholder`, `tf.Session`, and `tf.train.AdamOptimizer`.
- To run it today, it would typically need either:
  - a TensorFlow 1 environment, or
  - migration to modern TensorFlow or PyTorch.

## Academic reuse

This code is shared for academic transparency and review. If you use, modify, or build on this code, please cite the associated work and contact the author.

## Author

Koushik Mukherjee

## License status

No public license has been selected yet for this repository. Choose a license before making the GitHub repository public.
