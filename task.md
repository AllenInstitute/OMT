# Objective: Create a Unified OMT Source Code for All Experiments

Each experiment currently has its own OMT module and implementation within its respective experiment folder. I want to create a **unified OMT source code directory**, following the structure of the existing `@omt/src` directory.

The goal is to centralize all OMT solver functionality into one shared `src` directory so that every experiment can use the same implementation to execute its OMT tasks, rather than relying on separate, experiment-specific OMT modules.

## 1. Preserve Existing Source Code

**This is a critical requirement: Do not delete, modify, overwrite, or remove any existing source code from the individual experiment directories.**

- Keep every experiment's existing OMT implementation intact.
- Preserve the original directory structures and source files.
- The original implementations must remain available for reproducibility and future comparisons.
- Develop the unified implementation independently, without disrupting the existing experiment-specific code.

## 2. Develop a Unified OMT Source Directory

Create a new, centralized `src` directory that provides all the functionality required to run OMT across every experiment.

The unified implementation must support all existing experiment types, including:

1. **Synthetic experiments**
2. **W2 experiments**, including exponential (exp) and Gaussian distributions, with GPU support.
3. **ImageNet experiments**
4. **MERFISH experiments**

All experiments should be executable through the unified OMT implementation without requiring their own separate OMT solver modules.

The unified source code should include, at a minimum, the following files:

- `functions.py`: Consolidate the CPU and GPU implementations of the exponential-related and gauss_related functions into a unified implementation. Ensure that the appropriate version is used depending on the computational device and experiment configuration. It should include all shared functions required by the OMT solvers across the different experiments.
- `solver.py`: Implement the unified OMT solver, supporting all required experiment types, computational configurations, and CPU/GPU execution.
- `utils.py`: Includes all supporting function for sovler and function units.

You may introduce additional modules or helper files if necessary to maintain a clean, modular, and maintainable codebase. 

## 3. Ensure Compatibility Across All Experiments

The unified implementation must reproduce the functionality of the original experiment-specific OMT modules.

In particular:

- Support all OMT configurations currently used by the experiments.
- Handle both CPU and GPU execution correctly.
- Support exponential and Gaussian distributions.
- Preserve experiment-specific parameters, configurations, and solver behavior.
- Ensure that replacing the individual OMT modules with the unified implementation does not change the intended mathematical formulation or algorithmic behavior.

Avoid introducing unnecessary changes to the underlying OMT methodology.

## 4. Package Development and Short Validation Tests

After implementing the unified OMT source code, package it as an **installable Python library** so that all experiments can import and use the same centralized OMT implementation.

### 4.1. Create an Installable OMT Python Package

- Organize the unified source code into a properly structured Python package (e.g., `omt`).
- Provide the necessary packaging configuration (`pyproject.toml` or `setup.py`) so that the library can be installed using `pip install -e .` during development.
- Ensure that the package can be imported from every experiment directory without relying on experiment-specific OMT source files.
- Define a clean and consistent public API for accessing the OMT solvers and shared functions.
- Support both CPU and GPU execution, including the required exponential and Gaussian configurations.
- Ensure that package dependencies and imports are properly configured.


All experiments must use the same installed OMT package rather than maintaining separate copies of the solver implementation.

### 4.2. Short Validation Tests

After packaging the library, run short, lightweight tests to verify that the installed OMT package works correctly across all experiment types.

Test the following:

1. **Synthetic experiments:** Verify that the unified package correctly executes the synthetic OMT tasks.
2. **W2 experiments:** Test both exponential and Gaussian configurations, including GPU execution.
3. **MERFISH experiments:** Verify that the package correctly handles the MERFISH OMT computations.
4. **ImageNet experiments:** Verify that the package correctly handles the ImageNet OMT computations.

For each experiment:

- Install or import the unified OMT package as an external library.
- Update only the necessary experiment imports or configuration files to use the unified package, while preserving the original OMT implementations.
- Execute a representative, minimal OMT computation.
- Verify that the solver runs successfully without errors.
- Check output shapes, numerical stability, and basic correctness.
- Verify GPU execution where applicable.

**Important:** Run short tests only. Do not launch long-running experiments, full-scale training, or computationally expensive evaluations. Use small datasets, reduced sample sizes, and minimal configurations wherever possible.

The objective is to confirm that the OMT package is correctly installable, importable, and functional across all four experiment types—not to reproduce the full experimental results at this stage.


## 5. Compare Results Against the Manuscript

Once all short validation tests pass, perform a basic numerical comparison between the unified implementation and the reported results in:

`C_Marghi_OMT_NeurIPS_2026.pdf`

The purpose of this comparison is to verify that the unified implementation correctly reproduces the OMT methodology described in the manuscript.


## 6. Final Deliverables

At the end of the task, provide:

1. **Unified source code:** A complete, centralized OMT implementation in the new `src` directory.
2. **Preserved original implementations:** Confirmation that all experiment-specific OMT source code remains untouched.
3. **Experiment compatibility:** Confirmation of which experiments successfully run using the unified implementation.
4. **Validation results:** A summary of the short tests performed, including any errors or numerical issues.
5. **Manuscript comparison:** A summary comparing the unified implementation's results with the relevant results reported in `C_Marghi_OMT_NeurIPS_2026.pdf`.


## Overall Goal

Create a single, reliable, and maintainable OMT source code implementation that supports all experiments—from synthetic data and W2 (exponential and Gaussian distributions on GPU) to ImageNet and MERFISH—while preserving every original experiment-specific implementation for reproducibility.

The unified implementation must be tested, numerically validated, and checked against the manuscript to ensure that it faithfully reproduces the intended OMT methodology and performance.

**Prioritize correctness, reproducibility, and backward compatibility over code simplification or aggressive refactoring.**