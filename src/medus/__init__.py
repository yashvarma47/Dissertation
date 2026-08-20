"""MED-US: Multi-Objective Evolutionary Design of Unlearning Strategies.

Instance-level machine unlearning in which layer-wise unlearning strategies are
searched with a multi-objective evolutionary algorithm (NSGA-II).

A candidate strategy is a chromosome ``x = (b, g, s, d_g, d_s)``, where every
component is a vector of length ``L`` (the number of layer groups in the model).
The Solution Evaluation Component (SEC) decodes and executes one chromosome and
returns the three objectives ``(f1, f2, f3)``.

Package layout
--------------
``medus.data``          dataset loading and the D_f / D_r / D_T instance splits
``medus.models``        ResNet-18 / VGG19 definitions and layer-group registry
``medus.operators``     unlearning operators (gradient-based and smoothing)
``medus.chromosome``    chromosome encoding and the decoder to layer-wise actions
``medus.evaluation``    objectives, MIA/privacy metrics, and the SEC
``medus.evolutionary``  population handling and NSGA-II
``medus.utils``         seeding, device management, config loading
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
