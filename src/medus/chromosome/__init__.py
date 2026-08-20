"""Chromosome encoding and decoding.

``genome.py``   ``Chromosome`` and ``ChromosomeBounds`` -- the integer-coded
                genome, its valid ranges, random initialisation, and the flat
                vector interface NSGA-II operates on.
``decoder.py``  ``decode()`` -- turns a genome into an ordered list of
                executable ``Action`` objects, plus the canonical form used to
                cache objective values.

Encoding
--------
``x = (b, g, s, d_g, d_s)`` -- each component is an integer vector of length
``L`` (number of layer groups).

======  ==========================================================
``b``   binary activation mask, ``b_i in {0, 1}``
``g``   gradient-operator ID for group ``i``
``s``   smoothing-operator ID for group ``i``
``d_g`` ordinal intensity of the gradient operator, ``0..5``
``d_s`` ordinal intensity of the smoothing operator, ``0..5``
======  ==========================================================

Intensity levels are *ordinal*, not continuous:
``0 = OFF, 1 = VERY_LOW, 2 = LOW, 3 = MEDIUM, 4 = HIGH, 5 = VERY_HIGH``.
Each level maps to concrete hyperparameters through
``configs/operators/lookup.yaml``.

Decoding rules (per layer group ``i``)
--------------------------------------
* ``b_i = 0`` -> group frozen/inactive; the other four genes are ignored
  entirely but remain in the genome as latent genetic material.
* ``b_i = 1`` and ``d_g,i > 0`` -> apply gradient operator ``g_i`` at intensity ``d_g,i``.
* ``b_i = 1`` and ``d_s,i > 0`` -> apply smoothing operator ``s_i`` at intensity ``d_s,i``.
* Execution order is fixed: **gradient first, smoothing second**.
* ``d_g,i = 0`` skips the gradient step; ``d_s,i = 0`` skips the smoothing step.

Because inactive genes are ignored rather than deleted, distinct genomes can
decode to the same strategy. ``DecodedStrategy.canonical_key()`` therefore gives
a stable hash of what will actually be executed, so equivalent genomes share one
cached objective value.
"""

from medus.chromosome.decoder import Action, DecodedStrategy, decode
from medus.chromosome.genome import GENE_NAMES, Chromosome, ChromosomeBounds

__all__ = [
    "Chromosome",
    "ChromosomeBounds",
    "GENE_NAMES",
    "Action",
    "DecodedStrategy",
    "decode",
]
