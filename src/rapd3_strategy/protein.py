"""The average intensity of a protein crystal against resolution, ⟨J⟩.

The shape of the Wilson plot of a typical protein, used to fit a snapshot's falloff with
just a scale and a B factor. The intensity is the sum of the atoms' scattering factors
squared, for an average amino-acid residue (H8 C5 N1.5 O1.2), times 1 + γ(d*²), where γ is
the departure from Wilson statistics that the protein's structure brings (Popov &
Bourenkov 2003).

γ is a port of ``gamma_protein`` from cctbx, ``mmtbx/scaling/absolute_scaling.py``, by
Peter Zwart (2005): Chebyshev coefficients over d*² from 0.008 to 0.69 Å⁻² (11 to 1.2 Å),
held constant outside that range. cctbx is distributed under this licence:

    cctbx Copyright (c) 2006, The Regents of the University of California, through
    Lawrence Berkeley National Laboratory (subject to receipt of any required approvals
    from the U.S. Dept. of Energy). All rights reserved.

    Redistribution and use in source and binary forms, with or without modification, are
    permitted provided that the following conditions are met:

    (1) Redistributions of source code must retain the above copyright notice, this list
    of conditions and the following disclaimer.

    (2) Redistributions in binary form must reproduce the above copyright notice, this
    list of conditions and the following disclaimer in the documentation and/or other
    materials provided with the distribution.

    (3) Neither the name of the University of California, Lawrence Berkeley National
    Laboratory, U.S. Dept. of Energy nor the names of its contributors may be used to
    endorse or promote products derived from this software without specific prior
    written permission.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY
    EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES
    OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT
    SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
    INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED
    TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR
    BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
    CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY
    WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
"""

from __future__ import annotations

import gemmi
import numpy as np

LOW, HIGH = 0.008, 0.69  # d*² range of the fit, Å⁻²

GAMMA_MEAN = np.array(
    [
        -0.24994838652402987,
        0.15287426147680838,
        0.068108692925184011,
        0.15780196907582875,
        -0.07811375753346686,
        0.043211175909300889,
        -0.043407219965134192,
        0.024613271516995903,
        0.0035146404613345932,
        -0.064118486637211411,
        0.10521875419321854,
        -0.10153928782775833,
        0.0335706778430487,
        -0.0066629477818811282,
        -0.0058221659481290031,
        0.0136026246654981,
        -0.013385834361135244,
        0.022526368996167032,
        -0.019843844247892727,
        0.018128145323325774,
        -0.0091740188657759101,
        0.0068283902389141915,
        -0.0060880807366142566,
        0.0004002124110802677,
        -0.00065686973991185187,
        -0.0039358839200389316,
        0.0056185833386634149,
        -0.0075257168326962913,
        -0.0015215201587884459,
        -0.0036383549957990221,
        -0.0064289154284325831,
        0.0059080442658917334,
        -0.0089851215734611887,
        0.0036488156067441039,
        -0.0047375008148055706,
        -0.00090999496111171302,
        0.00096986728652170276,
        -0.0051006830761911011,
        0.0046838536228956777,
        -0.0031683076118337885,
        0.0037866523617167236,
        0.0015810274077361975,
        0.0011030841357086191,
        0.0015715596895281762,
        -0.0041354783162507788,
    ]
)

GAMMA_SIGMA = np.array(
    [
        0.040664777671929754,
        0.015978463897495004,
        0.013068746157907499,
        -0.00022301829884293671,
        -3.6158446516473002e-05,
        -0.0038078038613494048,
        -0.0016909798393289835,
        -0.003513220109509628,
        -0.00097404245360874664,
        -0.0037187631008071421,
        0.00031757305576918596,
        -0.0045169213215130082,
        -0.00086517495110945088,
        -0.0028285478264746034,
        0.00079199093295738952,
        0.00062164093803723265,
        0.0018573920701968332,
        0.0012407439272070957,
        0.0002221210281800356,
        -0.00026366883273910315,
        -0.0011200111831549365,
        -0.00083301832564164021,
        -0.0011493805850995207,
        -0.00083852924805887018,
        -0.00019326928638570406,
        -0.00039548849332659371,
        -0.00022423676327422079,
        -0.00093964924566378681,
        -0.00063394326307545398,
        -0.00033546289190621823,
        0.00040784160433128666,
        0.001443822356327713,
        0.0013545273776501506,
        0.0016735119787882374,
        0.0014189539521390023,
        0.0013332965706491645,
        0.00087782212397582277,
        0.00043943299411748545,
        0.00063740734290143163,
        0.0007244345027539082,
        0.00099161845846209391,
        0.00083124705069858489,
        0.00013275127763292434,
        -0.00023456844928215886,
        -0.001094278715119489,
    ]
)

RESIDUE = {"H": 8.0, "C": 5.0, "N": 1.5, "O": 1.2}


def _chebyshev(coefs: np.ndarray, d_star_sq: np.ndarray) -> np.ndarray:
    x = np.clip(np.asarray(d_star_sq, dtype=float), LOW, HIGH)
    y = (2.0 * x - LOW - HIGH) / (HIGH - LOW)
    c = coefs.copy()
    c[0] *= 0.5  # cctbx's convention: the constant term is halved
    return np.polynomial.chebyshev.chebval(y, c)


def gamma(d_star_sq: np.ndarray) -> np.ndarray:
    """γ, the protein's departure from Wilson statistics."""
    return _chebyshev(GAMMA_MEAN, d_star_sq)


def gamma_sigma(d_star_sq: np.ndarray) -> np.ndarray:
    """The spread of γ among the proteins it was fitted to."""
    return _chebyshev(GAMMA_SIGMA, d_star_sq)


def sum_f_squared(d_star_sq: np.ndarray) -> np.ndarray:
    """Σ f² of an average residue's atoms (electrons²), from the IT92 form factors."""
    s2 = np.asarray(d_star_sq, dtype=float) / 4.0  # (sin θ / λ)²
    total = np.zeros_like(s2)
    for name, n in RESIDUE.items():
        c = gemmi.Element(name).it92
        f = c.c + sum(a * np.exp(-b * s2) for a, b in zip(c.a, c.b, strict=True))
        total += n * f * f
    return total


def mean_intensity(d_star_sq: np.ndarray) -> np.ndarray:
    """⟨J⟩ per residue, at B = 0: Σ f² (1 + γ)."""
    return sum_f_squared(d_star_sq) * (1.0 + gamma(d_star_sq))
