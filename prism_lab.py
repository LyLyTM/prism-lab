"""PRISM census: what the abstract's numbers do and do not pin down.

Source: arXiv:2612.45643 (Ren, Chu, Li, Kurapati; submitted 28 Dec 2026),
official arXiv abstract only. The original models were not run here.
All arithmetic is exact (Fraction) unless a function says otherwise.
"""
from fractions import Fraction
import math

# --- Printed in the abstract -------------------------------------------------
RECOVERY_LOW = Fraction("88.0")    # % of FP32-INT4 gap recovered, 5% budget
RECOVERY_HIGH = Fraction("90.6")   # % (which model is which end: not stated)
BUDGET_PCT = Fraction(5)           # per-weight restoration budget, ImageNet-1k
NVFP4_WITHIN_PP = Fraction("0.14") # pp from dense BF16, both models
VIT_CHANNEL_PCT = Fraction(5)      # NVFP4 channel restoration, ViT
CONVNEXT_CHANNEL_PCT = Fraction(2) # NVFP4 channel restoration, ConvNeXt
MEMORY_SAVING_PCT = Fraction(68)   # resident GPU model memory, ViT config
THROUGHPUT_GAIN_PCT = Fraction(32) # batch-32 throughput, CUDA graphs
GRANULARITIES = ("weight", "channel", "attention-head", "block", "layer")
MODELS = ("ViT-B/16", "ConvNeXt-B")


def residual_gap_share(recovery_pct):
    """Share of the original FP32-INT4 gap still open after restoration."""
    return Fraction(100) - recovery_pct


def residual_points(gap_points, recovery_pct):
    """Absolute accuracy points still missing for a given original gap."""
    return gap_points * residual_gap_share(recovery_pct) / 100


def recovery_per_budget_point(recovery_pct, budget_pct=BUDGET_PCT):
    return recovery_pct / budget_pct


def marginal_rest_per_point(recovery_pct, budget_pct=BUDGET_PCT):
    """Average recovery each of the remaining budget points would add."""
    return residual_gap_share(recovery_pct) / (Fraction(100) - budget_pct)


def diminishing_ratio(recovery_pct, budget_pct=BUDGET_PCT):
    """First-budget efficiency over the average of the rest."""
    return (recovery_per_budget_point(recovery_pct, budget_pct)
            / marginal_rest_per_point(recovery_pct, budget_pct))


def avg_bits(restored_fraction, low_bits=4, high_bits=16):
    return (1 - restored_fraction) * low_bits + restored_fraction * high_bits


def size_ratio_vs_bf16(restored_fraction, low_bits=4, high_bits=16):
    return avg_bits(restored_fraction, low_bits, high_bits) / 16


def breakeven_fraction_vs_w8(low_bits=4, high_bits=16):
    """Restored fraction at which mixed storage equals plain 8-bit weights."""
    return Fraction(8 - low_bits, high_bits - low_bits)


def time_reduction_from_throughput(gain_pct=THROUGHPUT_GAIN_PCT):
    return 1 - 1 / (1 + gain_pct / 100)


def images_for_pp(n, pp=NVFP4_WITHIN_PP):
    """How many images a pp difference is, on an n-image evaluation."""
    return Fraction(n) * pp / 100


def accuracy_se_pp(n, p):
    """Binomial SE of one accuracy, in pp (illustrative, unpaired)."""
    return 100 * math.sqrt(p * (1 - p) / n)


def rounding_interval(printed, decimals):
    half = Fraction(1, 2 * 10 ** decimals)
    return printed - half, printed + half
