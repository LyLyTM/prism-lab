"""Print the six census tables behind the README (exact fractions)."""
from fractions import Fraction
import prism_lab as P


def f(x, nd=4):
    return f"{float(x):.{nd}f}"


print("== 1. Residual gap: share and absolute points ==")
for rec in (P.RECOVERY_LOW, P.RECOVERY_HIGH):
    print(f"recovery {f(rec,1)}%  residual share {f(P.residual_gap_share(rec),1)}%")
for gap in (1, 2, 5, 10):
    lo = P.residual_points(Fraction(gap), P.RECOVERY_HIGH)
    hi = P.residual_points(Fraction(gap), P.RECOVERY_LOW)
    print(f"gap {gap:2d} pp -> still missing {f(lo,3)}-{f(hi,3)} pp")

print("\n== 2. Diminishing returns across the budget ==")
for rec in (P.RECOVERY_LOW, P.RECOVERY_HIGH):
    print(f"recovery {f(rec,1)}%: first 5% budget {f(P.recovery_per_budget_point(rec),2)}"
          f" %gap/point, remaining 95% avg {f(P.marginal_rest_per_point(rec))}"
          f" %gap/point, ratio {f(P.diminishing_ratio(rec),1)}x")

print("\n== 3. Bit arithmetic vs reported memory ==")
for name, pct in (("ViT", P.VIT_CHANNEL_PCT), ("ConvNeXt", P.CONVNEXT_CHANNEL_PCT)):
    frac = pct / 100
    print(f"{name} restore {f(pct,0)}%: avg bits {f(P.avg_bits(frac),2)}"
          f" (BF16 restore), size vs BF16 {f(P.size_ratio_vs_bf16(frac)*100,2)}%")
print(f"reported ViT remaining: {f(100-P.MEMORY_SAVING_PCT,0)}% of BF16"
      f" (pure bits predict {f(P.size_ratio_vs_bf16(Fraction(5,100))*100,2)}%)")
print(f"8-bit restore at 5%: avg bits {f(P.avg_bits(Fraction(5,100),4,8),2)}")

print("\n== 4. The RTX 3080 storage paradox ==")
print(f"mixed 4/16-bit equals plain W8 only at restored fraction"
      f" {P.breakeven_fraction_vs_w8()} = {f(P.breakeven_fraction_vs_w8()*100,1)}%")
for frac in (Fraction(2,100), Fraction(5,100), Fraction(1,3)):
    print(f"restored {f(frac*100,1)}%: avg bits {f(P.avg_bits(frac),2)} vs W8 = 8")

print("\n== 5. Throughput and the 0.14 pp margin ==")
print(f"+32% batch-32 throughput = -{f(P.time_reduction_from_throughput()*100,2)}% time")
for n in (5000, 10000, 50000):
    print(f"n={n}: 0.14 pp = {f(P.images_for_pp(n),1)} images;"
          f" unpaired SE at p=0.85 is {P.accuracy_se_pp(n,0.85):.3f} pp")

print("\n== 6. Rounding intervals of printed numbers ==")
for name, val, dec in (("recovery low", P.RECOVERY_LOW, 1),
                       ("recovery high", P.RECOVERY_HIGH, 1),
                       ("within BF16 pp", P.NVFP4_WITHIN_PP, 2),
                       ("memory saving %", P.MEMORY_SAVING_PCT, 0),
                       ("throughput gain %", P.THROUGHPUT_GAIN_PCT, 0)):
    lo, hi = P.rounding_interval(val, dec)
    print(f"{name}: [{f(lo,3)}, {f(hi,3)})")
