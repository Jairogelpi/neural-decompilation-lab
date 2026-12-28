import Theory.Decompile
import Mathlib.Tactic.IntervalCases
namespace Decompile
set_option maxRecDepth 100000
set_option maxHeartbeats 0
def net : Net := ⟨80000, [[0, 0, 0, 0], [0, 0, 0, 0], [-2373, 7822, 2924, -634], [-32, 5403, 1782, -1226], [0, 0, 0, 0], [0, 0, 0, 0], [79, 117, -18, 36], [233, -119, -3042, 2369], [1163, 15069, 622, -3628], [0, 0, 0, 0], [859, -56, -994, 765], [0, 0, 0, 0], [0, 0, 0, 0], [-3384, -12601, 8663, -40], [0, 0, 0, 0], [-131, 59, -7, -132], [-22, -288, -918, 524], [3710, -589, 619, 1355], [1048, -30601, -13800, 11130], [-98, 62, -7, -102], [-2822, -20943, 1697, 4921], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], [0, 0, -4125, -45234, 0, 0, 237, 5901, -42710, 0, 19433, 0, 0, -44817, 0, 94, 34131, -4590, -46062, 96, -47165, 0, 0, 0], [-820, -547, 7107, -647, -847, -2767, 20374, 32800, -12161, -11238, -8084, -23419, -2272, 33305, -16704, 7654, -7784, -5747, 14966, 16077, -37374, -4571, -980, -49201], [[0, 0, 3953, 28035, 0, 0, -35, -1277, 5019, 0, 4333, 0, 0, 11396, 0, -3, 13195, 1778, 3182, 0, 19166, 0, 0, 0], [0, 0, 1995, -4438, 0, 0, -193, 1444, 1835, 0, -2564, 0, 0, -1117, 0, 341, 1615, 404, 7354, 256, 1336, 0, 0, 0], [0, 0, 2130, 1598, 0, 0, -25, -640, 29238, 0, 3169, 0, 0, 2842, 0, -52, 4512, 1116, 1760, -65, 17718, 0, 0, 0], [0, 0, 3939, 3334, 0, 0, -50, -3834, 11670, 0, 12406, 0, 0, 14230, 0, -30, 14140, 1995, 13685, -21, 3228, 0, 0, 0]], [-3339, -17820, -11728, -2174], [-98476, -38118, -59640, -109993], -2814⟩
def prog : Prog := ⟨[[(42672, 0, 0), (44952, 0, 1), (160, 0, 2), (-58448, 1, 1), (8, 1, 2), (-448, 2, 2)]], [(160, 0, 0), (43864, 0, 1), (32, 0, 2), (-36248, 1, 1), (-72, 1, 2), (40, 2, 2)]⟩
def cert : Cert := ⟨[[(12214, 0, 0), (-21114, 0, 2), (-836, 2, 2)], [(-15196, 0, 0), (-2208, 0, 2), (971, 2, 2)], [(-5591, 0, 0), (-12563, 0, 2), (5396, 2, 2)], [(13728, 0, 0), (-19298, 0, 2), (-51, 2, 2)]], [[1, 0, 0, 0], [17919, 111060, -17444, -25100], [0, 0, 1, 0], [0, 0, 0, 1]], [[111060, 0, 0, 0], [-17919, 1, 17444, 25100], [0, 0, 111060, 0], [0, 0, 0, 111060]], 111060, [55566563766457, 477820420970417216, 17555921442837, 27887696375922], [(64, 974)], 64, 1250, 256, 757⟩
def h0 : List ℤ := [3469, -15208, -8415, 9358]
def z0 : List ℤ := [912]
theorem part_0 : share net prog cert 1 0 = true := by decide +kernel
theorem part_1 : share net prog cert 1 1 = true := by decide +kernel
theorem part_2 : share net prog cert 1 2 = true := by decide +kernel
theorem part_3 : share net prog cert 1 3 = true := by decide +kernel
theorem part_4 : share net prog cert 1 4 = true := by decide +kernel
theorem part_5 : share net prog cert 1 5 = true := by decide +kernel
theorem part_6 : share net prog cert 1 6 = true := by decide +kernel
theorem part_7 : share net prog cert 1 7 = true := by decide +kernel
theorem part_8 : share net prog cert 1 8 = true := by decide +kernel
theorem part_9 : share net prog cert 1 9 = true := by decide +kernel
theorem part_10 : share net prog cert 1 10 = true := by decide +kernel
theorem part_11 : share net prog cert 1 11 = true := by decide +kernel
theorem part_12 : share net prog cert 1 12 = true := by decide +kernel
theorem part_13 : share net prog cert 1 13 = true := by decide +kernel
theorem part_14 : share net prog cert 1 14 = true := by decide +kernel
theorem part_15 : share net prog cert 1 15 = true := by decide +kernel
theorem part_16 : share net prog cert 1 16 = true := by decide +kernel
theorem part_17 : share net prog cert 1 17 = true := by decide +kernel
theorem part_18 : share net prog cert 1 18 = true := by decide +kernel
theorem part_19 : share net prog cert 1 19 = true := by decide +kernel
theorem part_20 : share net prog cert 1 20 = true := by decide +kernel
theorem part_21 : share net prog cert 1 21 = true := by decide +kernel
theorem part_22 : share net prog cert 1 22 = true := by decide +kernel
theorem part_23 : share net prog cert 1 23 = true := by decide +kernel
theorem part_24 : share net prog cert 1 24 = true := by decide +kernel
theorem part_25 : share net prog cert 1 25 = true := by decide +kernel
theorem part_26 : share net prog cert 1 26 = true := by decide +kernel
theorem part_27 : share net prog cert 1 27 = true := by decide +kernel
theorem part_28 : share net prog cert 1 28 = true := by decide +kernel
theorem part_29 : share net prog cert 1 29 = true := by decide +kernel
theorem part_30 : share net prog cert 1 30 = true := by decide +kernel
theorem part_31 : share net prog cert 1 31 = true := by decide +kernel
theorem part_32 : share net prog cert 1 32 = true := by decide +kernel
theorem part_33 : share net prog cert 1 33 = true := by decide +kernel
theorem part_34 : share net prog cert 1 34 = true := by decide +kernel
theorem part_35 : share net prog cert 1 35 = true := by decide +kernel
theorem part_36 : share net prog cert 1 36 = true := by decide +kernel
theorem part_37 : share net prog cert 1 37 = true := by decide +kernel
theorem part_38 : share net prog cert 1 38 = true := by decide +kernel
theorem part_39 : share net prog cert 1 39 = true := by decide +kernel
theorem part_40 : share net prog cert 1 40 = true := by decide +kernel
theorem part_41 : share net prog cert 1 41 = true := by decide +kernel
theorem part_42 : share net prog cert 1 42 = true := by decide +kernel
theorem part_43 : share net prog cert 1 43 = true := by decide +kernel
theorem part_44 : share net prog cert 1 44 = true := by decide +kernel
theorem part_45 : share net prog cert 1 45 = true := by decide +kernel
theorem part_46 : share net prog cert 1 46 = true := by decide +kernel
theorem part_47 : share net prog cert 1 47 = true := by decide +kernel
theorem part_48 : share net prog cert 1 48 = true := by decide +kernel
theorem part_49 : share net prog cert 1 49 = true := by decide +kernel
theorem part_50 : share net prog cert 1 50 = true := by decide +kernel
theorem part_51 : share net prog cert 1 51 = true := by decide +kernel
theorem part_52 : share net prog cert 1 52 = true := by decide +kernel
theorem part_53 : share net prog cert 1 53 = true := by decide +kernel
theorem part_54 : share net prog cert 1 54 = true := by decide +kernel
theorem part_55 : share net prog cert 1 55 = true := by decide +kernel
theorem part_56 : share net prog cert 1 56 = true := by decide +kernel
theorem part_57 : share net prog cert 1 57 = true := by decide +kernel
theorem part_58 : share net prog cert 1 58 = true := by decide +kernel
theorem part_59 : share net prog cert 1 59 = true := by decide +kernel
theorem part_60 : share net prog cert 1 60 = true := by decide +kernel
theorem part_61 : share net prog cert 1 61 = true := by decide +kernel
theorem part_62 : share net prog cert 1 62 = true := by decide +kernel
theorem part_63 : share net prog cert 1 63 = true := by decide +kernel

theorem checked : check net prog cert = true := by
  refine check_of_parts (by decide +kernel) 64 1 (by decide +kernel) fun i hi => ?_
  interval_cases i
  exacts [part_0, part_1, part_2, part_3, part_4, part_5, part_6, part_7, part_8, part_9, part_10, part_11, part_12, part_13, part_14, part_15, part_16, part_17, part_18, part_19, part_20, part_21, part_22, part_23, part_24, part_25, part_26, part_27, part_28, part_29, part_30, part_31, part_32, part_33, part_34, part_35, part_36, part_37, part_38, part_39, part_40, part_41, part_42, part_43, part_44, part_45, part_46, part_47, part_48, part_49, part_50, part_51, part_52, part_53, part_54, part_55, part_56, part_57, part_58, part_59, part_60, part_61, part_62, part_63]
theorem started : starts net cert h0 z0 = true := by decide +kernel
theorem this_network (l : List (Act ℝ (ℕ → ℝ) (ℕ → ℝ))) (allowed : ∀ a ∈ l, Allowed {x : ℝ | |x| ≤ 1} (cert.numbers net.D) (cert.rests net.D) a)
    (x : ℝ) (hx : |x| ≤ 1) :
    let now := l.foldl (act net.step (prog.step net.D) (cert.address net.D)) (point net.D h0, point net.D z0)
    |net.answer (net.step now.1 x) - prog.answer net.D now.2 x| ≤ cert.eps / net.D :=
  decompiled checked started l allowed x hx
#print axioms this_network
end Decompile
