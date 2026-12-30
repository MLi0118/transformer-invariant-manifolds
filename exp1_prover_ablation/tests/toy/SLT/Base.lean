/-! A tiny library with no Mathlib, used to test the checker. -/
namespace Toy

/-- Twice a number. -/
def dbl (n : Nat) : Nat := n + n

theorem dbl_eq (n : Nat) : dbl n = 2 * n := by
  unfold dbl
  omega

end Toy
