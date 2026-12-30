import SLT.Base

namespace Toy

variable {n m : Nat}

private theorem helper (h : n ≤ m) : dbl n ≤ dbl m := by
  rw [dbl_eq, dbl_eq]
  omega

/-- Doubling is monotone and `:=` in a comment must not confuse the reader. -/
theorem dbl_le (h : n ≤ m) : dbl n ≤ dbl m := by
  -- uses the private helper
  have h1 := helper h
  exact h1

omit m in
/-- needs positivity -/
theorem one_lt_dbl (hn : 0 < n) : 1 < dbl n := by
  have h := dbl_eq n
  rw [h]
  omega

theorem let_stmt : let k := 3; dbl k = 6 := by
  intro k
  exact dbl_eq 3

end Toy
