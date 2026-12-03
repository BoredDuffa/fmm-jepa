import Mathlib.Tactic.Ring

/-! Tensor payloads in scalar words. Shared inputs are counted once. These formulas
only count the named tensors, not total allocator peak or register pressure. -/
namespace FMMJEPA.Space
inductive Payload where
  | tensor (dims : List ℕ)

def Payload.words (p : Payload) : ℕ := match p with | .tensor dims => dims.prod

/-- One joined local gather of K and V, represented in the gathered FP32 path. -/
def gather (B H N L d : ℕ) := Payload.tensor [B,H,N,L,2*d]

/-- Row maximum and shifted mass actually saved by the corrected FP32 tiled path. -/
def normalizers (B H N : ℕ) := Payload.tensor [B,H,N,2]

theorem gather_words (B H N L d : ℕ) : (gather B H N L d).words = 2*B*H*N*L*d := by
  simp [gather, Payload.words]; ring

theorem normalizer_words (B H N : ℕ) : (normalizers B H N).words = 2*B*H*N := by
  simp [normalizers, Payload.words]; ring

theorem food_teacher_payload : 4*(gather 16 3 1024 9 64).words = 216*1024^2 ∧
    4*(normalizers 16 3 1024).words = 384*1024 := by decide

end FMMJEPA.Space
