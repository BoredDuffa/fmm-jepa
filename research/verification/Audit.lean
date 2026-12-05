import FMMJEPA
import Lean

/-! Read compiled declarations from the kernel environment. The JSON syntax tree
uses de Bruijn indices for bound variables and discards presentation metadata.
This command lives outside the proved library. -/
open Lean Meta Elab Command

private def expressionTree : Expr → Json
  | .bvar i => Json.arr #["bvar", toJson i]
  | .fvar v => Json.arr #["fvar", toJson v.name.toString]
  | .mvar v => Json.arr #["mvar", toJson v.name.toString]
  | .sort u => Json.arr #["sort", toJson (reprStr u)]
  | .const n us => Json.arr #["const", toJson n.toString, toJson (us.map reprStr)]
  | .app f x => Json.arr #["app", expressionTree f, expressionTree x]
  | .lam _ t b bi => Json.arr #["lam", toJson (reprStr bi), expressionTree t, expressionTree b]
  | .forallE _ t b bi => Json.arr #["forall", toJson (reprStr bi), expressionTree t, expressionTree b]
  | .letE _ t v b _ => Json.arr #["let", expressionTree t, expressionTree v, expressionTree b]
  | .lit l => Json.arr #["lit", toJson (reprStr l)]
  | .mdata _ e => expressionTree e
  | .proj n i x => Json.arr #["proj", toJson n.toString, toJson i, expressionTree x]

private def ownModule? (env : Environment) (n : Name) : Option Name := do
  let idx ← env.getModuleIdxFor? n
  let info ← env.header.modules[idx.toNat]?
  let mod := info.module
  if Name.isPrefixOf `FMMJEPA mod then some mod else none

run_cmd do
  let env ← getEnv
  let mut modules := #[]
  let mut localConstants : Array (Name × Name) := #[]
  for idx in [:env.header.modules.size] do
    let mod := env.header.modules[idx]!.module
    if Name.isPrefixOf `FMMJEPA mod then
      modules := modules.push mod.toString
      for n in env.header.moduleData[idx]!.constNames do
        localConstants := localConstants.push (mod, n)
  IO.println (Json.mkObj [("modules", toJson modules)]).compress
  for (mod, n) in localConstants do
    let some c := env.checked.get.find? n | throwError "missing kernel entry {n}"
    let ax ← collectAxioms n
    let kind := match c with
      | .thmInfo _ => "theorem" | .axiomInfo _ => "axiom" | .defnInfo _ => "definition"
      | .opaqueInfo _ => "opaque" | .inductInfo _ => "inductive" | .ctorInfo _ => "constructor"
      | .recInfo _ => "recursor" | .quotInfo _ => "quotient"
    let deps := fun (ns : Array Name) => (ns.filter (fun d => (ownModule? env d).isSome)).map Name.toString
    let externalProofs := c.getUsedConstantsAsSet.toList.filter fun d =>
      (ownModule? env d).isNone && (env.checked.get.find? d).any (fun ci => ci matches .thmInfo _)
    let value := match c with
      | .defnInfo v => expressionTree v.value | .opaqueInfo v => expressionTree v.value
      | _ => Json.null
    let pp ← liftTermElabM <| Meta.ppExpr c.type
    -- Lean 4.28's IndPredBelow emits a theorem (without the auxiliary-recursor
    -- tag) for recursive predicates. The source-declaration pass still requires
    -- every explicitly authored theorem, regardless of this inventory flag.
    let predicateRecursor := n == mkBRecOnName n.getPrefix &&
      (env.checked.get.find? n.getPrefix).any (fun
        | .inductInfo i => i.isRec && (env.checked.get.find? (mkBelowName n.getPrefix)).isSome
        | _ => false)
    -- Use Lean's own reserved-name test, which also checks the parent definition.
    let compilerEquation := (declFromEqLikeName env n).any (fun (parent, suffix) =>
      n == mkEqLikeNameFor env parent suffix)
    let row := Json.mkObj [
      ("name", n.toString), ("module", mod.toString), ("kind", kind), ("unsafe", toJson c.isUnsafe),
      ("generated", toJson (n.isInternalDetail || isAuxRecursor env n || predicateRecursor || compilerEquation)),
      ("structure_helper", toJson (n.toString.endsWith ".inj" || n.toString.endsWith ".injEq" || n.toString.endsWith ".eta" || n.toString.endsWith ".ext" || n.toString.endsWith ".ext_iff" || n.toString.endsWith ".sizeOf_spec")),
      ("universe_parameters", toJson (c.levelParams.map Name.toString)),
      ("axioms", toJson (ax.map Name.toString)), ("type", expressionTree c.type), ("body", value),
      ("statement", toString pp), ("type_dependencies", toJson (deps c.type.getUsedConstants)),
      ("dependencies", toJson (deps c.getUsedConstantsAsSet.toList.toArray)),
      ("direct_external_theorems", toJson (externalProofs.map Name.toString))]
    IO.println row.compress
