=== GENERATED MLIR ===

hw.module @main(
    in %clk : !seq.clock,
    in %rst : i1,
    in %busy : i1,
    in %idle : i1,
    in %req : i1,
    out grant : i1
) {
  %0 = comb.mux %req, %busy, %idle : i1
  hw.output %0 : i1