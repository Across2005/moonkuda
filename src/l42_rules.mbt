///| L42 Phase 5 anti-regression rules enforced from `moon test`.
///| `tools/check_l42_rules.py` performs the broader repository scan
///| (including public struct field guards and fixture sidecar checks).

fn l42_rule_read_text(path : String) -> String {
  match lw_read_all(path, 4 * 1024 * 1024) {
    Some((buf, n)) => {
      let mut out = ""
      for i in 0..<n {
        out = out + (buf[i].to_int()).unsafe_to_char().to_string()
      }
      out
    }
    None => ""
  }
}

test "L42 anti-regression: core/service/selfcheck have no arch or model_key branches" {
  let files = [
    "src/service.mbt",
    "src/server.mbt",
    "src/selfcheck.mbt",
    "src/selfcheck_nodes.mbt",
    "src/spec_capability.mbt",
    "src/exec_policy.mbt",
    "src/host_runner.mbt",
    "src/model_runner.mbt",
    "src/catalog.mbt",
    "src/catalog_load.mbt",
    "src/workbench.mbt",
    "src/weight_store.mbt",
    "src/main.mbt",
  ]
  // Build the needles by concatenation so the repository rule scanner does not
  // flag this test's own pattern strings.
  let patterns = [
    "arch" + " ==",
    "arch" + " !=",
    "arch_id" + " ==",
    "arch_id" + " !=",
    "model_key" + ".has_prefix",
    "model_key" + ".starts_with",
  ]
  let violations : Array[String] = []
  for f in files {
    let text = l42_rule_read_text(f)
    if text.length() == 0 {
      violations.push(f + ": unreadable")
      continue
    }
    for p in patterns {
      if text.contains(p) {
        violations.push(f + ": " + p)
      }
    }
  }
  println("L42 RULES(MB): files=" + files.length().to_string() +
          " violations=" + violations.length().to_string())
  for v in violations {
    println("L42 RULE VIOLATION: " + v)
  }
  assert_eq(violations.length(), 0)
}
