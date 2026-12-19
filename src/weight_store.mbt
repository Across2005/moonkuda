///| L42 Phase 1: format-neutral weight access shell over the existing
///| LazySnapshot loaders (MKW1 snapshot / GIDX direct GGUF). Forward paths are
///| unchanged; Phase 2 runners will consume this interface instead of probing
///| LazySnapshot fields directly.

pub enum WeightFormat {
  Mkw1
  Gidx
}

pub struct WeightStore {
  snap : LazySnapshot
}

pub fn weight_store_new(path : String) -> WeightStore? {
  guard load_full_snapshot(path) is Some(snap) else { return None }
  Some({ snap, })
}

pub fn WeightStore::from_snapshot(snap : LazySnapshot) -> WeightStore {
  { snap, }
}

pub fn WeightStore::snapshot(self : WeightStore) -> LazySnapshot {
  self.snap
}

pub fn WeightStore::format(self : WeightStore) -> WeightFormat {
  if self.snap.is_direct { Gidx } else { Mkw1 }
}

pub fn WeightStore::has_tensor(self : WeightStore, name : String) -> Bool {
  lazy_tensor_meta(self.snap, name) is Some(_)
}

pub fn WeightStore::tensor_meta(self : WeightStore, name : String) -> LazyTensor? {
  lazy_tensor_meta(self.snap, name)
}

///| Read a full tensor as f32 (dequantizing on demand for GIDX).
pub fn WeightStore::read_tensor(self : WeightStore, name : String) -> FixedArray[Float]? {
  lazy_tensor(self.snap, name)
}

///| Read one expert slice of a 3D tensor (GIDX layouts).
pub fn WeightStore::read_expert_slice(self : WeightStore, name : String,
                                      expert : Int) -> FixedArray[Float]? {
  lazy_expert_slice(self.snap, name, expert)
}

///| Whitebox test on the deterministic tiny Nanbeige fixture.
test "L42 WeightStore shell: MKW1 meta and tensor read" {
  guard weight_store_new("tests/fixtures/nanbeige_tiny.bin") is Some(ws) else {
    assert_eq("open weight store", "failed")
    return
  }
  match ws.format() {
    WeightFormat::Mkw1 => ()
    _ => assert_eq("format", "not mkw1")
  }
  assert_eq(ws.has_tensor("token_embd.weight"), true)
  assert_eq(ws.tensor_meta("token_embd.weight") is Some(_), true)
  let t = match ws.read_tensor("token_embd.weight") {
    Some(v) => v
    None => {
      assert_eq("read token_embd", "failed")
      return
    }
  }
  assert_eq(t.length(), 64 * 32)
  assert_eq(ws.read_tensor("does_not_exist.weight") is None, true)
}
