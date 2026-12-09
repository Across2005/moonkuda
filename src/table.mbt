///| MoonKUDA handle table: lifetime tracking without dereferencing handles.
///| Mirrors EwokOS KUDA's core discipline: a stale handle is rejected by the
///| table, never passed to the driver (which would touch freed memory).

///| Object kinds tracked by the table.
///| Only the kinds the engine actually manages are listed; CUDA
///| streams and events are not tracked by this table.
#derive(Debug, Eq)
pub enum ObjKind {
  Context
  Module
  Function
  Memory
}

///| A live object record: opaque driver handle + kind + owning context.
///| `id` is the MoonBit-issued id and is STORED IN the entry, never derived
///| from slot index. Reason: insert() reuses the first free slot, so slot
///| index and a monotonically increasing id diverge after any free. Looking
///| up by `id - 1` (the old bug) then returns the wrong object or a stale one.
struct Entry {
  id : UInt64
  handle : UInt64
  kind : ObjKind
  owner : UInt64   // 0 = no owner (e.g. context itself), else owning ctx id
  bytes : Int64    // allocation size for Memory, 0 otherwise
}

///| Registry keyed by a MoonBit-issued id (not the raw driver handle).
///| The driver handle is stored inside the entry for FFI calls.
pub struct Registry {
  mut next : UInt64
  entries : FixedArray[Entry?]
}

///| Create an empty registry with a fixed capacity.
pub fn Registry::new(cap : Int) -> Registry {
  let arr : FixedArray[Entry?] = FixedArray::make(cap, None)
  { next: 1UL, entries: arr }
}

///| Register an object; returns the MoonBit-issued id (0 on table full).
pub fn Registry::insert(self : Registry, handle : UInt64, kind : ObjKind,
                        owner : UInt64, bytes : Int64) -> UInt64 {
  let n = self.entries.length()
  let mut i = 0
  while i < n {
    match self.entries[i] {
      None => {
        let id = self.next
        self.next += 1UL
        self.entries[i] = Some({ id, handle, kind, owner, bytes })
        return id
      }
      _ => ()
    }
    i += 1
  }
  0UL
}

///| Look up a live entry by MoonBit id. None means stale/invalid handle.
///| Scan by stored id, NOT by slot index — slots are reused after remove().
pub fn Registry::get(self : Registry, id : UInt64) -> Entry? {
  if id == 0UL { return None }
  let n = self.entries.length()
  let mut i = 0
  while i < n {
    match self.entries[i] {
      Some(e) if e.id == id => return Some(e)
      _ => ()
    }
    i += 1
  }
  None
}

///| Is this id a live object of the given kind?
pub fn Registry::is_live(self : Registry, id : UInt64, kind : ObjKind) -> Bool {
  match self.get(id) {
    Some(e) => e.kind == kind
    None => false
  }
}

///| Get the raw driver handle for a live object, or 0 if stale.
pub fn Registry::handle(self : Registry, id : UInt64) -> UInt64 {
  match self.get(id) {
    Some(e) => e.handle
    None => 0UL
  }
}

///| Remove an object from the table. Returns true if it was live.
///| Match by stored id, not by slot index (which drifts after reuse).
pub fn Registry::remove(self : Registry, id : UInt64) -> Bool {
  if id == 0UL { return false }
  let n = self.entries.length()
  let mut i = 0
  while i < n {
    match self.entries[i] {
      Some(e) if e.id == id => { self.entries[i] = None; return true }
      _ => ()
    }
    i += 1
  }
  false
}

///| Cascade: remove every object owned by `owner`. Returns count removed.
pub fn Registry::remove_by_owner(self : Registry, owner : UInt64) -> Int {
  let n = self.entries.length()
  let mut removed = 0
  let mut i = 0
  while i < n {
    match self.entries[i] {
      Some(e) if e.owner == owner => {
        self.entries[i] = None
        removed += 1
      }
      _ => ()
    }
    i += 1
  }
  removed
}

// ---- Whitebox tests: handle lifetime & cascade ----

test "registry insert/get/liveness" {
  let r = Registry::new(4)
  let id1 = r.insert(123UL, Context, 0UL, 0L)
  let id2 = r.insert(456UL, Memory, id1, 4096L)
  assert_eq(id1, 1UL)
  assert_eq(id2, 2UL)
  assert_eq(r.is_live(id1, Context), true)
  assert_eq(r.is_live(id2, Memory), true)
  assert_eq(r.is_live(id2, Context), false)
  assert_eq(r.handle(id2), 456UL)
}

test "registry rejects stale handles" {
  let r = Registry::new(4)
  let id = r.insert(999UL, Module, 0UL, 0L)
  assert_eq(r.remove(id), true)
  assert_eq(r.is_live(id, Module), false)
  assert_eq(r.handle(id), 0UL)
  assert_eq(r.remove(id), false)
}

test "registry capacity full returns zero id" {
  let r = Registry::new(2)
  let a = r.insert(1UL, Context, 0UL, 0L)
  let b = r.insert(2UL, Context, 0UL, 0L)
  let c = r.insert(3UL, Context, 0UL, 0L)
  assert_eq(a, 1UL)
  assert_eq(b, 2UL)
  assert_eq(c, 0UL)
}

test "registry slot reuse keeps stale id invalid and new id distinct" {
  let r = Registry::new(4)
  let id1 = r.insert(111UL, Memory, 1UL, 64L)   // slot 0, id 1
  let id2 = r.insert(222UL, Memory, 1UL, 64L)   // slot 1, id 2
  assert_eq(r.remove(id1), true)                 // slot 0 freed
  let id3 = r.insert(333UL, Function, 1UL, 0L)   // reuses slot 0, id 3
  // old id must never resolve; id-1 slot arithmetic would wrongly return id3
  assert_eq(r.is_live(id1, Memory), false)
  assert_eq(r.get(id1) is None, true)
  // new id resolves to the NEW object only
  assert_eq(r.is_live(id3, Function), true)
  assert_eq(r.handle(id3), 333UL)
  assert_eq(r.is_live(id3, Memory), false)
  // untouched neighbour still correct
  assert_eq(r.handle(id2), 222UL)
  // stale id removal is a no-op, does not remove the reused slot
  assert_eq(r.remove(id1), false)
  assert_eq(r.is_live(id3, Function), true)
}

test "registry cascade remove by owner" {
  let r = Registry::new(8)
  let ctx = r.insert(100UL, Context, 0UL, 0L)
  let _m1 = r.insert(200UL, Memory, ctx, 1024L)
  let _m2 = r.insert(300UL, Memory, ctx, 2048L)
  let other = r.insert(400UL, Memory, 999UL, 512L)
  let n = r.remove_by_owner(ctx)
  assert_eq(n, 2)
  assert_eq(r.is_live(ctx, Context), true)
  assert_eq(r.is_live(other, Memory), true)
}
