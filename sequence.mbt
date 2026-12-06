///| Sequence state machine and KV cache block management.
///| Pure MoonBit scheduling-layer elements: token accumulation, stop rules,
///| and a paged block table with copy-on-write prefix sharing.

///| Request lifecycle state.
#derive(Show, Eq, Debug)
pub enum Phase {
  Waiting
  Running
  Finished
}

///| One generation request. `tokens` starts with the prompt and grows by one
///| token per decode step. `cached` is how many tokens already have K/V in the
///| cache; `cow_shared` marks a block table shared with another sequence.
pub struct Sequence {
  id : Int
  tokens : Array[Int]
  prompt_len : Int
  max_tokens : Int
  eos_token : Int
  ignore_eos : Bool
  mut phase : Phase
  mut cached : Int
  mut kv_table : Array[Int]
  mut cow_shared : Bool
}

pub fn Sequence::new(id : Int, prompt : Array[Int], max_tokens : Int,
                     eos_token : Int, ignore_eos : Bool) -> Sequence {
  let copied : Array[Int] = []
  for t in prompt { copied.push(t) }
  {
    id: id,
    tokens: copied,
    prompt_len: prompt.length(),
    max_tokens: max_tokens,
    eos_token: eos_token,
    ignore_eos: ignore_eos,
    phase: Waiting,
    cached: 0,
    kv_table: [],
    cow_shared: false,
  }
}

///| Append a generated token and mark the sequence running.
pub fn Sequence::append(self : Sequence, tok : Int) -> Unit {
  self.tokens.push(tok)
  self.phase = Running
}

///| True when generation must stop: EOS reached (unless ignored) or the
///| max_tokens budget of *generated* tokens is exhausted.
pub fn Sequence::can_stop(self : Sequence) -> Bool {
  let generated = self.tokens.length() - self.prompt_len
  let eos_hit = !self.ignore_eos && self.eos_token >= 0 &&
                self.tokens.length() > 0 &&
                self.tokens[self.tokens.length() - 1] == self.eos_token
  eos_hit || generated >= self.max_tokens
}

pub fn Sequence::finish(self : Sequence) -> Unit { self.phase = Finished }

pub fn Sequence::last_token(self : Sequence) -> Int {
  self.tokens[self.tokens.length() - 1]
}

///| Generated tokens only (prompt excluded), for API output.
pub fn Sequence::completion(self : Sequence) -> Array[Int] {
  let out : Array[Int] = []
  for i in self.prompt_len..<self.tokens.length() { out.push(self.tokens[i]) }
  out
}

// ---------------------------------------------------------------------------
// KVStore: paged block table with refcount and copy-on-write prefix sharing
// ---------------------------------------------------------------------------

///| Each block records how many sequences reference it. When a shared block
///| is written, the caller must first `cow` it to obtain a private copy.
pub struct KVStore {
  block_size : Int
  free : Array[Int]
  refcount : Array[Int]
  capacity : Int
}

pub fn KVStore::new(block_size : Int, capacity : Int) -> KVStore {
  let free : Array[Int] = []
  let rc = Array::make(capacity, 0)
  for b in 0..<capacity { free.push(capacity - 1 - b) }
  { block_size: block_size, free: free, refcount: rc, capacity: capacity }
}

///| Allocate one block, or -1 when exhausted.
pub fn KVStore::alloc(self : KVStore) -> Int {
  if self.free.length() == 0 { return -1 }
  let b = self.free.pop().unwrap()
  self.refcount[b] = 1
  b
}

///| Release one reference; when it hits zero the block returns to the pool.
pub fn KVStore::release(self : KVStore, b : Int) -> Unit {
  if b < 0 || b >= self.capacity { return }
  let r = self.refcount[b] - 1
  self.refcount[b] = if r < 0 { 0 } else { r }
  if self.refcount[b] == 0 { self.free.push(b) }
}

///| Copy-on-write: if `b` is shared, allocate a private clone with refcount 1
///| and release one reference of the original; otherwise reuse `b`.
pub fn KVStore::cow(self : KVStore, b : Int) -> Int {
  if b < 0 || b >= self.capacity { return -1 }
  if self.refcount[b] <= 1 { return b }
  let nb = self.alloc()
  if nb >= 0 { self.release(b) }
  nb
}

///| Number of blocks needed to hold `tokens` tokens.
pub fn KVStore::blocks_for(self : KVStore, tokens : Int) -> Int {
  (tokens + self.block_size - 1) / self.block_size
}

///| Build a block table for a prompt, optionally sharing a prefix of `shared_len`
///| tokens with an existing table (refcount incremented on shared blocks).
pub fn KVStore::build_table(self : KVStore, tokens : Int,
                            shared : Array[Int], shared_len : Int) -> Array[Int] {
  let table : Array[Int] = []
  let need = self.blocks_for(tokens)
  let shared_blocks = self.blocks_for(shared_len)
  for i in 0..<need {
    if i < shared_blocks && i < shared.length() {
      let b = shared[i]
      if b >= 0 && b < self.capacity {
        self.refcount[b] = self.refcount[b] + 1
        table.push(b)
      } else {
        let nb = self.alloc()
        table.push(nb)
      }
    } else {
      let nb = self.alloc()
      table.push(nb)
    }
  }
  table
}

///| Free an entire block table.
pub fn KVStore::free_table(self : KVStore, table : Array[Int]) -> Unit {
  for b in table { self.release(b) }
}

///| Slot mapping: physical token slot for logical position `pos`.
pub fn KVStore::slot(self : KVStore, table : Array[Int], pos : Int) -> Int {
  let bi = pos / self.block_size
  let off = pos % self.block_size
  if bi < 0 || bi >= table.length() || table[bi] < 0 { return -1 }
  table[bi] * self.block_size + off
}

// ---- whitebox tests ----

test "sequence accumulates and stops on max_tokens" {
  let s = Sequence::new(0, [1, 2, 3], 2, -1, false)
  assert_eq(s.phase, Waiting)
  s.append(4)
  assert_eq(s.phase, Running)
  assert_eq(s.can_stop(), false)
  s.append(5)
  assert_eq(s.can_stop(), true)
  assert_eq(s.completion().length(), 2)
}

test "sequence does not alias the caller prompt" {
  let prompt : Array[Int] = [1, 2, 3]
  let s = Sequence::new(0, prompt, 4, -1, false)
  s.append(9)
  assert_eq(prompt.length(), 3)
  assert_eq(prompt[2], 3)
}

test "sequence stops on eos unless ignored" {
  let s = Sequence::new(0, [1], 100, 42, false)
  s.append(42)
  assert_eq(s.can_stop(), true)
  let s2 = Sequence::new(1, [1], 2, 42, true)
  s2.append(42)
  assert_eq(s2.can_stop(), false)
}

test "kvstore alloc release and exhaustion" {
  let kvs = KVStore::new(4, 2)
  assert_eq(kvs.alloc(), 0)
  assert_eq(kvs.alloc(), 1)
  assert_eq(kvs.alloc(), -1)
  kvs.release(0)
  assert_eq(kvs.alloc(), 0)
}

test "kvstore cow clones only shared blocks" {
  let kvs = KVStore::new(4, 4)
  let b = kvs.alloc()
  kvs.release(b) // refcount back to 0 but keep b value for explicit share test
  let b0 = kvs.alloc()
  kvs.refcount[b0] = 2 // simulate two sharers
  let private_block = kvs.cow(b0)
  assert_eq(private_block == b0, false)
  assert_eq(kvs.refcount[private_block], 1)
  assert_eq(kvs.refcount[b0], 1)
}

test "kvstore block table, prefix sharing and slot mapping" {
  let kvs = KVStore::new(4, 16)
  let t1 = kvs.build_table(10, [], 0)
  assert_eq(t1.length(), 3)
  let t2 = kvs.build_table(8, t1, 4)
  assert_eq(t2.length(), 2)
  assert_eq(t2[0], t1[0]) // shared first block
  assert_eq(kvs.refcount[t1[0]], 2)
  assert_eq(kvs.slot(t1, 0), t1[0] * 4)
  assert_eq(kvs.slot(t1, 5), t1[1] * 4 + 1)
  kvs.free_table(t1)
  kvs.free_table(t2)
}
