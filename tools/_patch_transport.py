p = r"E:/A3.8/release/moonkuda/src/engine/transport.mbt"
d = open(p,'rb').read()

old = b'''test "pinned staging + async H2D round-trips (skipped without driver)" {
  match transport_init() {
    Err(_) => { assert_eq(true, true) }  // no driver: transport is opt-in
    Ok(_) => {'''
new = b'''test "pinned staging + async H2D round-trips on the real device" {
  match transport_init() {
    // No driver: the transport was NOT verified.  Failing loudly keeps a
    // driver-less run from masquerading as a verified transport layer.
    Err(_) => { assert_eq("no CUDA driver: transport NOT verified", "transport verified") }
    Ok(_) => {'''
assert d.count(old)==1
d = d.replace(old,new)
open(p,'wb').write(d)
print("transport test hardened")
