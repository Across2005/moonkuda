///| Join strings with a separator.
///| (Array::to_string is deprecated for collections, and the engine package
///| deliberately has no debug dependency.)
pub fn join_strings(items : Array[String], sep : String) -> String {
  let mut out = ""
  let mut first = true
  for s in items {
    if first {
      out = out + s
      first = false
    } else {
      out = out + sep + s
    }
  }
  out
}