///| Sectioned / IMRoPE rotation for qwen4exp-style attention.
///| Port of ggml_mrope_cache_init (is_imrope branch, ggml-cpu/ops.cpp, MIT —
///| see LICENSE.ggml): the first n_rot = 2*sum(sections) dims are rotated
///| NeoX-style (pair p with p + n_rot/2); each pair takes its angle from an
///| axis chosen by the interleaved mod-3 sector mapping, and each axis' angle
///| starts at its position and is multiplied by base^(-2/n_rot) every pair
///| (fork: theta_axis *= theta_scale inside the pair loop).
///|
///| For text inference llama-graph expands each token to positions
///| [p, p, p, 0] and sections[3] == 0, so every active pair shares one
///| position and the result is identical to standard NeoX rotary over n_rot
///| dims — that equivalence is pinned by the tests below.
pub fn rope_sectioned_apply(
  vec : Array[Float],
  positions : Array[Int],   // [t, h, x, z] axis positions
  sections : Array[Int],    // pair counts per axis, e.g. [11, 11, 10, 0]
  freq_base : Float,
) -> Unit {
  if sections.length() < 4 || positions.length() < 4 { return }
  let mut sect = 0
  for s in sections { sect = sect + s }
  let n_rot = sect * 2
  let n = vec.length()
  if n_rot <= 0 || n_rot > n { return }
  let half = n_rot / 2
  let scale = @math.powf(freq_base, (Float::from_int(-2)) / Float::from_int(n_rot))
  // fork advances all four axis thetas every pair; select first, then advance
  let mut th_t = Float::from_int(positions[0])
  let mut th_h = Float::from_int(positions[1])
  let mut th_w = Float::from_int(positions[2])
  let mut th_e = Float::from_int(positions[3])
  let lim_t = 3 * sections[0]
  let lim_h = 3 * sections[1]
  let lim_w = 3 * sections[2]
  for p in 0..<sect {
    let mut th = th_t
    if p % 3 == 1 && p < lim_h { th = th_h }
    else if p % 3 == 2 && p < lim_w { th = th_w }
    else if p % 3 == 0 && p < lim_t { th = th_t }
    else { th = th_e }
    let c = @math.cosf(th)
    let s = @math.sinf(th)
    let x0 = vec[p]
    let x1 = vec[p + half]
    vec[p] = x0 * c - x1 * s
    vec[p + half] = x0 * s + x1 * c
    th_t = th_t * scale
    th_h = th_h * scale
    th_w = th_w * scale
    th_e = th_e * scale
  }
}

fn rope_test_vec() -> Array[Float] {
  let v : Array[Float] = Array::make(64, (0.0 : Float))
  for i in 0..<64 { v[i] = Float::from_int(i) * (0.5 : Float) - (15.75 : Float) }
  v
}

fn rope_std_copy(src : Array[Float], pos : Int, freq_base : Float) -> Array[Float] {
  // plain NeoX-64 reference: angle_p = pos * scale^p, iterated like the fork
  let v : Array[Float] = Array::make(64, (0.0 : Float))
  for i in 0..<64 { v[i] = src[i] }
  let scale = @math.powf(freq_base, (Float::from_int(-2)) / Float::from_int(64))
  let mut th = Float::from_int(pos)
  for p in 0..<32 {
    let c = @math.cosf(th)
    let s = @math.sinf(th)
    let x0 = v[p]
    let x1 = v[p + 32]
    v[p] = x0 * c - x1 * s
    v[p + 32] = x0 * s + x1 * c
    th = th * scale
  }
  v
}

test "sectioned rope text case [p,p,p,0] equals standard NeoX-64" {
  let base = (10000000.0 : Float)
  let sections : Array[Int] = [11, 11, 10, 0]
  let a = rope_test_vec()
  let b = rope_test_vec()
  rope_sectioned_apply(a, [7, 7, 7, 0], sections, base)
  let expected = rope_std_copy(b, 7, base)
  for i in 0..<64 {
    let d = (a[i] - expected[i]).abs()
    assert_eq(d < (0.000001 : Float), true)
  }
}

test "sectioned rope interleaved sector mapping (hand-computed)" {
  let base = (10000000.0 : Float)
  let sections : Array[Int] = [11, 11, 10, 0]
  let scale = @math.powf(base, (Float::from_int(-2)) / Float::from_int(64))
  // hand-derived from the fork's is_imrope branch with positions [3,5,7,0]:
  //   p=0 -> sector%3==0,<33 -> t axis, angle = 3
  //   p=1 -> sector%3==1,<33 -> h axis, angle = 5*scale
  //   p=2 -> sector%3==2,<30 -> w axis, angle = 7*scale^2
  //   p=3 -> sector%3==0,<33 -> t axis, angle = 3*scale^3
  //   p=31-> sector%3==1,<33 -> h axis, angle = 5*scale^31
  let angles : Array[Float] = [
    (3.0 : Float),
    (5.0 : Float) * scale,
    (7.0 : Float) * scale * scale,
    (3.0 : Float) * scale * scale * scale,
  ]
  let mut last = Float::from_int(5)
  for _ in 0..<31 { last = last * scale }
  angles.push(last)  // p=31
  let ps : Array[Int] = [0, 1, 2, 3, 31]
  for k in 0..<5 {
    let v : Array[Float] = Array::make(64, (0.0 : Float))
    v[ps[k]] = (1.0 : Float)
    rope_sectioned_apply(v, [3, 5, 7, 0], sections, base)
    let c = @math.cosf(angles[k])
    let s = @math.sinf(angles[k])
    assert_eq((v[ps[k]] - c).abs() < (0.000001 : Float), true)
    assert_eq((v[ps[k] + 32] - s).abs() < (0.000001 : Float), true)
  }
}
