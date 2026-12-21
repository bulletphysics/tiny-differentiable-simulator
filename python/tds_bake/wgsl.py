"""tds_bake's kernels in WGSL, for WebGPU: a translation of the CUDA kernels
that bake generates (kernels_cuda.cu), as a third backend next to the CPU and
CUDA ones. The host (a browser, Dawn, wgpu) compiles and runs them.

  python -m tds_bake wgsl w.json --out web/kernels   (or an example, or the
                                                       directory of a baked world)
  tds_bake.wgsl.translate(baked_or_directory, out_dir)

The generated code is a small, regular subset of C++, which this translates
line by line:
  * the segment functions `template <typename Float> TDS_KERNEL_FUNCTION void
    NAME_K(const int s, const Float* a, ..., Float* scratch, const int ss)`:
    `Float v1, v2, ...;` declarations, `x = expr;` assignments,
    `if( c ) { ... } else { ... }`, the arrays as `name[k * s]` (scratch:
    `scratch[k * ss]`), `Float(literal)`, sqrt, fabs, sin, cos, exp, log;
  * the __global__ wrappers, which call segment K of world i with every array
    offset by i, or (a loop function, such as the PGS iterations of the split
    solver) call the one segment `iterations` times, alternating between the
    output and scratch.
Anything outside that subset stops the translation with the line it could not
translate, rather than producing different code.

Each segment becomes a compute entry point NAME_K, one invocation per world in
workgroups of 64; run them in order (a segment hands the next its live values
in scratch). The arrays keep tds_bake's (dim, N) layout: row k of world w at
k * stride + w. A function's arrays are bound in the order of kernels.json
(its inputs, its outputs, then scratch, when it has one) from @binding(1),
after the uniform P { num_worlds, stride, iterations, pad } at @binding(0)
(iterations: of a loop function; the others ignore it). kernels_wgsl.json
lists each function's file, entry points, bindings and arrays.

The arithmetic is the same, in the same order. WGSL implementations may fuse
a * b + c and divide less exactly than a correctly rounded division, as CUDA
does with fast math, so results agree with the CPU kernels to float rounding
(the Wuji hand's step: 2e-4 in its state after one step), not bit for bit.
"""

import json
import os
import re
import shutil

FUNC = re.compile(r"^TDS_KERNEL_FUNCTION void (\w+?)_(\d+)\((.*)\) \{$")
DECL = re.compile(r"^\s*Float ([\w, ]+);$")
INDEX = re.compile(r"\b(\w+)\[(\d+) \* (ss|s)\]")
FLOAT_CTOR = re.compile(r"\bFloat\(")
ALLOWED = re.compile(r"^[\w\s\[\]\(\)\.\+\-\*/<>=!&|;,{}]*$")
FORBIDDEN = re.compile(
    r"\b(for|while|do|switch|goto|return|Float|double|float|int|unsigned|"
    r"auto|const|static|struct)\b")
WRAPPER = re.compile(
    r'^extern "C" __global__ void tds_kernel_(\w+?)_(\d+)_float\(')
ASSIGN = re.compile(r"^(\s*)([^=]+?) = (.*);$")
# C math functions of the generated code and their WGSL names
MATH = {"fabs": "abs", "sqrt": "sqrt", "sin": "sin", "cos": "cos",
        "exp": "exp", "log": "log", "tan": "tan", "atan": "atan",
        "asin": "asin", "acos": "acos", "tanh": "tanh", "atan2": "atan2",
        "floor": "floor", "ceil": "ceil"}   # (not pow: WGSL's is undefined for x < 0)
CALL = re.compile(r"\b([A-Za-z_]\w*)\(")

# terms of a sum per statement: WGSL compilers stop at an expression depth of
# 512 (Tint), which a long sum of products of the generated code exceeds
CHUNK = 128


class TranslationError(ValueError):
  pass


def _split_terms(rhs):
  """The top-level terms of a sum (outside parentheses and brackets):
  [(op, text)], op "+" or "-" (the first term's "+")."""
  terms, depth, start, op = [], 0, 0, "+"
  for i, c in enumerate(rhs):
    if c in "([":
      depth += 1
    elif c in ")]":
      depth -= 1
    elif c in "+-" and depth == 0 and i > 0:
      # a binary operator follows an operand (the sign of a float's exponent,
      # 1e-06, does not)
      j = i - 1
      while j >= 0 and rhs[j] == " ":
        j -= 1
      if (j >= 0 and (rhs[j].isalnum() or rhs[j] in ")]_") and
          not (rhs[j] in "eE" and j > 0 and rhs[j - 1].isdigit())):
        terms.append((op, rhs[start:i].strip()))
        op, start = c, i + 1
  terms.append((op, rhs[start:].strip()))
  return terms


class _Writer:

  def __init__(self):
    self.accumulators = 0

  def split_long_sum(self, line):
    """x = t1 + t2 - ... with more than CHUNK terms as partial sums in a
    temporary, in the same left-to-right order (((t1 + t2) - t3) + ...: the
    same arithmetic), so that no expression is deeper than CHUNK."""
    m = ASSIGN.match(line)
    if not m or line.count("+") + line.count("-") < CHUNK:
      return [line]
    indent, lhs, rhs = m.groups()
    terms = _split_terms(rhs)
    if len(terms) <= CHUNK:
      return [line]
    self.accumulators += 1
    acc = "acc%d" % self.accumulators
    first = terms[0][1] + "".join(" %s %s" % t for t in terms[1:CHUNK])
    out = ["%svar %s: f32 = %s;" % (indent, acc, first)]
    for c in range(CHUNK, len(terms), CHUNK):
      out.append("%s%s = %s%s;" % (indent, acc, acc, "".join(
          " %s %s" % t for t in terms[c:c + CHUNK])))
    out.append("%s%s = %s;" % (indent, lhs, acc))
    return out


def _translate_line(line, where, arrays):
  t = line.rstrip()
  if t.strip().startswith("//"):
    return t  # WGSL's comments are C's
  if not ALLOWED.match(t):
    raise TranslationError("%s: cannot translate: %s" % (where, t.strip()))
  for m in CALL.finditer(t):
    if m.group(1) not in MATH and m.group(1) not in ("if", "Float"):
      raise TranslationError("%s: unknown function %s in: %s" %
                             (where, m.group(1), t.strip()))
  for m in INDEX.finditer(t):
    if m.group(1) not in arrays:
      raise TranslationError("%s: unknown array %s in: %s" %
                             (where, m.group(1), t.strip()))
  t = INDEX.sub(lambda m: "%s[%su * %s + w]" % m.groups(), t)
  t = FLOAT_CTOR.sub("f32(", t)
  t = CALL.sub(lambda m: (MATH.get(m.group(1), m.group(1))) + "(", t)
  if FORBIDDEN.search(t):
    raise TranslationError("%s: cannot translate: %s" % (where, t.strip()))
  return t


def _parse(source):
  """The segment bodies {function: {k: [lines]}} and the CUDA wrappers of
  the float kernels {function: {k: [lines]}} of kernels_cuda.cu."""
  src = source.split("\n")

  def block(i):
    body, depth = [], 1
    while True:
      line = src[i]
      depth += line.count("{") - line.count("}")
      if depth == 0:
        return body, i
      body.append(line)
      i += 1

  bodies, wrappers = {}, {}
  i = 0
  while i < len(src):
    line = src[i].strip()
    m = FUNC.match(line)
    if m and src[i - 1].strip() == "template <typename Float>":
      body, i = block(i + 1)
      bodies.setdefault(m.group(1), {})[int(m.group(2))] = body
    m = WRAPPER.match(line)
    if m:
      body, i = block(i + 1)
      wrappers.setdefault(m.group(1), {})[int(m.group(2))] = body
    i += 1
  return bodies, wrappers


def _check_wrapper(name, k, wrapper, loop):
  """The wrapper must be one of the two forms tds_bake generates, the ones
  the WGSL entry points reproduce (KernelCodegen::world_body)."""
  text = "\n".join(l.strip() for l in wrapper)
  call = re.findall(r"_kernels::(\w+)<float>\(stride, (.*), stride\);", text)
  if len(call) != 1 or call[0][0] != "%s_%d" % (name, k):
    raise TranslationError("%s_%d: unexpected CUDA kernel:\n%s" %
                           (name, k, text))
  args = [a.strip() for a in call[0][1].split(",")]
  if not loop:
    if "for (" in text or any(not a.endswith(" + i") for a in args):
      raise TranslationError("%s_%d: unexpected CUDA kernel:\n%s" %
                             (name, k, text))
    return
  if "tmp = tds_x" in text:
    raise TranslationError(
        "%s: a loop function with a private loop state (private_dim) is not "
        "supported yet" % name)
  if ("for (int tds_it = 0; tds_it < iterations; ++tds_it)" not in text or
      "tds_x" not in args or args[-2:] != ["tds_y", "scratch + i"] or
      "if (iterations <= 0)" not in text):
    raise TranslationError("%s_%d: unexpected loop kernel:\n%s" %
                           (name, k, text))


def _rename_arrays(lines, renames):
  """Renames arrays in translated lines: renames {name: (array, row offset)}."""
  pattern = re.compile(r"\b(%s)\[(\d+)u \* s \+ w\]" %
                       "|".join(re.escape(n) for n in renames))

  def sub(m):
    array, offset = renames[m.group(1)]
    return "%s[%du * s + w]" % (array, int(m.group(2)) + offset)

  return [pattern.sub(sub, l) for l in lines]


def translate(baked, out_dir, verbose=True):
  """Writes out_dir/kernels_<function>.wgsl for every function of a baked
  world (a BakedWorld or its directory) and out_dir/kernels_wgsl.json, the
  index of entry points and bindings. Returns the index."""
  directory = getattr(baked, "directory", baked)
  with open(os.path.join(directory, "kernels.json")) as f:
    meta = json.load(f)
  with open(os.path.join(directory, "kernels_cuda.cu")) as f:
    bodies, wrappers = _parse(f.read())
  functions = {f["name"]: f for f in meta["functions"]}
  os.makedirs(out_dir, exist_ok=True)
  index = {"format": "tds_kernels_wgsl", "version": 2, "name": meta["name"],
           "source": "kernels_cuda.cu", "layout": "row k of world w at "
           "k * stride + w", "params": ["num_worlds", "stride", "iterations",
                                        "pad"],
           "constants": meta.get("constants", {}), "functions": {}}
  for name, f in functions.items():
    segs = bodies.get(name)
    if not segs:
      raise TranslationError("%s: no segments in kernels_cuda.cu" % name)
    loop = f.get("loop_input", "")
    if sorted(segs) != list(range(len(segs))) or (loop and len(segs) != 1):
      raise TranslationError("%s: unexpected segments %s" % (name,
                                                             sorted(segs)))
    for k in segs:
      _check_wrapper(name, k, wrappers.get(name, {}).get(k, []), loop)
    arrays = ([a["name"] for a in f["inputs"]] +
              [a["name"] for a in f["outputs"]])
    if f["scratch_dim"] > 0 or len(segs) > 1:
      arrays.append("scratch")
    known = set(arrays) | {"scratch"}
    writer = _Writer()
    lines = [
        "// %s: %s, translated from tds_bake's kernels_cuda.cu by "
        "tds_bake.wgsl." % (meta["name"], name),
        "// Inputs: " + ", ".join("%s[%d]" % (a["name"], a["dim"])
                                 for a in f["inputs"]) + "; outputs: " +
        ", ".join("%s[%d]" % (a["name"], a["dim"]) for a in f["outputs"]) +
        "; scratch[%d]. Row k of world w at k * stride + w." %
        f["scratch_dim"],
        "struct Params { num_worlds: u32, stride: u32, iterations: i32, "
        "pad: u32 }",
        "@group(0) @binding(0) var<uniform> P: Params;"]
    for b, a in enumerate(arrays):
      lines.append("@group(0) @binding(%d) var<storage, read_write> %s: "
                   "array<f32>;" % (b + 1, a))
    entries = []
    for k in sorted(segs):
      where = "%s_%d" % (name, k)
      decls, body = [], []
      for line in segs[k]:
        d = DECL.match(line)
        if d:
          decls += ["  var %s: f32;" % v.strip() for v in d.group(1).split(",")]
        elif line.strip():
          body += writer.split_long_sum(_translate_line(line, where, known))
      out = ["@compute @workgroup_size(64)",
             "fn %s(@builtin(global_invocation_id) gid: vec3<u32>) {" % where,
             "  let w = gid.x;",
             "  if (w >= P.num_worlds) { return; }",
             "  let s = P.stride;",
             "  let ss = P.stride;"] + decls
      if not loop:
        out += body
      else:
        # KernelCodegen's loop: iteration it reads x (lambda_init in the
        # first, then the previous output) and writes y, alternating between
        # the output and scratch so that the last one writes the output. Here
        # x0 is first copied (exactly) to the array the first iteration reads
        # in that alternation, so that two variants of the body do it all.
        out_name, n = f["outputs"][0]["name"], f["outputs"][0]["dim"]
        if "scratch" in "\n".join(body):
          raise TranslationError("%s: a loop body uses scratch" % where)
        first = ("  if (P.iterations %% 2 == 0) { %s[k * s + w] = %s[k * s + "
                 "w]; } else { scratch[k * s + w] = %s[k * s + w]; }" %
                 (out_name, loop, loop))
        out += [
            "  if (P.iterations <= 0) {",
            "    for (var k = 0u; k < %du; k++) { %s[k * s + w] = %s[k * s + "
            "w]; }" % (n, out_name, loop),
            "    return;",
            "  }",
            "  for (var k = 0u; k < %du; k++) {" % n, first, "  }",
            "  for (var it = 0; it < P.iterations; it++) {",
            "    if ((P.iterations - 1 - it) % 2 == 0) {",
            "      // x: scratch, y: %s" % out_name]
        out += ["    " + l for l in _rename_arrays(body, {
            loop: ("scratch", 0), out_name: (out_name, 0)})]
        out += ["    } else {",
                "      // x: %s, y: scratch" % out_name]
        out += ["    " + l for l in _rename_arrays(body, {
            loop: (out_name, 0), out_name: ("scratch", 0)})]
        out += ["    }", "  }"]
      out.append("}")
      lines += out
      entries.append(where)
    path = os.path.join(out_dir, "kernels_%s.wgsl" % name)
    with open(path, "w") as fh:
      fh.write("\n".join(lines) + "\n")
    entry = {"file": os.path.basename(path), "entries": entries,
             "bindings": arrays, "inputs": f["inputs"],
             "outputs": f["outputs"], "scratch_dim": f["scratch_dim"]}
    if loop:
      entry["loop_input"] = loop
      entry["default_iterations"] = f.get("default_iterations", 1)
    index["functions"][name] = entry
    if verbose:
      print("%s: %d entry point%s, %d KB" % (
          name, len(entries), "" if len(entries) == 1 else "s",
          os.path.getsize(path) // 1024))
  with open(os.path.join(out_dir, "kernels_wgsl.json"), "w") as fh:
    json.dump(index, fh, indent=1)
  return index


def write_reference(baked, out_dir, num_worlds=64, steps=20, backend="cuda",
                    seed=1, verbose=True):
  """A check of the WGSL kernels against the CUDA (or CPU) kernels: runs the
  world's functions, in the order of kernels.json, on num_worlds worlds with
  random controls after steps time steps, and writes each function's inputs
  and outputs to out_dir/reference.bin (float32, the (dim, N) arrays one
  after another) and reference.json, and the page out_dir/check.html, which
  runs the WGSL kernels on the same inputs in a WebGPU browser and compares
  the outputs. Serve out_dir (python -m http.server -d OUT_DIR) and open
  check.html."""
  import numpy as np
  batch = baked.batch(num_worlds, backend=backend, precision="float")
  rng = np.random.default_rng(seed)
  control = batch.get("control")
  if control.shape[1] > 0:
    batch.set("control", control + rng.normal(0, 0.05, control.shape))
  for _ in range(steps):
    batch.step()
  batch.synchronize()
  b = batch._batch
  chunks, offset, functions = [], 0, []

  def add(name):
    nonlocal offset
    b.download(name)
    a = np.ascontiguousarray(np.array(b.array(name), dtype=np.float32))
    chunks.append(a.tobytes())
    entry = {"name": name, "offset": offset, "dim": int(a.shape[0])}
    offset += a.nbytes
    return entry

  with open(os.path.join(baked.directory, "kernels.json")) as f:
    meta = json.load(f)
  for f in meta["functions"]:
    iterations = batch.iterations if f.get("loop_input") else 1
    inputs = [add(a["name"]) for a in f["inputs"]]
    b.launch(f["name"], iterations=iterations)
    batch.synchronize()
    outputs = [add(a["name"]) for a in f["outputs"]]
    functions.append({"name": f["name"], "iterations": iterations,
                      "inputs": inputs, "outputs": outputs})
  os.makedirs(out_dir, exist_ok=True)
  with open(os.path.join(out_dir, "reference.bin"), "wb") as fh:
    for c in chunks:
      fh.write(c)
  with open(os.path.join(out_dir, "reference.json"), "w") as fh:
    json.dump({"name": meta["name"], "num_worlds": num_worlds,
               "backend": backend, "device": batch.device_name,
               "steps": steps, "seed": seed, "functions": functions}, fh,
              indent=1)
  shutil.copy(os.path.join(os.path.dirname(__file__), "wgsl_check.html"),
              os.path.join(out_dir, "check.html"))
  if verbose:
    print("reference: %d worlds on %s, %.1f MB" % (
        num_worlds, batch.device_name, offset / 1e6))
