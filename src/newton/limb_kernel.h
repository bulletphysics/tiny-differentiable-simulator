// MuJoCo's step for a legged robot on LANES (1, 2, 4 or 8) GPU threads a world, in registers. With LANES = 1 the same file is
// plain C++ for the CPU.
//
// The robot is a trunk (the free root and every body with several limbs behind it) with limbs: chains of links on hinges or
// ball joints. A lane owns one limb, or several short ones, and keeps it in registers. All lanes compute the trunk alike, so
// they only communicate to add up what the limbs do to it.
//
// The equations are those of newton_kernel.h: implicitfast or Euler, soft contacts with the plane z = PLANE_Z, pyramidal
// friction, limits of hinges, the primal Newton method from the last step's accelerations. A Newton step solves
//   (M + J' D J) dx = -gradient      (J, D: the rows that push)
// J' D J is a 6 x 6 stiffness on a touching body, or armature on a joint at its limit. So the step is one pass of the
// articulated-body algorithm, O(n), instead of a sparse factorization, and the gradient is one pass of inverse dynamics.
//
// The generated preamble (tds_bake/coop/limbs.py) defines
//   LANES, LEVELS (links a lane), TRUNK (trunk bodies), and per level or trunk body: is it a ball joint, its parent, the
//   number of contact points; the tables K_* (lane, slot): slots 0 .. LEVELS - 1 are the lane's links, then the trunk.
// A lane without a link at some level has a massless one on a locked joint there.
//
// Conventions: world axes; spatial quantities [angular; linear] at the body's joint anchor; linear accelerations minus
// gravity. A hinge turns about the z axis of its link's frame.

// ------------------------------------------------------------------------------------------------ CUDA or C++
#ifdef __CUDACC__
#define FN __device__ __forceinline__
namespace {
FN float quotient(float a, float b) { return __fdividef(a, b); }
FN void sine_cosine(float x, float& s, float& c) { sincosf(x, &s, &c); }
FN int lowest_bit(unsigned m) { return __ffs(m) - 1; }
// The threads of a warp: values of the lane `other` lanes away, and votes
FN float from_lane(int other, float v) { return __shfl_xor_sync(0xffffffffu, v, other); }
FN bool all(bool p) { return __all_sync(0xffffffffu, p); }
FN bool any(bool p) { return __any_sync(0xffffffffu, p); }
#else
#include <math.h>
#include <stddef.h>
#define FN inline
namespace {  // (so that a program can link the files of several robots)
static_assert(LANES == 1, "one lane a world on the CPU");
FN float quotient(float a, float b) { return a / b; }
FN float rsqrtf(float x) { return 1.0f / sqrtf(x); }
FN void sine_cosine(float x, float& s, float& c) { s = sinf(x); c = cosf(x); }
FN int lowest_bit(unsigned m) { return __builtin_ctz(m); }
FN float from_lane(int, float v) { return v; }
FN bool all(bool p) { return p; }
FN bool any(bool p) { return p; }
#endif

// ------------------------------------------------------------------------------------------------ vectors, rotations
struct V3 { float x, y, z; };
struct Q4 { float w, x, y, z; };
struct S3 { float xx, yy, zz, xy, xz, yz; };  // symmetric
struct M3 { V3 a, b, c; };                    // columns
FN V3 v3(const float* p) { return {p[0], p[1], p[2]}; }
FN V3 operator+(V3 a, V3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
FN V3 operator-(V3 a, V3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
FN V3 operator-(V3 a) { return {-a.x, -a.y, -a.z}; }
FN V3 operator*(float s, V3 a) { return {s * a.x, s * a.y, s * a.z}; }
FN float dot(V3 a, V3 b) { return fmaf(a.x, b.x, fmaf(a.y, b.y, a.z * b.z)); }
FN V3 cross(V3 a, V3 b) { return {fmaf(a.y, b.z, -(a.z * b.y)), fmaf(a.z, b.x, -(a.x * b.z)), fmaf(a.x, b.y, -(a.y * b.x))}; }
FN V3 axpy(float s, V3 a, V3 b) { return {fmaf(s, a.x, b.x), fmaf(s, a.y, b.y), fmaf(s, a.z, b.z)}; }  // s a + b
FN V3 mul(const M3& R, V3 v) { return axpy(v.x, R.a, axpy(v.y, R.b, v.z * R.c)); }
FN V3 tmul(const M3& R, V3 v) { return {dot(R.a, v), dot(R.b, v), dot(R.c, v)}; }
FN M3 mul(const M3& A, const M3& B) { return {mul(A, B.a), mul(A, B.b), mul(A, B.c)}; }
FN V3 col(const S3& S, int k) { return k == 0 ? V3{S.xx, S.xy, S.xz} : k == 1 ? V3{S.xy, S.yy, S.yz} : V3{S.xz, S.yz, S.zz}; }
FN V3 mul(const S3& S, V3 v) { return {dot(col(S, 0), v), dot(col(S, 1), v), dot(col(S, 2), v)}; }
FN S3 operator+(const S3& a, const S3& b) { return {a.xx + b.xx, a.yy + b.yy, a.zz + b.zz, a.xy + b.xy, a.xz + b.xz, a.yz + b.yz}; }
FN S3 operator-(const S3& a, const S3& b) { return {a.xx - b.xx, a.yy - b.yy, a.zz - b.zz, a.xy - b.xy, a.xz - b.xz, a.yz - b.yz}; }
FN M3 operator+(const M3& a, const M3& b) { return {a.a + b.a, a.b + b.b, a.c + b.c}; }
FN S3 outer(float s, V3 u) {  // s u u'
  const V3 t = s * u;
  return {t.x * u.x, t.y * u.y, t.z * u.z, t.x * u.y, t.x * u.z, t.y * u.z};
}
// The inverse of a positive definite matrix from its L D L' factors. (Cofactors cancel in single precision when a stiff
// contact sits on one edge of a foot.)
FN S3 inv(const S3& s) {
  const float d0 = quotient(1.0f, s.xx), l1 = s.xy * d0, l2 = s.xz * d0;
  const float a = fmaf(-l1, s.xy, s.yy), b = fmaf(-l1, s.xz, s.yz), c0 = fmaf(-l2, s.xz, s.zz);
  const float d1 = quotient(1.0f, a), l3 = b * d1, d2 = quotient(1.0f, fmaf(-l3, b, c0));
  const float m2 = fmaf(l1, l3, -l2);  // inv(L), last row: m2, -l3, 1
  return {fmaf(m2 * m2, d2, fmaf(l1 * l1, d1, d0)), fmaf(l3 * l3, d2, d1), d2, fmaf(-m2 * l3, d2, -l1 * d1), m2 * d2, -l3 * d2};
}
FN S3 rot(const M3& R, const float* s) {  // R S R', s: xx yy zz xy xz yz
  const V3 a = axpy(s[0], R.a, axpy(s[3], R.b, s[4] * R.c)), b = axpy(s[3], R.a, axpy(s[1], R.b, s[5] * R.c)),
           c = axpy(s[4], R.a, axpy(s[5], R.b, s[2] * R.c));
  return {a.x * R.a.x + b.x * R.b.x + c.x * R.c.x, a.y * R.a.y + b.y * R.b.y + c.y * R.c.y, a.z * R.a.z + b.z * R.b.z + c.z * R.c.z,
          a.x * R.a.y + b.x * R.b.y + c.x * R.c.y, a.x * R.a.z + b.x * R.b.z + c.x * R.c.z, a.y * R.a.z + b.y * R.b.z + c.y * R.c.z};
}
FN Q4 qmul(Q4 a, Q4 b) {
  return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
          a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
FN Q4 qnorm(Q4 q) {
  const float s = rsqrtf(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
  return {q.w * s, q.x * s, q.y * s, q.z * s};
}
FN M3 q2m(Q4 q) {
  const float x2 = q.x + q.x, y2 = q.y + q.y, z2 = q.z + q.z;
  const float xx = q.x * x2, yy = q.y * y2, zz = q.z * z2, xy = q.x * y2, xz = q.x * z2, yz = q.y * z2;
  const float wx = q.w * x2, wy = q.w * y2, wz = q.w * z2;
  return {{1.0f - yy - zz, xy + wz, xz - wy}, {xy - wz, 1.0f - xx - zz, yz + wx}, {xz + wy, yz - wx, 1.0f - xx - yy}};
}
// q exp(v), sine and cosine of |v| / 2 by their series: a step turns a joint by well under a radian
FN Q4 qstep(Q4 q, V3 v) {
  const float t = 0.25f * dot(v, v);
  const float s = 0.5f * fmaf(t, fmaf(t, fmaf(t, -1.0f / 5040.0f, 1.0f / 120.0f), -1.0f / 6.0f), 1.0f);
  const float c = fmaf(t, fmaf(t, fmaf(t, -1.0f / 720.0f, 1.0f / 24.0f), -0.5f), 1.0f);
  return qnorm(qmul(q, {c, s * v.x, s * v.y, s * v.z}));
}
FN V3 qlog(Q4 q) {  // the rotation vector, of an angle in [-pi, pi] (mju_quat2Vel)
  const float n = sqrtf(q.x * q.x + q.y * q.y + q.z * q.z);
  const float s = n > 1e-9f ? 2.0f * atan2f(q.w < 0.0f ? -n : n, fabsf(q.w)) / n : 2.0f;
  return {s * q.x, s * q.y, s * q.z};
}

// ------------------------------------------------------------------------------------------------ articulated bodies
// [N; F] = [A B; B' M] [alpha; a] + [n; f] at a point: the wrench that gives the (articulated) body these accelerations
struct AI { S3 A; M3 B; S3 M; V3 n, f; };
struct Rigid { S3 J; V3 mc; float m; V3 n, f; };  // a rigid body at its joint anchor: B = [mc]x, M = m 1

FN Rigid rigid(const M3& R, V3 w, const float* k) {  // k: mass, m com, inertia at the anchor (link frame)
  Rigid r;
  r.m = k[0];
  r.mc = mul(R, v3(k + 1));
  r.J = rot(R, k + 4);
  r.n = cross(w, mul(r.J, w));
  r.f = cross(w, cross(w, r.mc));
  return r;
}
FN void add(AI& I, const Rigid& r) {  // its inertia
  I.A = I.A + r.J;
  I.B.a.y += r.mc.z; I.B.a.z -= r.mc.y; I.B.b.x -= r.mc.z; I.B.b.z += r.mc.x; I.B.c.x += r.mc.y; I.B.c.y -= r.mc.x;
  I.M.xx += r.m; I.M.yy += r.m; I.M.zz += r.m;
}
FN void add(AI& I, const AI& r) { I.A = I.A + r.A; I.B = I.B + r.B; I.M = I.M + r.M; I.n = I.n + r.n; I.f = I.f + r.f; }
FN S3 pick(bool c, const S3& s) { return {c ? s.xx : 0.0f, c ? s.yy : 0.0f, c ? s.zz : 0.0f, c ? s.xy : 0.0f, c ? s.xz : 0.0f, c ? s.yz : 0.0f}; }
FN V3 pick(bool c, V3 v) { return {c ? v.x : 0.0f, c ? v.y : 0.0f, c ? v.z : 0.0f}; }
FN AI pick(bool c, const AI& I) {  // I or nothing
  return {pick(c, I.A), {pick(c, I.B.a), pick(c, I.B.b), pick(c, I.B.c)}, pick(c, I.M), pick(c, I.n), pick(c, I.f)};
}
FN V3 pick(bool c, V3 a, V3 b) { return {c ? a.x : b.x, c ? a.y : b.y, c ? a.z : b.z}; }

// Seen from p instead of b, r = b - p
FN void shift(AI& I, V3 r) {
  const M3 B1 = {I.B.a + cross(r, col(I.M, 0)), I.B.b + cross(r, col(I.M, 1)), I.B.c + cross(r, col(I.M, 2))};
  // A - B [r]x - (B1 [r]x)'
  const V3 p0 = r.z * I.B.b - r.y * I.B.c, p1 = r.x * I.B.c - r.z * I.B.a, p2 = r.y * I.B.a - r.x * I.B.b;
  const V3 q0 = r.z * B1.b - r.y * B1.c, q1 = r.x * B1.c - r.z * B1.a, q2 = r.y * B1.a - r.x * B1.b;
  I.A = {I.A.xx - p0.x - q0.x, I.A.yy - p1.y - q1.y, I.A.zz - p2.z - q2.z, I.A.xy - p1.x - q0.y, I.A.xz - p2.x - q0.z, I.A.yz - p2.y - q1.z};
  I.n = I.n + cross(r, I.f);
  I.B = B1;
}

// Eliminate a ball joint at the point: torque tau - S y on the body for the relative acceleration y = alpha_b - alpha_p.
// Afterwards alpha_b = c + P alpha_p - E a.
struct Ball { V3 c; M3 P, E; };
FN Ball eliminate(AI& I, const S3& S, V3 tau) {
  Ball j;
  const S3 D = inv(I.A + S);
  j.P = {mul(D, col(S, 0)), mul(D, col(S, 1)), mul(D, col(S, 2))};
  j.E = {mul(D, I.B.a), mul(D, I.B.b), mul(D, I.B.c)};
  j.c = mul(D, tau - I.n);
  const V3 a0 = col(I.A, 0), a1 = col(I.A, 1), a2 = col(I.A, 2);
  I.A = {dot(a0, j.P.a), dot(a1, j.P.b), dot(a2, j.P.c), dot(a0, j.P.b), dot(a0, j.P.c), dot(a1, j.P.c)};
  I.M = {I.M.xx - dot(I.B.a, j.E.a), I.M.yy - dot(I.B.b, j.E.b), I.M.zz - dot(I.B.c, j.E.c),
         I.M.xy - dot(I.B.a, j.E.b), I.M.xz - dot(I.B.a, j.E.c), I.M.yz - dot(I.B.b, j.E.c)};
  I.n = tau - mul(S, j.c);
  I.f = I.f + tmul(I.B, j.c);
  I.B = {tmul(j.P, I.B.a), tmul(j.P, I.B.b), tmul(j.P, I.B.c)};
  return j;
}

// Eliminate a hinge with the axis u and the diagonal term s. Afterwards its acceleration is g - UA . alpha_p - UB . a
struct Hinge { V3 UA, UB; float g; };
FN Hinge eliminate(AI& I, V3 u, float s, float tau) {
  Hinge j;
  const V3 UA = mul(I.A, u), UB = tmul(I.B, u);
  const float di = quotient(1.0f, dot(u, UA) + s);
  j.g = di * (tau - dot(u, I.n));
  I.n = I.n + j.g * UA;
  I.f = I.f + j.g * UB;
  j.UA = di * UA;
  j.UB = di * UB;
  I.A = I.A - outer(di, UA);
  I.B = {axpy(-j.UB.x, UA, I.B.a), axpy(-j.UB.y, UA, I.B.b), axpy(-j.UB.z, UA, I.B.c)};
  I.M = I.M - outer(di, UB);
  return j;
}

FN void solve6(const AI& I, V3& x, V3& y) {  // [A B; B' M] [x; y] = -[n; f]
  const S3 Mi = inv(I.M);
  const M3 T = {mul(I.B, col(Mi, 0)), mul(I.B, col(Mi, 1)), mul(I.B, col(Mi, 2))};  // B inv(M)
  const M3& B = I.B;
  const S3 S = {I.A.xx - (T.a.x * B.a.x + T.b.x * B.b.x + T.c.x * B.c.x), I.A.yy - (T.a.y * B.a.y + T.b.y * B.b.y + T.c.y * B.c.y),
                I.A.zz - (T.a.z * B.a.z + T.b.z * B.b.z + T.c.z * B.c.z), I.A.xy - (T.a.x * B.a.y + T.b.x * B.b.y + T.c.x * B.c.y),
                I.A.xz - (T.a.x * B.a.z + T.b.x * B.b.z + T.c.x * B.c.z), I.A.yz - (T.a.y * B.a.z + T.b.y * B.b.z + T.c.y * B.c.z)};
  x = mul(inv(S), mul(T, I.f) - I.n);
  y = -mul(Mi, I.f + tmul(B, x));
}

// ------------------------------------------------------------------------------------------------ lanes
FN float sum(float v) {  // over the world's lanes; all of them get the same bits
  if (LANES > 1) v += from_lane(1, v);
  if (LANES > 2) v += from_lane(2, v);
  if (LANES > 4) v += from_lane(4, v);
  return v;
}
FN V3 sum(V3 v) { return {sum(v.x), sum(v.y), sum(v.z)}; }
FN S3 sum(const S3& s) { return {sum(s.xx), sum(s.yy), sum(s.zz), sum(s.xy), sum(s.xz), sum(s.yz)}; }
FN AI sum(const AI& I) { return {sum(I.A), {sum(I.B.a), sum(I.B.b), sum(I.B.c)}, sum(I.M), sum(I.n), sum(I.f)}; }

// f(Int<0>), f(Int<1>), ...: loops whose index is a compile-time constant, so that the arrays below stay in registers
template <int I> struct Int { static constexpr int value = I; };
template <int N, int I = 0, class F> FN void up(F&& f) { if constexpr (I < N) { f(Int<I>()); up<N, I + 1>(f); } }
template <int N, class F> FN void down(F&& f) { if constexpr (N > 0) { f(Int<N - 1>()); down<N - 1>(f); } }
#define INDEX(I) decltype(I)::value

// ------------------------------------------------------------------------------------------------ links
using Rows = unsigned long long;  // the pyramid's rows that push, 4 bits a contact point

struct Contact {   // of one body's points with the plane
  unsigned hit;    // the points below it
  Rows on;
  float z, mu;     // the anchor's height above the plane, the friction
  V3 k0, k1;       // the constant part of a row's acceleration at r: k0 + k1 x r
};
struct Limit { float sign, D, aref; bool on; };

struct Link {      // a joint and the body it moves. Vectors of a joint: a hinge uses x only
  Q4 q; V3 w;      // a ball joint's rotation and velocity (link frame); a hinge has its angle in q.w
  V3 ctrl, qacc;
  M3 R; V3 r;      // the link's axes; its anchor relative to the parent's
  V3 om, v;        // angular velocity, the anchor's velocity
  V3 zeta, gam;    // accelerations due to velocities: of the joint, of the anchor
  V3 al0, a0;      // ... and of the body, with all joints' zero
  V3 applied;      // a torque from outside (FORCES)
  V3 tau, kd;      // the drive's, damping's and applied torque, and minus its derivative by the velocity
  Rigid body;
  V3 al, a;        // the body's acceleration
  V3 rest;         // the joint's torque that the accelerations do not account for (minus the gradient)
  Ball ball; Hinge hinge;  // the eliminated joint
  V3 dq, dal, da;  // the correction: of the joint, of the body
  Contact c; Limit m;
};

// The impedance at the penetration d > 0. k: stiffness, damping, dmin, dmax - dmin, 1 / width (solref, solimp)
FN float power(float x) { return SOLIMP_POWER == 2.0f ? x * x : powf(x, SOLIMP_POWER); }
FN float impedance(const float* k, float d) {
  const float x = fminf(d * k[4], 1.0f);
  return k[2] + k[3] * (x <= SOLIMP_MID ? SOLIMP_LOW * power(x) : 1.0f - SOLIMP_HIGH * power(1.0f - x));
}

struct Robot {
  Link limb[LEVELS], trunk[TRUNK];  // trunk[0]: the free root, anchored at its frame's origin
  V3 pos, rest_n, rest_f;           // the root's position, and the wrench on it that the accelerations do not account for
  V3 applied_f;                     // a force from outside on the root, at its anchor (its torque: trunk[0].applied)
  int k;                            // the lane

  template <int S> FN Link& link() {  // slot S
    if constexpr (S < LEVELS) return limb[S]; else return trunk[S - LEVELS];
  }
  template <class F> FN void slots(F&& f) { up<LEVELS + TRUNK>(f); }
  template <class F> FN void slots_down(F&& f) { up<TRUNK>([&](auto T) { f(Int<LEVELS + INDEX(T)>()); }); up<LEVELS>(f); }  // parents first
  // the parent of slot S: a slot, or MIXED when it depends on the lane
  template <int S, class F> FN auto from_parent(F&& f) {  // f(parent)
    if constexpr (PARENT[S] != MIXED) {
      return f(link<PARENT[S]>());
    } else {
      auto v = f(trunk[0]);
      if constexpr (S > 0) v = choose(K_PARENT[k][S] == S - 1, f(limb[S - 1]), v);
      up<TRUNK>([&](auto T) { if constexpr (INDEX(T) > 0) v = choose(K_PARENT[k][S] == LEVELS + INDEX(T), f(trunk[INDEX(T)]), v); });
      return v;
    }
  }
  FN static V3 choose(bool c, V3 a, V3 b) { return pick(c, a, b); }
  FN static M3 choose(bool c, const M3& a, const M3& b) { return {pick(c, a.a, b.a), pick(c, a.b, b.b), pick(c, a.c, b.c)}; }

  // ---------------------------------------------------------------------------------------------- 1. the state's forces
  // An actuator and the damping of a joint's dof i at the position len and velocity v
  // K: gain, bias (3), gear, force range, damping, 2 pi |gear| for a position actuator of a ball joint
  FN static void drive(const float* K, float u, float len, float v, float& tau, float& kd) {
    if (K[8] > 0.0f) u -= K[8] * rintf((u - K[4] * len) / K[8]);  // turn the short way
    const float f = K[0] * u + K[1] + K[4] * (K[2] * len + K[3] * v);
    tau = K[4] * fminf(fmaxf(f, K[5]), K[6]) - K[7] * v;
    kd = K[7];
    if (IMPLICIT && f > K[5] && f < K[6]) kd -= K[4] * K[4] * K[3];
  }

  template <int S> FN void place() {  // the link's position, velocity, torque and inertia from its parent's
    Link& l = link<S>();
    const V3 om = from_parent<S>([](const Link& p) { return p.om; });
    const M3 Rp = from_parent<S>([](const Link& p) { return p.R; });
    const float* F = K_FRAME[k][S];
    l.r = mul(Rp, v3(F + 9));
    const M3 R0 = mul(Rp, M3{v3(F), v3(F + 3), v3(F + 6)});  // the axes at the joint's zero
    V3 rate;
    if constexpr (BALL[S]) {
      l.R = mul(R0, q2m(l.q));
      rate = mul(l.R, l.w);
      const V3 len = qlog(l.q);
      drive(K_DRIVE[k][S][0], l.ctrl.x, len.x, l.w.x, l.tau.x, l.kd.x);
      drive(K_DRIVE[k][S][1], l.ctrl.y, len.y, l.w.y, l.tau.y, l.kd.y);
      drive(K_DRIVE[k][S][2], l.ctrl.z, len.z, l.w.z, l.tau.z, l.kd.z);
    } else {
      float s, c;
      sine_cosine(l.q.w, s, c);
      l.R = {axpy(c, R0.a, s * R0.b), axpy(c, R0.b, -s * R0.a), R0.c};
      rate = l.w.x * l.R.c;
      drive(K_DRIVE[k][S][0], l.ctrl.x, l.q.w, l.w.x, l.tau.x, l.kd.x);
    }
    if (FORCES) l.tau = l.tau + l.applied;
    l.om = om + rate;
    l.v = from_parent<S>([](const Link& p) { return p.v; }) + cross(om, l.r);
    l.zeta = cross(om, rate);
    l.gam = cross(om, cross(om, l.r));
    const V3 al0 = from_parent<S>([](const Link& p) { return p.al0; });
    l.al0 = al0 + l.zeta;
    l.a0 = from_parent<S>([](const Link& p) { return p.a0; }) + cross(al0, l.r) + l.gam;
    l.c.z = from_parent<S>([](const Link& p) { return V3{0.0f, 0.0f, p.c.z}; }).z + l.r.z;
    l.body = rigid(l.R, l.om, K_BODY[k][S]);
  }

  FN void forces() {
    Link& t = trunk[0];
    t.R = q2m(t.q);
    t.om = mul(t.R, t.w);
    t.al0 = t.a0 = {0.0f, 0.0f, 0.0f};
    t.c.z = pos.z - PLANE_Z;
    t.body = rigid(t.R, t.om, K_BODY[k][LEVELS]);
    if (FORCES) { t.body.n = t.body.n - mul(t.R, t.applied); t.body.f = t.body.f - applied_f; }
    slots_down([&](auto J) { if constexpr (INDEX(J) != LEVELS) place<INDEX(J)>(); });
  }

  // ---------------------------------------------------------------------------------------------- 2. contacts, limits
  // MuJoCo's rows act on J qdd, without the accelerations due to velocities: aref = -b J v - k imp pos

  template <int S> FN bool touching() {  // finds the points below the plane
    Link& l = link<S>();
    Contact& c = l.c;
    c.hit = 0;
    if (c.z < K_REACH[k][S])
      for (int i = 0; i < POINTS[S]; ++i) {
        const float* p = K_POINT[k][S][i];
        c.hit |= (c.z + dot({l.R.a.z, l.R.b.z, l.R.c.z}, v3(p)) - p[3] < 0.0f ? 1u : 0u) << i;
      }
    const float b = K_SOFT[k][S][1];
    c.k0 = V3{GRAVITY_X, GRAVITY_Y, GRAVITY_Z} - l.a0 + b * l.v;
    c.k1 = axpy(b, l.om, -l.al0);
    return c.hit;
  }

  struct Point { V3 r, k; float D, tx, ty; };  // the contact point, its row's constant, the rows' weight, the 1st tangent
  template <int S> FN Point point(int i) {
    const Link& l = link<S>();
    const float *p = K_POINT[k][S][i], *soft = K_SOFT[k][S];
    Point q;
    q.r = mul(l.R, v3(p));
    const float d = p[3] - l.c.z - q.r.z;  // the penetration
    q.r.z += 0.5f * d - p[3];
    const float imp = impedance(soft, d), mu2 = l.c.mu * l.c.mu;
    q.k = l.c.k0 + cross(l.c.k1, q.r);
    q.k.z -= soft[0] * imp * d;
    q.D = quotient(imp, p[4] * (1.0f + mu2) * 2.0f * mu2 * (1.0f - imp));
    q.tx = 1.0f; q.ty = 0.0f;
    if (CAPSULES) {  // the pyramid follows a capsule's axis, however steep (plane_capsule)
      const V3 ax = mul(l.R, v3(K_AXIS[k][S][i]));
      const float n2 = ax.x * ax.x + ax.y * ax.y;
      if (n2 > 1e-12f) { const float s = rsqrtf(n2); q.tx = s * ax.x; q.ty = s * ax.y; }
    }
    return q;
  }
  // The 4 rows z +- mu t1, z +- mu t2 of an acceleration q
  struct Four { float a, b, c, d; };
  FN static Four rows(const Point& p, float mu, V3 q) {
    const float s = mu * (p.tx * q.x + p.ty * q.y), t = mu * (p.tx * q.y - p.ty * q.x);
    return {q.z + s, q.z - s, q.z + t, q.z - t};
  }
  template <int S, class F> FN void points(F&& f) {  // f(point, its number) for the touching ones
    for (unsigned m = link<S>().c.hit; m; m &= m - 1) { const int i = lowest_bit(m); f(point<S>(i), i); }
  }
  template <int S> FN Rows pushing(V3 al, V3 a) {  // the rows that push at the body's acceleration
    Rows on = 0;
    points<S>([&](const Point& p, int i) {
      const Four q = rows(p, link<S>().c.mu, a + cross(al, p.r) + p.k);
      on |= Rows((q.a < 0.0f ? 1u : 0u) | (q.b < 0.0f ? 2u : 0u) | (q.c < 0.0f ? 4u : 0u) | (q.d < 0.0f ? 8u : 0u)) << (4 * i);
    });
    return on;
  }
  template <int S> FN AI stiffness() {  // J' D J of the rows that push, as an inertia on the body
    AI C = {};
    points<S>([&](const Point& p, int i) {
      const unsigned s = unsigned(link<S>().c.on >> (4 * i));
      const float mu = link<S>().c.mu, a = s & 1u ? p.D : 0.0f, b = s & 2u ? p.D : 0.0f, c = s & 4u ? p.D : 0.0f, d = s & 8u ? p.D : 0.0f;
      const float A = mu * mu * (a + b), B = mu * mu * (c + d), za = mu * (a - b), zb = mu * (c - d);
      const float xx = A * p.tx * p.tx + B * p.ty * p.ty, yy = A * p.ty * p.ty + B * p.tx * p.tx, xy = (A - B) * p.tx * p.ty;
      const float zx = za * p.tx - zb * p.ty, zy = za * p.ty + zb * p.tx, zz = a + b + c + d;
      const V3 r = p.r, qx = cross(r, {xx, xy, zx}), qy = cross(r, {xy, yy, zy}), qz = cross(r, {zx, zy, zz});  // [r]x K, columns
      C.M = C.M + S3{xx, yy, zz, xy, zx, zy};
      C.B = C.B + M3{qx, qy, qz};
      const V3 e0 = r.z * qy - r.y * qz, e1 = r.x * qz - r.z * qx, e2 = r.y * qx - r.x * qy;  // [r]x K [r]x, columns
      C.A = C.A - S3{e0.x, e1.y, e2.z, e1.x, e2.x, e2.y};
    });
    return C;
  }
  template <int S> FN void push(V3& n, V3& f) {  // adds the rows' forces on the body
    points<S>([&](const Point& p, int) {
      const float mu = link<S>().c.mu;
      const Four q = rows(p, mu, link<S>().a + cross(link<S>().al, p.r) + p.k);
      const float a = p.D * fminf(q.a, 0.0f), b = p.D * fminf(q.b, 0.0f), c = p.D * fminf(q.c, 0.0f), d = p.D * fminf(q.d, 0.0f);
      const float s = mu * (a - b), t = mu * (c - d);
      const V3 F = {p.ty * t - p.tx * s, -p.ty * s - p.tx * t, -(a + b + c + d)};
      f = f + F;
      n = n + cross(p.r, F);
    });
  }

  template <int S> FN bool limited() {  // a hinge beyond its range
    Link& l = link<S>();
    const float *K = K_LIMIT[k][S], lo = l.q.w - K[6], hi = K[7] - l.q.w, d = K[8] - fminf(lo, hi), imp = impedance(K, d);
    l.m.sign = lo < hi ? 1.0f : -1.0f;
    l.m.D = d > 0.0f ? quotient(imp, K[5] * (1.0f - imp)) : 0.0f;
    l.m.aref = K[0] * imp * d - K[1] * l.m.sign * l.w.x;
    return d > 0.0f;
  }
  template <int S> FN bool at_limit(float qacc) { return link<S>().m.D > 0.0f && link<S>().m.sign * qacc < link<S>().m.aref; }

  // ---------------------------------------------------------------------------------------------- 3. what is missing
  // The bodies' accelerations from the joints'
  FN void accelerations() {
    slots_down([&](auto J) {
      constexpr int S = INDEX(J);
      if constexpr (S != LEVELS) {
        Link& l = link<S>();
        const V3 al = from_parent<S>([](const Link& p) { return p.al; });
        l.a = from_parent<S>([](const Link& p) { return p.a; }) + cross(al, l.r) + l.gam;
        l.al = al + l.zeta + (BALL[S] ? mul(l.R, l.qacc) : l.qacc.x * l.R.c);
      }
    });
  }
  // Inverse dynamics: the torques and the root's wrench that the present accelerations leave over
  FN void residuals(bool contacts) {
    struct Wrench { V3 n, f; } T[TRUNK] = {}, below = {};
    auto body = [&](auto J, Wrench& w) {  // adds what accelerates the body, without the plane's push
      constexpr int S = INDEX(J);
      if constexpr (POINTS[S] > 0) if (contacts) {
        V3 n = {0.0f, 0.0f, 0.0f}, f = n;
        push<S>(n, f);
        w.n = w.n - n; w.f = w.f - f;
      }
    };
    auto inertial = [&](const Link& l, Wrench& w) {
      w.n = w.n + mul(l.body.J, l.al) + cross(l.body.mc, l.a) + l.body.n;
      w.f = w.f + axpy(l.body.m, l.a, cross(l.al, l.body.mc)) + l.body.f;
    };
    auto joint = [&](auto J, Wrench& w) {  // keeps the joint's share, moves the wrench to the parent's anchor
      constexpr int S = INDEX(J);
      Link& l = link<S>();
      const float arm = K_ARMATURE[k][S];
      if constexpr (BALL[S]) l.rest = l.tau - tmul(l.R, w.n) - arm * l.qacc;
      else l.rest.x = l.tau.x - dot(l.R.c, w.n) - arm * l.qacc.x;
      if constexpr (LIMITED[S]) if (contacts && l.m.on) l.rest.x -= l.m.sign * l.m.D * (l.m.sign * l.qacc.x - l.m.aref);
      w.n = w.n + cross(l.r, w.f);
    };
    down<LEVELS>([&](auto J) {
      constexpr int S = INDEX(J);
      Wrench w = below;
      inertial(link<S>(), w);
      body(J, w);
      joint(J, w);
      below = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}};
      if constexpr (PARENT[S] == S - 1) {
        below = w;
      } else {
        if constexpr (PARENT[S] == MIXED) { const bool c = K_PARENT[k][S] == S - 1; below = {pick(c, w.n), pick(c, w.f)}; }
        up<TRUNK>([&](auto t) {
          if constexpr (PARENT[S] == MIXED || PARENT[S] == LEVELS + INDEX(t)) {
            const bool c = PARENT[S] != MIXED || K_PARENT[k][S] == LEVELS + INDEX(t);
            T[INDEX(t)].n = T[INDEX(t)].n + pick(c, w.n); T[INDEX(t)].f = T[INDEX(t)].f + pick(c, w.f);
          }
        });
      }
    });
    down<TRUNK>([&](auto J) {
      constexpr int t = INDEX(J), S = LEVELS + t;
      body(Int<S>(), T[t]);  // (each lane has some of the trunk's points)
      Wrench w = T[t];
      if (LOADED[t]) w = {sum(w.n), sum(w.f)};
      up<TRUNK>([&](auto C) {
        if constexpr (INDEX(C) > t) { if constexpr (PARENT[LEVELS + INDEX(C)] == S) { w.n = w.n + T[INDEX(C)].n; w.f = w.f + T[INDEX(C)].f; } }
      });
      inertial(link<S>(), w);
      if constexpr (t > 0) { joint(Int<S>(), w); T[t] = w; }
      else { rest_n = -w.n; rest_f = -w.f; }
    });
  }

  // ---------------------------------------------------------------------------------------------- 4. the correction
  // Articulated bodies: dq, dal, da from the rests, with the matrix of the Newton step, M + J' D J, or with the integrator's,
  // M + h kd
  template <bool NEWTON, int S> FN void eliminate_joint(AI& I) {
    Link& l = link<S>();
    float s = K_ARMATURE[k][S];
    if constexpr (BALL[S]) {
      const float d[6] = {fmaf(DT, l.kd.x, s), fmaf(DT, l.kd.y, s), fmaf(DT, l.kd.z, s), 0.0f, 0.0f, 0.0f};
      l.ball = eliminate(I, NEWTON ? S3{s, s, s, 0.0f, 0.0f, 0.0f} : rot(l.R, d), mul(l.R, l.rest));
    } else {
      if (!NEWTON) s = fmaf(DT, l.kd.x, s);
      if constexpr (LIMITED[S]) if (NEWTON && l.m.on) s += l.m.D;
      l.hinge = eliminate(I, l.R.c, s, l.rest.x);
    }
    shift(I, l.r);
  }
  template <bool NEWTON> FN void correct() {
    AI T[TRUNK] = {}, below = {};  // what hangs on the trunk's bodies, and on the link above in this lane
    down<LEVELS>([&](auto J) {
      constexpr int S = INDEX(J);
      AI I = below;
      add(I, link<S>().body);
      if constexpr (POINTS[S] > 0) if (NEWTON) add(I, stiffness<S>());
      eliminate_joint<NEWTON, S>(I);
      if constexpr (PARENT[S] == S - 1) {
        below = I;
      } else if constexpr (PARENT[S] == MIXED) {
        below = pick(K_PARENT[k][S] == S - 1, I);
        up<TRUNK>([&](auto t) { add(T[INDEX(t)], pick(K_PARENT[k][S] == LEVELS + INDEX(t), I)); });
      } else {
        below = {};
        add(T[PARENT[S] - LEVELS], I);
      }
    });
    down<TRUNK>([&](auto J) {
      constexpr int t = INDEX(J), S = LEVELS + t;
      if constexpr (POINTS[S] > 0) if (NEWTON) add(T[t], stiffness<S>());
      AI I = LOADED[t] ? sum(T[t]) : AI{};
      up<TRUNK>([&](auto C) { if constexpr (INDEX(C) > t) { if constexpr (PARENT[LEVELS + INDEX(C)] == S) add(I, T[INDEX(C)]); } });
      add(I, link<S>().body);
      if constexpr (t > 0) {
        eliminate_joint<NEWTON, S>(I);
        T[t] = I;
      } else {
        I.n = I.n - rest_n; I.f = I.f - rest_f;
        solve6(I, trunk[0].dal, trunk[0].da);
      }
    });
    slots_down([&](auto J) {
      constexpr int S = INDEX(J);
      if constexpr (S != LEVELS) {
        Link& l = link<S>();
        const V3 al = from_parent<S>([](const Link& p) { return p.dal; });
        l.da = from_parent<S>([](const Link& p) { return p.da; }) + cross(al, l.r);
        if constexpr (BALL[S]) {
          l.dal = l.ball.c + mul(l.ball.P, al) - mul(l.ball.E, l.da);
          l.dq = tmul(l.R, l.dal - al);
        } else {
          l.dq.x = l.hinge.g - dot(l.hinge.UA, al) - dot(l.hinge.UB, l.da);
          l.dal = axpy(l.dq.x, l.R.c, al);
        }
      }
    });
  }
  FN void apply(float x) {
    slots([&](auto J) {
      Link& l = link<INDEX(J)>();
      l.qacc = axpy(x, l.dq, l.qacc);
      l.al = axpy(x, l.dal, l.al);
      l.a = axpy(x, l.da, l.a);
    });
  }

  // ---------------------------------------------------------------------------------------------- 5. the constraint forces
  // The slope of the cost at x along the correction: the gradient's share g, and that of the rows that changed sides
  FN float slope(float x, float g) {
    float s = 0.0f;
    slots([&](auto J) {
      constexpr int S = INDEX(J);
      const Link& l = link<S>();
      if constexpr (POINTS[S] > 0)
        points<S>([&](const Point& p, int i) {
          const Four q = rows(p, l.c.mu, axpy(x, l.da, l.a) + cross(axpy(x, l.dal, l.al), p.r) + p.k), e = rows(p, l.c.mu, l.da + cross(l.dal, p.r));
          const unsigned on = unsigned(l.c.on >> (4 * i));
          auto changed = [&](float v, unsigned bit) { return fminf(v, 0.0f) - (on & bit ? v : 0.0f); };
          s += p.D * (changed(q.a, 1u) * e.a + changed(q.b, 2u) * e.b + changed(q.c, 4u) * e.c + changed(q.d, 8u) * e.d);
        });
      if constexpr (LIMITED[S]) if (S < LEVELS || k == 0) {  // (the trunk's once)
        const float q = l.m.sign * (l.qacc.x + x * l.dq.x) - l.m.aref;
        s += l.m.D * l.m.sign * l.dq.x * (fminf(q, 0.0f) - (l.m.on ? q : 0.0f));
      }
    });
    return fmaf(1.0f - x, g, sum(s));
  }
  FN void find_rows() {
    slots([&](auto J) {
      constexpr int S = INDEX(J);
      Link& l = link<S>();
      if constexpr (POINTS[S] > 0) l.c.on = pushing<S>(l.al, l.a);
      if constexpr (LIMITED[S]) l.m.on = at_limit<S>(l.qacc.x);
    });
  }

  FN int newton() {
    accelerations();
    find_rows();
    for (int it = 1;; ++it) {
      residuals(true);
      correct<true>();
      // ---- without a change of rows the cost is quadratic along the correction, which ends in its minimum. A finished
      //      world goes on (and polishes its solution) until the others of its warp are done
      bool same = true;
      slots([&](auto J) {
        constexpr int S = INDEX(J);
        const Link& l = link<S>();
        if constexpr (POINTS[S] > 0) same &= pushing<S>(l.al + l.dal, l.a + l.da) == l.c.on;
        if constexpr (LIMITED[S]) same &= at_limit<S>(l.qacc.x + l.dq.x) == l.m.on;
      });
      const bool done = all(same);
      float x = 1.0f;
      if (!done) {  // the correction may overshoot: go to the cost's minimum along it (convex, piecewise quadratic)
        float g = 0.0f;
        up<LEVELS>([&](auto J) { const Link& l = limb[INDEX(J)]; g -= BALL[INDEX(J)] ? dot(l.rest, l.dq) : l.rest.x * l.dq.x; });
        g = sum(g) - dot(rest_n, trunk[0].dal) - dot(rest_f, trunk[0].da);
        up<TRUNK>([&](auto T) { constexpr int t = INDEX(T); if constexpr (t > 0) { const Link& l = trunk[t]; g -= BALL[LEVELS + t] ? dot(l.rest, l.dq) : l.rest.x * l.dq.x; } });
        float lo = 0.0f, hi = 1.0f, gl = g, gh = slope(1.0f, g);
        const bool search = gl < 0.0f && gh > 0.0f;
        for (int n = 0; n < 8; ++n) {
          const float y = search ? lo + (hi - lo) * fminf(fmaxf(gl / (gl - gh), 0.05f), 0.95f) : 1.0f, gy = slope(y, g);
          x = search ? y : 1.0f;
          if (gy < 0.0f) { lo = y; gl = gy; } else { hi = y; gh = gy; }
          if (all(!search || fabsf(gy) < 1e-3f * fabsf(g))) break;
        }
      }
      apply(x);
      if (done || it >= ITERATIONS) return it;
      find_rows();
    }
  }

  // ---------------------------------------------------------------------------------------------- 6. a step
  FN int step() {
    forces();
    bool rows = false;
    slots([&](auto J) {
      constexpr int S = INDEX(J);
      if constexpr (POINTS[S] > 0) rows |= touching<S>();
      if constexpr (LIMITED[S]) rows |= limited<S>();
    });
    int iterations = 0;
    if (any(rows)) {
      iterations = newton();
      // ---- the integrator's accelerations x + dx: (M + h kd) (x + dx) = M x
      slots([&](auto J) { Link& l = link<INDEX(J)>(); l.rest = {-DT * l.kd.x * l.qacc.x, -DT * l.kd.y * l.qacc.y, -DT * l.kd.z * l.qacc.z}; });
      rest_n = rest_f = {0.0f, 0.0f, 0.0f};
    } else {  // nothing touches: the same from x = 0
      slots([&](auto J) { Link& l = link<INDEX(J)>(); l.qacc = {0.0f, 0.0f, 0.0f}; l.al = l.al0; l.a = l.a0; });
      residuals(false);
    }
    correct<false>();
    // ---- the velocities, then the positions with the new velocities
    slots([&](auto J) {
      constexpr int S = INDEX(J);
      Link& l = link<S>();
      if constexpr (S == LEVELS) {
        l.v = axpy(DT, l.a + l.da + V3{GRAVITY_X, GRAVITY_Y, GRAVITY_Z}, l.v);
        l.w = axpy(DT, tmul(l.R, l.al + l.dal), l.w);
        pos = axpy(DT, l.v, pos);
        l.q = qstep(l.q, DT * l.w);
      } else if constexpr (BALL[S]) {
        l.w = axpy(DT, l.qacc + l.dq, l.w);
        l.q = qstep(l.q, DT * l.w);
      } else {
        l.w.x += DT * (l.qacc.x + l.dq.x);
        l.q.w += DT * l.w.x;
      }
      if (!iterations) { l.qacc = l.dq; l.al = l.dal; l.a = l.da; }
    });
    return iterations;
  }
};

// ------------------------------------------------------------------------------------------------ the kernel
// n worlds. qpos (NQ, n), qvel (NV, n), ctrl (NU, n): rows of `stride`, MuJoCo's order; fric (n) or null: the friction of a
// world's contacts instead of the model's; ws (NV, n) or null: the accelerations of the last step, where the Newton method
// starts; stats (16, n) or null, row 4: Newton iterations; force (NV, n) or null: forces on the dofs from outside, MuJoCo's
// qfrc_applied (read if FORCES). The outputs may be the inputs.
struct Batch {
  int n, stride;
  const float *qpos, *qvel, *ws, *ctrl, *fric;
  float *qpos_out, *qvel_out, *ws_out;
  int substeps;
  float* stats;
  const float* force;
};
FN void steps(const Batch& b, int own, int lane) {  // of the world `own`, or of a copy of the last one beyond it: a warp stays in step
  const int world = own < b.n ? own : b.n - 1;
  Robot r;
  r.k = lane;
  auto in = [&](const float* a, int row) { return a[size_t(row) * b.stride + world]; };
  r.slots([&](auto J) {
    constexpr int S = INDEX(J);
    Link& l = r.link<S>();
    const int q = K_QPOS[r.k][S], v = K_QVEL[r.k][S];
    const int* u = K_CTRL[r.k][S];
    const float (*C)[2] = K_RANGE[r.k][S];
    auto control = [&](int i) { return u[i] < 0 ? 0.0f : fminf(fmaxf(in(b.ctrl, u[i]), C[i][0]), C[i][1]); };
    auto vector = [&](const float* a, int row) { return V3{in(a, row), in(a, row + 1), in(a, row + 2)}; };
    l.q = {BALL[S] ? 1.0f : 0.0f, 0.0f, 0.0f, 0.0f};
    l.w = l.qacc = {0.0f, 0.0f, 0.0f};
    l.ctrl = {control(0), control(1), control(2)};
    l.c.mu = b.fric ? b.fric[world] : K_FRICTION[r.k][S];
    l.applied = {0.0f, 0.0f, 0.0f};
    if (S == LEVELS) r.applied_f = l.applied;
    if (q < 0) return;
    if (FORCES && b.force) {
      if (S == LEVELS) r.applied_f = vector(b.force, v);
      l.applied = S == LEVELS ? vector(b.force, v + 3) : BALL[S] ? vector(b.force, v) : V3{in(b.force, v), 0.0f, 0.0f};
    }
    if constexpr (S == LEVELS) {
      r.pos = vector(b.qpos, q);
      l.q = qnorm({in(b.qpos, q + 3), in(b.qpos, q + 4), in(b.qpos, q + 5), in(b.qpos, q + 6)});
      l.v = vector(b.qvel, v);
      l.w = vector(b.qvel, v + 3);
      l.a = b.ws ? vector(b.ws, v) - V3{GRAVITY_X, GRAVITY_Y, GRAVITY_Z} : V3{0.0f, 0.0f, 0.0f};
      l.al = b.ws ? mul(q2m(l.q), vector(b.ws, v + 3)) : V3{0.0f, 0.0f, 0.0f};
    } else if constexpr (BALL[S]) {
      l.q = qnorm({in(b.qpos, q), in(b.qpos, q + 1), in(b.qpos, q + 2), in(b.qpos, q + 3)});
      l.w = vector(b.qvel, v);
      if (b.ws) l.qacc = vector(b.ws, v);
    } else {
      l.q.w = in(b.qpos, q);
      l.w.x = in(b.qvel, v);
      if (b.ws) l.qacc.x = in(b.ws, v);
    }
  });
  int iterations = 0;
  for (int s = 0; s < b.substeps; ++s) iterations += r.step();
  if (own >= b.n) return;
  auto out = [&](float* a, int row, float x) { a[size_t(row) * b.stride + world] = x; };
  auto store = [&](float* a, int row, V3 x) { out(a, row, x.x); out(a, row + 1, x.y); out(a, row + 2, x.z); };
  r.slots([&](auto J) {
    constexpr int S = INDEX(J);
    const Link& l = r.link<S>();
    int q = K_QPOS[r.k][S], v = K_QVEL[r.k][S];
    if (q < 0 || (S >= LEVELS && r.k > 0)) return;
    V3 qacc = l.qacc;
    if constexpr (S == LEVELS) {
      store(b.qpos_out, q, r.pos);
      store(b.qvel_out, v, l.v);
      if (b.ws_out) store(b.ws_out, v, l.a + V3{GRAVITY_X, GRAVITY_Y, GRAVITY_Z});
      qacc = tmul(q2m(l.q), l.al);
      q += 3; v += 3;
    }
    if constexpr (S == LEVELS || BALL[S]) {
      out(b.qpos_out, q, l.q.w); store(b.qpos_out, q + 1, {l.q.x, l.q.y, l.q.z});
      store(b.qvel_out, v, l.w);
      if (b.ws_out) store(b.ws_out, v, qacc);
    } else {
      out(b.qpos_out, q, l.q.w); out(b.qvel_out, v, l.w.x);
      if (b.ws_out) out(b.ws_out, v, qacc.x);
    }
  });
  if (b.stats && r.k == 0) for (int i = 0; i < 16; ++i) out(b.stats, i, i == 4 ? float(iterations) : 0.0f);
}
}  // namespace

// `substeps` steps of a batch. COOP_STEP: another name for it, to link several robots
#ifndef COOP_STEP
#define COOP_STEP coop_step
#endif
#ifdef __CUDACC__
extern "C" __global__ void __launch_bounds__(128)
#else
extern "C" void
#endif
COOP_STEP(int n, int stride, const float* qpos, const float* qvel, const float* ws, const float* ctrl, const float* fric,
          float* qpos_out, float* qvel_out, float* ws_out, int substeps, float* stats, const float* force) {
  const Batch b = {n, stride, qpos, qvel, ws, ctrl, fric, qpos_out, qvel_out, ws_out, substeps, stats, force};
#ifdef __CUDACC__
  const int id = blockIdx.x * 128 + threadIdx.x;
  steps(b, id / LANES, id % LANES);
#else
#pragma omp parallel for schedule(static) if (n > 1)
  for (int world = 0; world < n; ++world) steps(b, world, 0);
#endif
}
