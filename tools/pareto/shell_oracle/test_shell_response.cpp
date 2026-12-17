// Independent CPU oracle checks for shell_response.cuh (extracted reference).
// Pure algebra: central finite differences vs analytic pull/unweight gradients
// for each of the 15 features, plus invariance/counterexample cases.
// No MD/physics/GPU. Deterministic (fixed-seed LCG). Exit 0 iff all pass.
#include "shell_response.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

using loup_shell::V;
using Vec = V<double>;
static Vec mul(Vec a, double t) { return {a.x * t, a.y * t, a.z * t}; }
static double get(Vec a, int i) { return i == 0 ? a.x : (i == 1 ? a.y : a.z); }
static void set(Vec& a, int i, double v) { (i == 0 ? a.x : (i == 1 ? a.y : a.z)) = v; }
static double norm2(Vec a) { return a.x * a.x + a.y * a.y + a.z * a.z; }

struct Nb { Vec x, p; double q; };
static const double R0 = 1.7;
static double wfun(double s) { return 1.0 / (1.0 + s); }        // nonconstant w(s), s=|x|^2
static double dwfun(double s) { return -1.0 / (1.0 + s) * (1.0 / (1.0 + s)); }

static double energy(const std::vector<Nb>& c, const double b[15], bool constw) {
  loup_shell::Sums<double> z; double I[15];
  for (auto& e : c) {
    double s = norm2(e.x); double w = constw ? 1.0 : wfun(s);
    Vec n = mul(e.x, 1.0 / R0);
    loup_shell::accumulate(z, n, mul(e.p, w), e.q * w);
  }
  loup_shell::features(z, I);
  double E = 0; for (int i = 0; i < 15; i++) E += b[i] * I[i];
  return E;
}
static std::vector<loup_shell::Grad<double>> analytic(const std::vector<Nb>& c,
                                                      const double b[15], bool constw) {
  loup_shell::Sums<double> z;
  struct Tmp { Vec n, v; double u, w, dw; };
  std::vector<Tmp> t;
  for (auto& e : c) {
    double s = norm2(e.x); double w = constw ? 1.0 : wfun(s);
    double dw = constw ? 0.0 : dwfun(s);
    Vec n = mul(e.x, 1.0 / R0);
    Vec v = mul(e.p, w);
    double u = e.q * w;
    loup_shell::accumulate(z, n, v, u);
    t.push_back({n, v, u, w, dw});
  }
  auto g = loup_shell::seed(z, b);
  std::vector<loup_shell::Grad<double>> out;
  for (size_t i = 0; i < c.size(); i++)
    out.push_back(loup_shell::unweight(loup_shell::pull(g, t[i].n, t[i].v, t[i].u),
                                       c[i].x, c[i].p, c[i].q, 1.0 / R0, t[i].w, t[i].dw));
  return out;
}
static bool g_nonfinite = false;
static double upd_max(double cur, double x) {  // std::fmax would silently ignore NaN
  if (!std::isfinite(x)) { g_nonfinite = true; return cur; }
  return std::fmax(cur, x);
}
static uint64_t rng_state = 88172645463325252ULL;
static double rnd() {  // xorshift64, uniform in [-1,1)
  rng_state ^= rng_state << 13; rng_state ^= rng_state >> 7; rng_state ^= rng_state << 17;
  return (double(rng_state >> 11) / double(1ULL << 53)) * 2.0 - 1.0;
}
static std::vector<Nb> mk(int n, double xmax) {
  std::vector<Nb> c;
  for (int i = 0; i < n; i++)
    c.push_back({{rnd() * xmax, rnd() * xmax, rnd() * xmax},
                 {rnd() * 1.3, rnd() * 1.3, rnd() * 1.3}, rnd() * 0.7});
  return c;
}
static int fails = 0;
static void report(const char* name, double maxabs, double tol) {
  bool ok = maxabs <= tol;
  if (!ok) fails++;
  std::printf("RESULT %s maxabs=%.3e tol=%.1e %s\n", name, maxabs, tol, ok ? "PASS" : "FAIL");
}
static double fd_check(const std::vector<Nb>& c0, const double b[15], bool constw) {
  auto an = analytic(c0, b, constw);
  double maxerr = 0, h = 1e-6;
  std::vector<Nb> c = c0;  // single working copy, restored after each probe
  auto getvar = [](const Nb& e, int var) {
    return var < 3 ? get(e.x, var) : (var < 6 ? get(e.p, var - 3) : e.q);
  };
  auto setvar = [](Nb& e, int var, double v) {
    if (var < 3) set(e.x, var, v);
    else if (var < 6) set(e.p, var - 3, v);
    else e.q = v;
  };
  for (size_t j = 0; j < c.size(); j++) {
    for (int var = 0; var < 7; var++) {  // 0..2 x, 3..5 p, 6 q
      double orig = getvar(c[j], var);
      setvar(c[j], var, orig + h); double ep = energy(c, b, constw);
      setvar(c[j], var, orig - h); double em = energy(c, b, constw);
      setvar(c[j], var, orig);
      double av = var < 3 ? get(an[j].x, var) : (var < 6 ? get(an[j].p, var - 3) : an[j].q);
      maxerr = upd_max(maxerr, std::fabs((ep - em) / (2 * h) - av));
    }
  }
  return maxerr;
}

int main() {
  // 1) All 15 features one by one, nonunit n (R0=1.7), nonconstant w with dw/ds.
  {
    auto c = mk(6, 1.6); double worst = 0;
    for (int f = 0; f < 15; f++) {
      double b[15] = {}; b[f] = 1.0;
      double e = fd_check(c, b, false); worst = upd_max(worst, e);
      std::printf("RESULT fd_feature_%02d maxabs=%.3e\n", f, e);
    }
    report("fd_all15_nonunit_nonconst_w", worst, 1e-5);
  }
  // 2) Constant w, all features coupled (sin coefficients as in the JS probe).
  {
    auto c = mk(4, 1.4); double b[15];
    for (int i = 0; i < 15; i++) b[i] = std::sin(7.23 * i + 0.311);
    report("fd_coupled_const_w", fd_check(c, b, true), 1e-5);
  }
  // 3) Zero neighbors: features vanish; seed() is NOT all zero (linear features
  //    D,B,Cq,Hq have constant derivatives b_i even at zero sums).
  {
    std::vector<Nb> c; double b[15], I[15];
    for (int i = 0; i < 15; i++) b[i] = 1.0;
    loup_shell::Sums<double> z; loup_shell::features(z, I);
    auto g = loup_shell::seed(z, b);
    double m = 0;
    for (int i = 0; i < 15; i++) m = upd_max(m, std::fabs(I[i]));
    m = upd_max(m, std::fabs(energy(c, b, false)));
    m = upd_max(m, std::fabs(g.D - 1) + std::fabs(g.B - 1) + std::fabs(g.C - 1) + std::fabs(g.H - 1));
    m = upd_max(m, std::fabs(g.T) + std::fabs(g.U) + norm2(g.P) + norm2(g.L) + norm2(g.R)
                    + norm2(g.Jx) + norm2(g.Jy) + norm2(g.Jz) + norm2(g.Vq));
    report("zero_neighbors", m, 0.0);
  }
  // 4) Large row (40 neighbors), nonconstant w.
  {
    auto c = mk(40, 1.8); double b[15];
    for (int i = 0; i < 15; i++) b[i] = std::sin(3.7 * i + 0.9);
    report("fd_large_row40", fd_check(c, b, false), 1e-5);
  }
  // 5) Rotation (det +1) and reflection/improper (det -1) invariance of all 15.
  {
    auto c = mk(6, 1.5);
    auto apply = [&](const double M[3][3]) {
      auto tc = c;
      for (auto& e : tc)
        for (auto* v : {&e.x, &e.p}) {
          double a[3] = {v->x, v->y, v->z}, o[3] = {};
          for (int r = 0; r < 3; r++) for (int k = 0; k < 3; k++) o[r] += M[r][k] * a[k];
          *v = {o[0], o[1], o[2]};
        }
      return tc;
    };
    double I0[15], I1[15], I2[15];
    auto feats = [&](const std::vector<Nb>& cc, double* I) {
      loup_shell::Sums<double> z;
      for (auto& e : cc) {
        double w = wfun(norm2(e.x));
        loup_shell::accumulate(z, mul(e.x, 1.0 / R0), mul(e.p, w), e.q * w);
      }
      loup_shell::features(z, I);
    };
    double th = 0.7, cs = std::cos(th), sn = std::sin(th);
    double R[3][3] = {{cs, -sn, 0}, {sn, cs, 0}, {0, 0, 1}};
    double F[3][3] = {{cs, -sn, 0}, {sn, cs, 0}, {0, 0, -1}};  // det = -1
    feats(c, I0); feats(apply(R), I1); feats(apply(F), I2);
    double m = 0;
    for (int i = 0; i < 15; i++) m = upd_max(m, std::fmax(std::fabs(I0[i] - I1[i]), std::fabs(I0[i] - I2[i])));
    report("rotation_reflection_invariance", m, 1e-9);
  }
  // 6) Dilation counterexample (swirl shell): features are NOT dilation invariant.
  //    w=1, n=x/r0 with r0=1.95; dilating x by lam scales L,R,T by lam, D unchanged,
  //    ||J||^2 by lam^2. Swirl s=-1 has R^2=16 at lam=1 vs 16*lam^2 dilated.
  {
    const double lam = 1.37;
    double worst = 0; bool counter = false;
    for (int s = -1; s <= 1; s += 2) {
      std::vector<Nb> c;
      Vec dirs[6] = {{1,0,0},{-1,0,0},{0,1,0},{0,-1,0},{0,0,1},{0,0,-1}};
      Vec pv[6] = {{0,1,0},{0,-1,0},{double(s),0,0},{double(-s),0,0},{0,0,0},{0,0,0}};
      for (int i = 0; i < 6; i++) c.push_back({mul(dirs[i], 1.95), pv[i], 0.0});
      auto feats_at = [&](double L) {
        loup_shell::Sums<double> z; double I[15];
        for (auto& e : c) loup_shell::accumulate(z, mul(e.x, L / 1.95), e.p, e.q);
        loup_shell::features(z, I); return std::vector<double>(I, I + 15);
      };
      auto I1 = feats_at(1.0), IL = feats_at(lam);
      double expect4 = (s < 0 ? 16.0 : 0.0);
      worst = upd_max(worst, std::fabs(I1[4] - expect4));
      worst = upd_max(worst, std::fabs(I1[5] - 4.0));
      worst = upd_max(worst, std::fabs(I1[7] - 8.0));
      worst = upd_max(worst, std::fabs(IL[4] - expect4 * lam * lam));
      worst = upd_max(worst, std::fabs(IL[7] - 8.0 * lam * lam));
      worst = upd_max(worst, std::fabs(IL[5] - 4.0));
      if (s < 0 && std::fabs(IL[4] - I1[4]) > 1.0) counter = true;  // 16*lam^2 != 16
    }
    report("swirl_expected_values", worst, 1e-9);
    report("dilation_counterexample", counter ? 0.0 : 1.0, 0.0);
  }
  // 7) Tetrahedral dilation counterexample: four ideal tetrahedral directions,
  //    p0 = n0 (unit), p1..3 = 0, w = 1, n_j = lam * dir_j (r0 = 1).
  //    Only t0 = lam is nonzero, so T = lam, L = lam^2 * dir0, B = lam^2:
  //    L^2 = lam^4 and (4B - T^2)/3 = lam^2 agree at lam=1 (both 1) but their
  //    lam-derivatives at 1 are 4 vs 2. L itself scales as lam^2, not lam.
  {
    const double inv3 = 1.0 / std::sqrt(3.0);
    Vec dirs[4] = {{inv3, inv3, inv3}, {inv3, -inv3, -inv3}, {-inv3, inv3, -inv3}, {-inv3, -inv3, inv3}};
    auto feats_at = [&](double lam, double* I, Vec& L) {
      loup_shell::Sums<double> z;
      for (int j = 0; j < 4; j++) {
        Vec v = (j == 0) ? dirs[0] : Vec{0, 0, 0};
        loup_shell::accumulate(z, mul(dirs[j], lam), v, 0.0);
      }
      loup_shell::features(z, I); L = z.L;
    };
    double h = 1e-6, Ip[15], Im[15], I1[15]; Vec Lp, Lm, L1;
    feats_at(1 + h, Ip, Lp); feats_at(1 - h, Im, Lm); feats_at(1.0, I1, L1);
    auto combo = [](const double* I) { return (4 * I[6] - I[3]) / 3.0; };  // I2=L^2, I3=T^2, I6=B
    double dL2 = (Ip[2] - Im[2]) / (2 * h), dCombo = (combo(Ip) - combo(Im)) / (2 * h);
    double m = 0;
    m = upd_max(m, std::fabs(I1[2] - 1.0));                 // L^2 at lam=1
    m = upd_max(m, std::fabs(combo(I1) - 1.0));             // (4B-T^2)/3 at lam=1
    m = upd_max(m, std::fabs(I1[2] - combo(I1)));           // agree at lam=1
    m = upd_max(m, std::fabs(dL2 - 4.0));                   // d(L^2)/dlam at 1 = 4
    m = upd_max(m, std::fabs(dCombo - 2.0));                // d((4B-T^2)/3)/dlam at 1 = 2
    for (int k = 0; k < 3; k++) {                           // L scales as lam^2 * dir0
      m = upd_max(m, std::fabs(get(Lp, k) - (1 + h) * (1 + h) * get(dirs[0], k)));
      m = upd_max(m, std::fabs(get(Lm, k) - (1 - h) * (1 - h) * get(dirs[0], k)));
      m = upd_max(m, std::fabs(get(L1, k) - get(dirs[0], k)));
    }
    report("tetrahedral_dilation_counterexample", m, 1e-5);
    std::printf("RESULT tetrahedral_derivs dL2=%.6f dCombo=%.6f L2_at1=%.6f combo_at1=%.6f\n",
                dL2, dCombo, I1[2], combo(I1));
  }
  if (g_nonfinite) fails++;
  std::printf("RESULT overall %s (fails=%d, nonfinite=%d)\n", fails ? "FAIL" : "PASS", fails, (int)g_nonfinite);
  return fails ? 1 : 0;
}
