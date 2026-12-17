// Compile with -DLOUPT_F64 -DLOUPT_NO_TC. The ordinary --gradcheck uses
// perturbed initialization; additionally check the selected weights themselves.
#define main loupt_main
#include "loupt.cu"
#undef main

int main(int argc, char** argv) {
    if (argc != 4) return 2;
    Opts o;
    o.load = argv[1];
    apply_checkpoint_opts(o);
    auto frames = load_extxyz(argv[2]);
    std::set<int> species;
    for (const auto& frame : frames) species.insert(frame.Z.begin(), frame.Z.end());
    const std::vector<int> zs(species.begin(), species.end());
    const ZblCfg zc = make_zbl(o, zs);
    std::vector<Frame> one{std::move(frames.at(std::stoi(argv[3])))};
    assign_species(one, zs);
    Model<double> model;
    model.setup_dims(o, zs);
    model.init_params(o.seed);
    const std::vector<double> zeros(zs.size());
    Dataset<double> calib;
    build_dataset(calib, one, o, zc, zeros);
    model.compute_G(calib);
    calibrate(model, calib);
    load_checkpoint(model, o, zs);
    // Constant species offsets do not affect derivatives; omit to avoid cancellation.
    model.e0z.zero(zs.size(), model.st);
    const Frame ref = one[0];
    std::vector<double> e, f, vir;
    auto energy = [&]() {
        Dataset<double> ds;
        build_dataset(ds, one, o, zc, zeros);
        model.compute_G(ds);
        int idx = 0;
        model.load_batch(ds, model.make_seg(ds, &idx, 1));
        model.forward();
        model.reverse_forces();
        model.Eg.down(e, 1);
        if (!std::isfinite(e[0])) die("nonfinite energy");
        return e[0];
    };
    double e_ref = energy();
    model.F.down(f, 3 * ref.n);
    model.Vg.down(vir, 9);
    // Improper orthogonal transform x,y,z -> y,x,z, including periodic images.
    auto swap_xy = [](double* x) { std::swap(x[0], x[1]); };
    for (int i = 0; i < ref.n; ++i) swap_xy(&one[0].pos[3*i]);
    for (int i = 0; i < 3; ++i) swap_xy(&one[0].cell[3*i]);
    const double reflection = std::abs(energy()-e_ref);
    std::vector<double> rotated;
    model.F.down(rotated, 3 * ref.n);
    for (int i = 0; i < ref.n; ++i) swap_xy(&rotated[3*i]);
    double equiv = 0, ferr = 0, verr = 0;
    int strongest = 0;
    for (int i = 0; i < 3*ref.n; ++i) {
        if (!std::isfinite(f[i]) || !std::isfinite(rotated[i])) die("nonfinite force");
        equiv = std::max(equiv, std::abs(f[i]-rotated[i]));
        if (std::abs(f[i]) > std::abs(f[strongest])) strongest = i;
    }
    const double h = 2.e-6;
    one[0] = ref;
    for (int k = 0; k < 13; ++k) {
        const int i = k == 12 ? strongest : (3*((53*k)%ref.n)+k%3);
        one[0].pos[i] = ref.pos[i]+h;
        const double plus = energy();
        one[0].pos[i] = ref.pos[i]-h;
        const double minus = energy();
        one[0].pos[i] = ref.pos[i];
        ferr = std::max(ferr, std::abs(f[i]+(plus-minus)/(2*h)));
    }
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) {
        auto strained = [&](double s) {
            one[0] = ref;
            for (int i = 0; i < ref.n; ++i) one[0].pos[3*i+a] += s*ref.pos[3*i+b];
            for (int i = 0; i < 3; ++i) one[0].cell[3*i+a] += s*ref.cell[3*i+b];
            one[0].vol = std::abs(det3(one[0].cell));
            return energy();
        };
        const double plus = strained(h);
        const double minus = strained(-h);
        if (!std::isfinite(vir[3*a+b])) die("nonfinite virial");
        verr = std::max(verr, std::abs(vir[3*a+b]-(plus-minus)/(2*h)));
    }
    std::printf("FD {\"reflection_E_eV\":%.8g,\"reflection_F_eVA\":%.8g,\"force_eVA\":%.8g,\"virial_eV\":%.8g}\n",
                reflection, equiv, ferr, verr);
    return reflection <= 1e-11 && equiv <= 1e-10 && ferr < 1e-5 && verr < 1e-4 ? 0 : 1;
}
