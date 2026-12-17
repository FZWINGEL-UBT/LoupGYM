// --gradcheck does not restore checkpoint weights. Evaluate the same sampled
// parameter coordinates using the trained point and a fourth-order stencil.
#define main loupt_main
#include "loupt.cu"
#undef main

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    Opts o;
    o.load = argv[1];
    apply_checkpoint_opts(o);
    auto frames = load_extxyz(argv[2]);
    std::set<int> species;
    for (const auto& frame : frames) species.insert(frame.Z.begin(), frame.Z.end());
    const std::vector<int> zs(species.begin(), species.end());
    if (frames.size() < 2) die("need two training frames for gradient check");
    frames.resize(2);
    assign_species(frames, zs);
    Model<double> model;
    model.setup_dims(o, zs);
    model.init_params(o.seed);
    Dataset<double> data;
    std::vector<double> e0(zs.size());
    build_dataset(data, frames, o, make_zbl(o, zs), e0);
    model.compute_G(data);
    calibrate(model, data);
    load_checkpoint(model, o, zs, &e0);
    model.e0z.zero(zs.size(), model.st);
    set_eref(data, e0);
    model.setup_opt(0., 0., 8, 128);
    model.compute_G(data);
    Model<double>::LossW weights{1., 100., data.has_mol ? 120. : 40.,
                                 data.has_ei ? 1. : 0., data.has_mol ? 7. : 0., .7, .3};
    if (!data.has_S) weights.ws = 0.;
    int idx[] = {0, 1};
    const auto seg = model.make_seg(data, idx, 2);
    model.load_batch(data, seg);
    model.g.zero(model.ntot, model.st);
    model.loss_acc.zero(1, model.st);
    model.grads(weights);
    std::vector<double> g, p, loss;
    model.g.down(g, model.ntot);
    model.p.down(p, model.ntot);
    auto value = [&](long i, double v) {
        double base = p[i];
        p[i] = v;
        model.p.up(p);
        p[i] = base;
        model.load_batch(data, seg);
        model.loss_acc.zero(1, model.st);
        model.forward();
        model.reverse_forces();
        model.loss(weights);
        model.loss_acc.down(loss, 1);
        return loss[0];
    };
    double worst = 0;
    for (const auto& slot : model.slots) {
        double scale = 0, err = 0;
        for (int j = 0; j < 4; ++j) {
            long i = slot.off + ((7919L*j)%slot.n);
            const double x = p[i], h = 2.e-5*std::max(1., std::abs(x));
            auto central = [&](double s) {
                const double plus = value(i, x+s);
                const double minus = value(i, x-s);
                return (plus-minus)/(2*s);
            };
            const double d1 = central(h), d2 = central(h/2);
            const double fd = (4*d2-d1)/3;
            if (!std::isfinite(g[i]) || !std::isfinite(fd)) die("nonfinite gradient");
            scale = std::max(scale, std::abs(fd));
            err = std::max(err, std::abs(fd-g[i]));
        }
        const double rel = err/std::max(scale, 1.e-12);
        worst = std::max(worst, rel);
        std::printf("%s max|fd| %.6g max|diff| %.6g rel %.6g\n", slot.name.c_str(), scale, err, rel);
    }
    std::printf("parameter gradients: %zu blocks, 4 entries each, worst relative %.6g\n", model.slots.size(), worst);
    return worst <= 1.e-5 ? 0 : 1;
}
