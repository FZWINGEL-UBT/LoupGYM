// Include the unmodified production benchmark. Each run builds its own lists,
// integrator and weights; all eight runs share a single CUDA context.
#define main loupt_main
#include "../loupt/loupt.cu"
#undef main

int main(int argc, char **argv) {
    // Static validation on every frame via the identical WS dispatch, without
    // repeating CUDA context creation. --bench normally takes frame 0 only.
    if (argc >= 5 && std::strcmp(argv[1], "--frames") == 0) {
        char train[] = "--train";
        const int count = std::atoi(argv[3]);
        if (count < 1) return 2;
        for (int i = 0; i < count; ++i) {
            std::string base = std::string(argv[2]) + std::to_string(i);
            std::string xyz = base + ".xyz";
            setenv("LOUPT_WS_DUMP_EF", (base + ".bin").c_str(), 1);
            std::vector<char *> args{argv[0], train, xyz.data()};
            args.insert(args.end(), argv + 4, argv + argc);
            args.push_back(nullptr);
            const int status = loupt_main(static_cast<int>(args.size()) - 1, args.data());
            if (status) return status;
        }
        return 0;
    }
    if (argc < 2 || std::strcmp(argv[1], "--pair") != 0) return loupt_main(argc, argv);
    if (argc < 9) {
        std::fprintf(stderr, "--pair nameA checkpointA dgA nameB checkpointB dgB <common arguments>\n");
        return 2;
    }
    char load[] = "--load", name[] = "--name";
    for (int side : {0, 1, 1, 0, 1, 0, 0, 1}) {
        char **conf = argv + 2 + side * 3;
        setenv("LOUPT_WS_DG", conf[2], 1);
        std::vector<char *> args{argv[0], name, conf[0], load, conf[1]};
        args.insert(args.end(), argv + 8, argv + argc);
        args.push_back(nullptr);
        const int status = loupt_main(static_cast<int>(args.size()) - 1, args.data());
        if (status) return status;
        std::fflush(stdout);
    }
    return 0;
}
