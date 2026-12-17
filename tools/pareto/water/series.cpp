// One invocation of the unchanged LOUPT_WS benchmark per input row, one CUDA process.
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

int loupt_main(int, char**);

int main() {
    std::string name, ckpt, frame, repeat, dump;
    int count = 0;
    while (std::cin >> name >> ckpt >> frame >> repeat >> dump) {
        if (dump == "-") unsetenv("LOUPT_WS_DUMP_EF");
        else setenv("LOUPT_WS_DUMP_EF", dump.c_str(), 1);
        std::vector<std::string> args{"loupt", "--name", name, "--train", frame, "--load", ckpt,
                                      "--bench", repeat, "--bench-steps", "8"};
        std::vector<char*> argv;
        for (auto& s : args) argv.push_back(s.data());
        argv.push_back(nullptr);
        const int rc = loupt_main(static_cast<int>(args.size()), argv.data());
        if (rc != 0) return rc;
        ++count;
        std::fflush(stdout);
    }
    return count && std::cin.eof() ? 0 : 1;
}
