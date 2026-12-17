#pragma once
#include "sampler.hpp"
#include <set>

namespace gym {
struct Loss {
    double energy=1, force=20, stress=100, huber=0, pair=1, center=0;
    int sites=0;
};

struct Options {
    Sampling sampling;
    Loss loss;
    std::vector<Source> train, valid;
    std::string resume, save, state, init;
    std::set<std::string> new_heads;
    std::set<int> new_species;
    bool drop_unused=false;
    int arm=6, epochs=12, micro=16, seed=42, draw_seed=42, threads=1;
    int stop=0, save_every=0, refresh=32, eval_every=1, train_metrics=0;
    double lr=.001, final_lr=.0001, ema=.98;
    bool narrow=false, timing=false, draw_only=false;

    static void usage() {
        std::puts("f3r_train --train-head NAME=XYZ [--valid-head NAME=XYZ] --save-ema FILE\n"
                  "  [--arm R1..R6] [--narrow] [--epochs 12] [--batch 256] [--microbatch 16]\n"
                  "  [--lr .001] [--lr-final .0001] [--ema .98] [--soap-refresh 32]\n"
                  "  [--wE 1] [--wF 20] [--wS 100] [--force-sites N] [--force-huber D]\n"
                  "  [--paired-head NAME=XYZ] [--pair-mode delta|absolute] [--pair-weight 1] [--pair-center-weight 0]\n"
                  "  [--epoch-samples 1048576 --balance-low matpes=65536 --protect-tail omat24=229325]\n"
                  "  [--seed 42] [--draw-seed N] [--data-threads N] [--timing] [--eval-every N] [--train-metrics N]\n"
                  "  [--save-state FILE] [--save-every STEPS] [--resume FILE] [--stop-after STEPS]\n"
                  "  [--init-from MODEL [--init-new-head NAME] [--init-new-species Z] [--init-drop-unused]]\n"
                  "  [--valid-paired-head NAME=XYZ]  Score absolute forces and differential response.\n"
                  "  [--draw-only]  Print planned epoch hashes without initializing CUDA or fitting.\n"
                  "Repeat head options in dataset order. --stop-after is absolute; keep --epochs fixed on restart.");
    }

    Options()=default;
    Options(int argc, char** argv) {
        auto& s=sampling;
        std::set<std::string> seen;
        bool absolute=false;
        for (int i=1; i<argc; ++i) {
            std::string key=argv[i];
            if (key=="--help") { usage(); std::exit(0); }
            require(seen.insert(key).second || key=="--train-head" || key=="--valid-head" ||
                    key=="--init-new-head" || key=="--init-new-species", "duplicate "+key);
            if (key=="--init-drop-unused") { drop_unused=true; continue; }
            if (key=="--narrow") { narrow=true; continue; }
            if (key=="--soap-center") continue; // mandatory in F3R
            if (key=="--timing") { timing=true; continue; }
            if (key=="--draw-only") { draw_only=true; continue; }
            require(++i<argc && argv[i][0] && std::strncmp(argv[i],"--",2), "missing value for "+key);
            std::string value=argv[i];
            auto number=[&](int min=1) {
                int n;
                require(loup_f_g1::parse_strict_int(value,n) && n>=min, "invalid integer for "+key);
                return n;
            };
            auto real=[&]() {
                double x;
                require(loup_f_g1::parse_strict_double(value,x) && x>=0., "invalid number for "+key);
                return x;
            };
            auto split=[&]() {
                size_t p=value.find('=');
                require(p!=std::string::npos && p && p+1<value.size(), "expected NAME=VALUE for "+key);
                std::string name=value.substr(0,p); value.erase(0,p+1); return name;
            };
            if (key=="--train-head" || key=="--valid-head") {
                auto name=split(); (key=="--train-head" ? train : valid).push_back({name,value});
            } else if (key=="--valid-paired-head") {
                auto name=split();
                valid.push_back({name,value,true});
            } else if (key=="--arm") {
                require(value.size()==2 && value[0]=='R' && value[1]>='1' && value[1]<='6', "expected R1..R6");
                arm=value[1]-'0';
            } else if (key=="--seed") seed=number(0);
            else if (key=="--draw-seed") draw_seed=number(0);
            else if (key=="--data-threads") threads=number();
            else if (key=="--epochs") epochs=number();
            else if (key=="--eval-every") eval_every=number();
            else if (key=="--train-metrics") train_metrics=number();
            else if (key=="--batch") s.batch=number();
            else if (key=="--microbatch") micro=number();
            else if (key=="--epoch-samples") s.samples=number();
            else if (key=="--balance-low") { s.low_head=split(); s.replay=number(); }
            else if (key=="--protect-tail") { s.tail_head=split(); s.protect=number(); }
            else if (key=="--paired-head") {
                s.paired_head=split();
                train.push_back({s.paired_head,value});
            } else if (key=="--pair-mode") {
                absolute=value=="absolute";
                require(absolute || value=="delta", "expected delta or absolute");
            } else if (key=="--pair-weight") loss.pair=real();
            else if (key=="--pair-center-weight") loss.center=real();
            else if (key=="--force-huber") loss.huber=real();
            else if (key=="--force-sites") loss.sites=number();
            else if (key=="--wE") loss.energy=real();
            else if (key=="--wF") loss.force=real();
            else if (key=="--wS") loss.stress=real();
            else if (key=="--lr") lr=real();
            else if (key=="--lr-final") final_lr=real();
            else if (key=="--ema") ema=real();
            else if (key=="--soap-refresh") refresh=number();
            else if (key=="--stop-after") stop=number();
            else if (key=="--save-every") save_every=number();
            else if (key=="--save-state") state=value;
            else if (key=="--save-ema") save=value;
            else if (key=="--resume") resume=value;
            else if (key=="--init-from") init=value;
            else if (key=="--init-new-head") require(new_heads.insert(value).second,"duplicate new head");
            else if (key=="--init-new-species") require(new_species.insert(number()).second,"duplicate new species");
            else throw std::runtime_error("unknown option "+key);
        }
        if (!seen.count("--draw-seed")) draw_seed=seed;
        if (!seen.count("--microbatch")) micro=std::min(s.batch,micro);
        require(lr>0 && final_lr<=lr && ema<1 && threads<=64 && micro<=s.batch && micro<=65535,
                "invalid learning rate, EMA, microbatch or thread count");
        require(!train.empty() && (draw_only || !save.empty()), "--train-head and --save-ema required for training");
        require(!s.protect || s.replay, "--protect-tail requires --balance-low");
        require((!stop && !save_every) || !state.empty(), "supply --save-state to pause or checkpoint");
        require(!draw_only || (resume.empty() && save.empty() && state.empty() && valid.empty()),
                "--draw-only does not read or write models or validation data");
        require(save.empty() || (save!=state && save!=resume), "model and state paths must differ");
        require(!init.empty() || (!drop_unused && new_heads.empty() && new_species.empty()),
                "initialization policy requires --init-from");
        require(init.empty() || (resume.empty() && !draw_only), "--init-from excludes --resume and --draw-only");
        require(init.empty() || (init!=save && init!=save+".part" && init!=state && init!=state+".part"),
                "output would overwrite initialization checkpoint");
        for (const auto& file:valid) if (file.paired)
            require(file.head==s.paired_head,"--valid-paired-head requires the same --paired-head");
        for (const auto* inputs : {&train,&valid}) for (const auto& file:*inputs)
            require(file.path!=save && file.path!=state, "output would overwrite input data");
        require(loss.pair>0 && (loss.energy || loss.force || loss.stress), "invalid loss weights");
        require(s.paired_head.empty() || (micro%2==0 && loss.force), "pairs require even microbatch and nonzero wF");
        require(!seen.count("--pair-mode") || !s.paired_head.empty(), "--pair-mode requires --paired-head");
        if (!s.paired_head.empty()) {
            int matched=0;
            for (const auto& file:train) matched+=file.head==s.paired_head;
            require(matched==1, "paired head must be distinct from ordinary training heads");
        }
        require((!seen.count("--pair-weight") && !seen.count("--pair-center-weight")) ||
                (!s.paired_head.empty() && !absolute), "pair weights require delta mode");
        if (absolute) loss.pair=0;
    }
};
} // namespace gym
