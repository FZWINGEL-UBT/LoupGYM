#include "batch.cuh"
#include "transfer.hpp"

using namespace gym;

// Keep physical structures and methods fixed while reversing both dictionaries.
static std::vector<double> predictions(const f3r::Config& c, const std::vector<double>& theta,
                                       Frames& frames) {
    Capacity cap{0,0,int(frames.size())};
    for (auto& f:frames) {
        f.head_id=c.head(f.head_name);
        for (int i=0;i<f.n;++i) f.sp[i]=c.element(f.Z[i]);
        cap.n+=f.n;
        cap.edges+=int(f.csr1.col.size());
    }
    Batches batches(cap);
    f3r::Engine<double> engine(c,cap.n,cap.edges);
    Device<double> params(theta.size());
    params.put(theta.data());
    auto b=batches.upload(frames.data(),nullptr,cap.frames,nullptr);
    engine.evaluate(b.g,params.p,b.pred);
    std::vector<double> result(cap.outputs());
    batches.outputs.get(result.data());
    return result;
}

static void check(int argc,char** argv) {
    require(argc>=4,"test_transfer SOURCE TRAIN1.xyz TRAIN2.xyz ...");
    auto w=f3r::Weights::load(argv[1]);
    const auto& c=w.config;
    require(int(c.heads.size())==argc-2 && c.species.size()>1,"need one TRAIN file per source method");
    Vocab vocab;
    for (int z:c.species) vocab.get_or_add_z(z);
    for (const auto& h:c.heads) vocab.get_or_add_head(h);
    Frames frames;
    for (size_t h=0;h<c.heads.size();++h) {
        auto rows=loup_f_g1::read_extxyz(argv[h+2],vocab,c.heads[h],1.,false);
        require(!rows.empty() && rows[0].head_name==c.heads[h],"wrong TRAIN input");
        auto& f=rows[0];
        loup_f_g1::build_frame_csr(f,c.cutoff,f.csr1);
        compact_images(f);
        frames.push_back(std::move(f));
    }
    auto target=c;
    std::reverse(target.heads.begin(),target.heads.end());
    std::reverse(target.species.begin(),target.species.end());
    std::reverse(target.e0.begin(),target.e0.end()); // reverse both axes of the reference table
    const f3r::Layout layout(target);
    Options o;
    auto converted=transfer(w,target,layout,o);
    auto original=predictions(c,w.theta,frames);
    auto reordered=predictions(target,converted,frames);
    double worst=0;
    for (size_t i=0;i<original.size();++i) {
        double d=std::abs(reordered[i]-original[i]);
        require(d<1e-8,"reordered E/F/strain changed");
        worst=std::max(worst,d);
    }
    require(transfer({target,std::move(converted)},c,f3r::Layout(c),o)==w.theta,
            "lossy parameter round trip");
    auto reject=[&](const f3r::Config& bad) {
        const f3r::Layout other(bad);
        try { transfer(w,bad,other,o); }
        catch (const std::runtime_error&) { return; }
        throw std::runtime_error("invalid initialization accepted");
    };
    auto bad=c;
    bad.variant=c.variant==6 ? 5 : 6; reject(bad);
    bad=c; ++bad.width[1]; reject(bad);
    bad=c; bad.cutoff+=.1; reject(bad);
    auto expanded=c;
    expanded.heads.push_back("fresh-test-method");
    expanded.e0.resize(expanded.heads.size()*expanded.species.size());
    reject(expanded);
    o.new_heads.insert(expanded.heads.back());
    int z=1;
    while (std::find(c.species.begin(),c.species.end(),z)!=c.species.end()) ++z;
    if (z<=89) {
        expanded.species.push_back(z);
        expanded.e0.resize(expanded.heads.size()*expanded.species.size());
        reject(expanded);
        o.new_species.insert(z);
    }
    const f3r::Layout more(expanded);
    const auto added=transfer(w,expanded,more,o), fresh=more.initialize(o.seed);
    for (const auto& b:more.blocks) {
        if ((b.name=="element" && z<=89) || b.name=="method" || b.name.find(".energy")!=std::string::npos) {
            int end=b.offset+b.rows*b.cols;
            require(std::equal(added.begin()+end-b.cols,added.begin()+end,fresh.begin()+end-b.cols),
                    "new vocabulary row was not freshly initialized");
        }
    }
    o.new_heads.clear(); o.new_species.clear(); o.drop_unused=true;
    require(transfer({expanded,added},c,f3r::Layout(c),o)==w.theta,"dropping new rows changed shared tensors");
    std::printf("PASS: trained reorder max_abs=%.12g, exact round trip, new rows and strict exclusions\n",worst);
}

int main(int argc,char** argv) {
    try { check(argc,argv); }
    catch (const std::exception& e) { std::fprintf(stderr,"%s\n",e.what()); return 1; }
}
