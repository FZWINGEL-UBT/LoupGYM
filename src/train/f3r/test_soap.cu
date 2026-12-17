#include "optimizer.cuh"
using namespace gym;

// Compare a strided rectangular matrix to the same tiles materialized as
// independent compact tensors. Uneven dimensions exercise both orientations.
int main() {
    Options options;
    options.refresh=2;
    f3r::Config c;
    c.narrow(); c.species={8}; c.heads={"PBE"}; c.e0={0};
    f3r::Layout wide(c),compact(c);
    constexpr int rows=158, cols=263, size=rows*cols;
    wide.blocks={{"wide",0,rows,cols}};
    wide.size=compact.size=size;
    compact.blocks.clear();
    std::vector<int> original;
    for (int i=0;i<3;++i) for (int j=0;j<5;++j) {
        int a=i*rows/3,b=(i+1)*rows/3,l=j*cols/5,r=(j+1)*cols/5;
        compact.blocks.push_back({"tile",int(original.size()),b-a,r-l});
        for (int x=a;x<b;++x) for (int y=l;y<r;++y) original.push_back(x*cols+y);
    }
    Optimizer strided(wide,options),packed(compact,options);
    for (auto* opt:{&strided,&packed}) { opt->live.clear(); opt->ema.clear(); }
    std::vector<float> a(size),b(size);
    Rng64 rng(13);
    for (int step=1;step<=3;++step) {
        for (float& x:a) x=rng.unif(-.001,.001);
        for (int k=0;k<size;++k) b[k]=a[original[k]];
        strided.grad.put(a.data()); packed.grad.put(b.data());
        strided.soap.step(.003,step); packed.soap.step(.003,step);
        strided.live.get(a.data()); packed.live.get(b.data());
        for (int k=0;k<size;++k) require(std::isfinite(b[k]) && b[k]==a[original[k]],"strided update mismatch");
    }
    require(std::any_of(a.begin(),a.end(),[](float x){ return x!=0; }),"all updates zero");
    std::puts("PASS: strided 158x263 SOAP equals 15 independently packed tiles");
}
