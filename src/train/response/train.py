"""Apply after production.py. No modifications to parent sources or model files."""
from production import work, relay, shell, replace, span, block

s=(work/'soap.cuh').read_text()
s=replace(s,'int species, int hidden) {','int species, int hidden, int mode) {')
s=span(s,'        const int shape[][2]', '        state_.alloc', '''        std::vector<std::pair<int,int>> shape;
        for(int z=0;z<species;z++){
            shape.insert(shape.end(),{{8,15},{23,1},{64,hidden},{hidden,1},{hidden,1},{1,1}});
            if(mode==2||mode==3)shape.emplace_back(hidden,1);
            if(mode==3)shape.emplace_back(hidden,1);
        }
        if(mode==2||mode==3)shape.emplace_back(4,16);
        if(mode)shape.emplace_back(mode==5?12:6,32);
        long count=0;
        for(auto s:shape)count+=s.first*s.second;
''')
s=replace(s,'        for (int z = 0; z < species; ++z) {','        {')
s=replace(s,'const int rows = s[0], cols = s[1];','const int rows = s.first, cols = s.second;')
(work/'soap.cuh').write_text(s)

s=(work/'train.cuh').read_text()
s=span(s,'struct Batch {','struct Model {',block((relay/'train.cuh').read_text(),'struct Batch {','struct Model {'))
s=replace(s,'if(z==c.oxygen()){','if(z==0){')
s=replace(s,'    }\n    void save(','''        // A separate RNG stream after identical local initialization. Weak
        // band-like *initial* profiles, not an imposed inner radius. No test labels.
        if(c.collective()){
            for(int z=0;z<2;z++)for(int j=0;j<c.hidden;j++)p[z*c.stride()+c.out()+j]=.02f*rand(rng);
            for(int z=0;z<2;z++)for(int b=0;b<2;b++)for(int j=0;j<16;j++){
                double r=c.L*std::sqrt(std::max(0.,(j-1)/16.));
                double u=(r-3.66)/.58;
                p[c.filter(z,b)+j]=float((b?-.06:.115)*exp(-u*u));
            }
            // k starts at zero: the linear and quadratic energies and forces
            // start exactly equal. Nonzero h gives a nonzero k gradient.
        }
        for(int j=c.bridge();j<c.size();j++){
            int bank=(j-c.bridge())/32;
            p[j]=(bank%(c.mode==5?4:2)==0?.0003f:.006f)*rand(rng);
        }
    }
    void save(''')
# Keep identical bridge RNG across arms regardless of extra outputs.
s=replace(s,'        for(int j=c.bridge();j<c.size();j++){','''        rng.seed(seed+717);rand.reset();
        for(int j=c.bridge();j<c.size();j++){''')
s=s.replace('SHW1','RSP1').replace('invalid sparse shell checkpoint','invalid response checkpoint')
s=span(s,'        int n=0,e=0,ne=0;', '    Score score(', block((relay/'train.cuh').read_text(),'        int n=0,e=0;', '    Score score('))
s=replace(s,'RelaySoap opt(net.p.p,net.dp.p,m.c.ns,m.c.hidden);','RelaySoap opt(net.p.p,net.dp.p,m.c.ns,m.c.hidden,m.c.mode);')
s=replace(s,'    for(int ep=1;ep<=epochs;ep++){','''    net.score(dev,net.p.p).print("initial");
    for(int ep=1;ep<=epochs;ep++){''')
(work/'train.cuh').write_text(s)

s=(work/'main.cu').read_text()
s=span(s,'    vector<int> offsets=', '        vector<double> d(c.size());', '''    vector<int> offsets;
    for(int z=0;z<2;z++){
        int base=z*c.stride();
        for(int k:{0,c.source(),c.head(),c.head()+64*c.hidden,c.head()+65*c.hidden,c.out()-1})offsets.push_back(base+k);
        if(c.collective())for(int k=0;k<c.mode-1;k++)offsets.push_back(base+c.out()+k*c.hidden);
    }
    for(int k=2*c.stride();k<c.bridge();k+=16)offsets.push_back(k);
    for(int k=c.bridge();k<c.size();k+=32)offsets.push_back(k);
    offsets.push_back(c.size());
    int blocks=int(offsets.size())-1;
    double worst=0;
    for(int k=0;k<blocks;k++){
        int a=offsets[k],end=offsets[k+1];int z=std::min(a/c.stride(),2);
''')
s=s.replace('blocks*c.ns,worst','blocks,worst').replace('shell system=','response system=').replace('shell: %s','response: %s')
(work/'main.cu').write_text(s)
s=(shell/'diagnostics.cuh').read_text()
s=replace(s,'    std::ofstream out(output);','''    std::ofstream ew(string(output)+".ew");ew.exceptions(std::ios::failbit|std::ios::badbit);ew<<std::setprecision(17);
    std::ofstream out(output);''')
s=replace(s,'        vector<double3> x(d.n)', '''        ew<<k;
        for(auto o:{&a.out,&b.out}){
            vector<double> e(d.n),w(9*d.n);o->E.read(e.data(),e.size());o->W.read(w.data(),w.size());
            ew<<'\\t'<<std::accumulate(e.begin(),e.end(),0.);
            for(int j=0;j<9;j++){double v=0;for(int i=0;i<d.n;i++)v+=w[9*i+j];ew<<'\\t'<<v;}
        }
        ew<<'\\n';
        vector<double3> x(d.n)''')
(work/'diagnostics.cuh').write_text(s)

s=(work/'dynamics.cuh').read_text()
s=replace(s,'    const auto start=Clock::now();','''    const int warmup=steps>=256&&repeat==8?64:0;
    auto start=Clock::now();double sumD=0,sumKD=0;''')
s=replace(s,'        if (k==steps) break;','''        sumD+=drift;sumKD+=k*drift;
        if(k==warmup&&warmup)start=Clock::now();
        if (k==steps) break;''')
s=replace(s,'    std::printf("relay_md n=', '''    double slope=(sumKD-.5*steps*sumD)*12/(double(steps)*(steps+1)*(steps+2))*1000/dt;
    std::printf("warmup=%d slope_meV_atom_ps=%.9g ",warmup,slope);
    std::printf("relay_md n=''')
s=replace(s,'1e9*seconds/n/steps','1e9*seconds/n/(steps-warmup)')
(work/'dynamics.cuh').write_text(s)
