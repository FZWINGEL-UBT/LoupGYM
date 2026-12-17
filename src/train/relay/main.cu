#include "train.cuh"
#include "dynamics.cuh"
namespace relay {
static double& component(double3& x,int k){return k==0?x.x:k==1?x.y:x.z;}
// Check the entire native loss (including the stress sign), not just dE/dtheta.
void check_model(Model& m,const Frame& frame){
    const auto c=m.c;
    auto data=pack({frame},c,m.offset);auto& b=*data.front();
    Session<double> net(m);net.reserve(data,true);auto g=net.out.graph(b);
    auto eval=[&](){
        net.predict.run(g);Score s;s.add(b,net.out);
        return .5*(4*s.e+s.f/(3*b.n)+40*s.s/9);
    };
    eval();net.backward(b,4,40,1);
    vector<double> grad(c.size()),p(m.p.begin(),m.p.end());net.dp.read(grad.data(),grad.size());
    std::mt19937 rng(914);std::normal_distribution<double> rnd;
    vector<int> offsets={0,120,c.source(),c.head(),c.head()+64*c.hidden,c.head()+65*c.hidden,c.stride()-1,c.stride()};
    if(c.mode>=3)offsets.insert(offsets.begin()+2,c.prepass());
    int blocks=int(offsets.size())-1;
    double worst=0;
    for(int z=0;z<c.ns;z++)for(int k=0;k<blocks;k++){
        int a=z*c.stride()+offsets[k],end=z*c.stride()+offsets[k+1];
        vector<double> d(c.size());double exact=0;
        for(int j=a;j<end;j++){d[j]=rnd(rng)/sqrt(end-a);exact+=d[j]*grad[j];}
        auto sample=[&](double eps){auto q=p;for(int j=a;j<end;j++)q[j]+=eps*d[j];net.p.upload(q.data(),q.size());return eval();};
        double h=2e-5,fd=(sample(-2*h)-8*sample(-h)+8*sample(h)-sample(2*h))/(12*h);
        double err=std::abs(fd-exact)/std::max({std::abs(fd),std::abs(exact),1e-6});
        if(!std::isfinite(err))throw std::runtime_error("nonfinite parameter derivative");
        if(err>1e-5)printf("gradient species=%d block=%d exact=%.12g fd=%.12g rel=%.3g\n",z,k,exact,fd,err);
        worst=std::max(err,worst);
    }
    net.p.upload(p.data(),p.size());eval();
    vector<double> w(9*b.n),E(b.n);vector<double3> F(b.n),x(b.m),u(b.n);vector<int> row(b.n+1),dst(b.m);
    net.out.F.read(F.data(),b.n);net.out.W.read(w.data(),w.size());net.out.E.read(E.data(),b.n);
    b.x.read(x.data(),b.m);b.row.read(row.data(),b.n+1);b.dst.read(dst.data(),b.m);
    auto energy=[&](const vector<double3>& v){
        b.x.upload(v.data(),v.size());net.predict.run(g);vector<double> e(b.n);net.out.E.read(e.data(),e.size());
        return std::accumulate(e.begin(),e.end(),0.);
    };
    double maxfd=0;
    for(int k=0;k<12;k++){
        double d=0;
        if(k<9)for(int i=0;i<b.n;i++)d-=w[i*9+k];
        else d=-component(F.front(),k-9);
        auto sample=[&](double eps){auto v=x;
            for(int i=0;i<b.n;i++)for(int e=row[i];e<row[i+1];e++){
                if(k<9)component(v[e],k/3)+=eps*component(x[e],k%3);
                else component(v[e],k-9)+=eps*((dst[e]==0)-(i==0));
            }
            return energy(v);
        };
        double h=1e-5,fd=(sample(-2*h)-8*sample(-h)+8*sample(h)-sample(2*h))/(12*h);
        maxfd=std::max(maxfd,std::abs(fd-d)/std::max(1.,std::abs(d)));
    }
    auto transform=[](double3 a){return double3{.6*a.x-.8*a.y,.8*a.x+.6*a.y,-a.z};};
    for(auto& v:x)v=transform(v);
    double o3=std::abs(energy(x)-std::accumulate(E.begin(),E.end(),0.));
    net.out.F.read(u.data(),u.size());
    for(int i=0;i<b.n;i++){auto a=transform(F[i]);o3=std::max({o3,std::abs(a.x-u[i].x),std::abs(a.y-u[i].y),std::abs(a.z-u[i].z)});}
    printf("gradcheck blocks=%d max_relative=%.4g affine_position=%.4g O3=%.4g\n",blocks*c.ns,worst,maxfd,o3);
    if(!(worst<1e-5&&maxfd<1e-6&&o3<=1e-11))throw std::runtime_error("gradient gate failed");
}
void parity(Model& m,const Dataset& data){
    Session<float> a(m);Session<double> b(m);a.reserve(data,false);b.reserve(data,false);
    a.predict.freeze(m.p);
    double sq=0,mx=0,bias=0,de=0,dw=0;long count=0;
    for(auto& d:data){
        a.predict.run(a.out.graph(*d));b.predict.run(b.out.graph(*d));
        vector<double3> x(d->n),y(d->n);a.out.F.read(x.data(),x.size());b.out.F.read(y.data(),y.size());
        for(int i=0;i<d->n;i++)for(int j=0;j<3;j++){
            double r=component(y[i],j),e=1000*(component(x[i],j)-r);sq+=e*e;bias+=e*((r>0)-(r<0));mx=std::max(mx,std::abs(e));count++;
        }
        vector<double> p(9*d->n),q(9*d->n);a.out.W.read(p.data(),p.size());b.out.W.read(q.data(),q.size());
        for(int k=0;k<9;k++){double delta=0;for(int i=0;i<d->n;i++)delta+=p[i*9+k]-q[i*9+k];dw=std::max(dw,1000*std::abs(delta)/d->n);}
        a.out.E.read(p.data(),d->n);b.out.E.read(q.data(),d->n);double delta=0;for(int i=0;i<d->n;i++)delta+=p[i]-q[i];de=std::max(de,1000*std::abs(delta)/d->n);
    }
    printf("fp32_vs_fp64 F_rms=%.8g max=%.8g signed=%.8g maxE=%.8g maxVirial=%.8g\n",sqrt(sq/count),mx,bias/count,de,dw);
    if(!(sqrt(sq/count)<.5&&mx<4&&de<.02&&dw<.1))throw std::runtime_error("precision gate failed");
}
} // namespace relay
int main(int argc,char** argv)try{
    using namespace relay;
    if(argc==13&&string(argv[1])=="fit"){
        string sys=argv[2];if(sys!="water"&&sys!="sto")throw std::invalid_argument("system");
        Config c{sys=="water"?2:3,std::stoi(argv[4]),std::stoi(argv[3]),std::stod(argv[5]),std::stod(argv[6]),std::stod(argv[7])};
        int seed=std::stoi(argv[8]),epochs=std::stoi(argv[9]);double lr=std::stod(argv[10]);string root=argv[11];
        if(c.mode<0||c.mode>4||(c.hidden!=16&&c.hidden!=32)||!(c.R>2.52&&c.L>2.52&&c.taper>=0&&c.taper<std::min(c.R,c.L)&&epochs>0&&lr>0))throw std::invalid_argument("model or fit parameters");
        Model m(c);printf("relay system=%s mode=%d H=%d R=%g L=%g taper=%g seed=%d epochs=%d lr=%g\n",sys.c_str(),c.mode,c.hidden,c.R,c.L,c.taper,seed,epochs,lr);
        fit(m,frames(root+(c.ns==2?"/train_aug.xyz":"/train.xyz"),c.ns),frames(root+"/valid.xyz",c.ns),seed,epochs,lr,argv[12]);return 0;
    }
    if(argc>=4){
        string op=argv[1];auto m=Model::load(argv[2]);
        if(op=="md"&&argc==8){
            Session<float> net(m);net.predict.freeze(m.p);
            relay_md<Engine<float,float>&>(net.predict,argv[3],m.c.ns==2,m.c.radius(),std::stoi(argv[4]),std::stoi(argv[5]),std::stod(argv[6]),std::stod(argv[7]));return 0;
        }
        if(op=="check"||op=="score"){
            auto f=frames(argv[3],m.c.ns);if(op=="check")check_model(m,f.front());
            auto data=pack(f,m.c,m.offset);Session<float> net(m);net.reserve(data,false);
            net.predict.freeze(m.p);net.score(data,net.p.p).print(argv[3]);if(op=="check")parity(m,data);return 0;
        }
    }
    fprintf(stderr,"fit sto|water MODE H R L TAPER SEED EPOCHS LR DATA_DIR OUT\ncheck|score MODEL XYZ\nmd MODEL XYZ REPEAT STEPS DT_FS SKIN\n");return 2;
}catch(const std::exception& e){fprintf(stderr,"relay: %s\n",e.what());return 1;}
