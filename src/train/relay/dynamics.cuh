#pragma once

#include <cuda_runtime.h>
#include <cub/block/block_reduce.cuh>
#include <cub/device/device_scan.cuh>
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace relay_dynamics {

inline void check(cudaError_t code) {
    if (code != cudaSuccess)
        throw std::runtime_error(std::string("Relay MD: ") + cudaGetErrorString(code));
}

template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t n = 0) { if (n) allocate(n); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { if (p) cudaFree(p); }
    void allocate(size_t n) {
        if (p) { check(cudaFree(p)); p = nullptr; }
        check(cudaMalloc(&p, n * sizeof(T)));
    }
    void upload(const T* src, size_t n) {
        check(cudaMemcpy(p, src, n * sizeof(T), cudaMemcpyHostToDevice));
    }
};

__host__ __device__ inline double3 add(double3 a, double3 b) {
    return {a.x+b.x, a.y+b.y, a.z+b.z};
}
__host__ __device__ inline double3 sub(double3 a, double3 b) {
    return {a.x-b.x, a.y-b.y, a.z-b.z};
}
__host__ __device__ inline double3 scale(double3 a, double k) {
    return {a.x*k, a.y*k, a.z*k};
}
__host__ __device__ inline double dot(double3 a, double3 b) {
    return a.x*b.x + a.y*b.y + a.z*b.z;
}
inline double3 cross3(double3 a, double3 b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
struct Box {
    double3 a, b, c, ra, rb, rc;
    int3 bins;
    __host__ __device__ double3 cart(double i, double j, double k) const {
        return add(add(scale(a,i), scale(b,j)), scale(c,k));
    }
    __device__ int id(int3 q) const { return (q.z*bins.y+q.y)*bins.x+q.x; }
};

struct System {
    Box box{};
    double inv_mass[3];
    double3 com_velocity{};
    std::vector<int> species;
    std::vector<double3> x, p;
};

inline std::string field(const std::string& line, const std::string& key) {
    size_t i = line.find(key + "=");
    if (i == std::string::npos) return {};
    i += key.size()+1;
    if (line[i] != '"') return line.substr(i, line.find_first_of(" \t\r", i) - i);
    size_t end = line.find('"', ++i);
    if (end == std::string::npos) throw std::runtime_error("Relay MD: unterminated " + key);
    return line.substr(i, end-i);
}

inline System load(const char* path, bool water, int repeat, double radius) {
    std::ifstream in(path);
    std::string line;
    int count;
    if (!in || !std::getline(in, line) || !(std::istringstream(line) >> count) || count < 1 ||
        !std::getline(in, line)) throw std::runtime_error(std::string("Relay MD: bad XYZ header: ") + path);
    const std::string prefix = water ? "species:S:1:pos:R:3:mol_id:I:1:momenta:R:3" :
                                       "species:S:1:pos:R:3:momenta:R:3";
    if ((field(line,"Properties")+":").find(prefix+":") != 0)
        throw std::runtime_error("Relay MD: expected Properties=" + prefix + ":...");
    const auto pbc = field(line, "pbc");
    if (!pbc.empty() && pbc != "T T T" && pbc != "1 1 1")
        throw std::runtime_error("Relay MD: fully periodic frame required");
    System s;
    Box& h = s.box;
    std::istringstream lattice(field(line, "Lattice"));
    if (!(lattice >> h.a.x >> h.a.y >> h.a.z >> h.b.x >> h.b.y >> h.b.z >> h.c.x >> h.c.y >> h.c.z))
        throw std::runtime_error("Relay MD: bad lattice");
    int n = count;
    for (int d=0; d<3; ++d) {
        if (n > (INT_MAX-1)/repeat) throw std::overflow_error("Relay MD: too many atoms");
        n *= repeat;
    }
    s.x.reserve(n); s.p.reserve(n); s.species.reserve(n);
    const double masses[] = {water ? 15.999 : 87.62, water ? 1.008 : 47.867, 15.999};
    for (int z=0; z<3; ++z) s.inv_mass[z] = 1.0/masses[z];
    double mass = 0;
    for (int i=0; i<count; ++i) {
        if (!std::getline(in,line)) throw std::runtime_error("Relay MD: truncated XYZ frame");
        std::istringstream row(line);
        std::string name;
        int molecule;
        double3 x, p;
        if (!(row >> name >> x.x >> x.y >> x.z) || (water && !(row >> molecule)) ||
            !(row >> p.x >> p.y >> p.z) || !std::isfinite(dot(x,x)+dot(p,p)))
            throw std::runtime_error("Relay MD: bad XYZ atom " + std::to_string(i+1));
        int z = water ? (name=="O" ? 0 : name=="H" ? 1 : -1) :
                        (name=="Sr" ? 0 : name=="Ti" ? 1 : name=="O" ? 2 : -1);
        if (z < 0) throw std::runtime_error("Relay MD: unexpected element " + name);
        s.species.push_back(z); s.x.push_back(x); s.p.push_back(p);
        s.com_velocity = add(s.com_velocity,p); mass += masses[z];
    }
    s.com_velocity = scale(s.com_velocity,1.0/mass);
    const Box base = h;
    h.a = scale(h.a,repeat); h.b = scale(h.b,repeat); h.c = scale(h.c,repeat);
    const double vol = dot(h.a,cross3(h.b,h.c));
    if (!std::isfinite(vol) || vol == 0) throw std::runtime_error("Relay MD: singular lattice");
    h.ra = scale(cross3(h.b,h.c), 1.0/vol);
    h.rb = scale(cross3(h.c,h.a), 1.0/vol);
    h.rc = scale(cross3(h.a,h.b), 1.0/vol);
    auto bins = [=](double3 r) {
        double k = 1.0/(radius*std::sqrt(dot(r,r)));
        if (!(k > 2)) throw std::runtime_error("Relay MD: repeat more; all cell heights must exceed 2*(cutoff+skin)");
        return int(std::min(k, double(INT_MAX-1)));
    };
    h.bins = {bins(h.ra),bins(h.rb),bins(h.rc)};
    // Coarsen sparse boxes so that the histogram also takes O(n) space.
    int3& b = h.bins;
    while (double(b.x)*b.y*b.z > std::max(n,8)) {
        int& longest = std::max({b.x,b.y,b.z}) == b.x ? b.x : b.y >= b.z ? b.y : b.z;
        longest = (longest+1)/2;
    }
    for (int k=0;k<repeat;++k) for (int j=0;j<repeat;++j) for (int i=0;i<repeat;++i) {
        if (!(i|j|k)) continue;
        const double3 shift = base.cart(i,j,k);
        for (int a=0;a<count;++a) {
            s.x.push_back(add(s.x[a],shift)); s.p.push_back(s.p[a]); s.species.push_back(s.species[a]);
        }
    }
    return s;
}

constexpr int threads = 128;
inline int blocks(int n) { return 1+(n-1)/threads; }

static __global__ void bin_atoms(int n, Box h, double3* x, double3* ref, int3* cell, int* hist) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    double3 p = x[i];
    double a=dot(p,h.ra), b=dot(p,h.rb), c=dot(p,h.rc);
    int3 q = {min(int((a-floor(a))*h.bins.x),h.bins.x-1),
              min(int((b-floor(b))*h.bins.y),h.bins.y-1),
              min(int((c-floor(c))*h.bins.z),h.bins.z-1)};
    x[i] = ref[i] = sub(p,h.cart(floor(a),floor(b),floor(c)));
    cell[i] = q;
    atomicAdd(hist+h.id(q),1);
}

struct alignas(16) SortedAtom { double x, y, z; int id; };

static __global__ void scatter(int n, Box h, const double3* x, const int3* cell,
                               int* cursor, SortedAtom* sorted) {
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= n) return;
    double3 p=x[i];
    sorted[atomicAdd(cursor+h.id(cell[i]),1)] = {p.x,p.y,p.z,i};
}

__device__ inline int wrap(int& u, int dim) {
    int d = (u>=dim) - (u<0);
    u -= d*dim;
    return d;
}

// A bin is at least one list radius thick along each face normal. Visit only
// the positive half of the 27-bin stencil, including distinct periodic images
// of the same bin when a dimension is two. Each accepted pair owns both slots.
template<bool fill>
static __global__ void pairs(int n, Box h, double radius2, const double3* x, const int3* cell,
                             const int* starts, const SortedAtom* sorted, const double3* images,
                             int* cursor, unsigned long long* total, int* dst, int* rev,
                             unsigned char* image) {
    int lane=threadIdx.x%32, i=blockIdx.x*(threads/32)+threadIdx.x/32;
    if (i>=n) return;
    int degree=0;
    double3 xi=x[i];
    int3 home=cell[i];
    #pragma unroll 1
    for (int code=13;code<27;++code) {
        int3 q={home.x+code%3-1,home.y+code/3%3-1,home.z+code/9-1};
        int im=13+wrap(q.x,h.bins.x)+3*wrap(q.y,h.bins.y)+9*wrap(q.z,h.bins.z);
        int c=h.id(q), end=starts[c+1];
        double3 shift=images[im];
        for (int k=starts[c]; k<end; k+=32) {
            bool hit=false;
            int j=-1;
            if (k+lane<end) {
                SortedAtom p=sorted[k+lane];
                j=p.id;
                double3 d=add(sub({p.x,p.y,p.z},xi),shift);
                hit=(code!=13 || i<j) && dot(d,d)<=radius2;
            }
            if constexpr (!fill) {
                degree += __popc(__ballot_sync(0xffffffff,hit));
                if (hit) atomicAdd(cursor+j,1);
            } else if (hit) {
                int a=atomicAdd(cursor+i,1), b=atomicAdd(cursor+j,1);
                dst[a]=j; dst[b]=i; rev[a]=b; rev[b]=a;
                image[a]=im; image[b]=26-im;
            }
        }
    }
    if (!fill && !lane && degree) {
        atomicAdd(cursor+i,degree);
        atomicAdd(total,2ull*degree);
    }
}

static __global__ void geometry(int n, const int* row, const int* dst, const unsigned char* image,
                                const double3* images, const double3* x, double3* dx) {
    int i=blockIdx.x*(threads/32)+threadIdx.x/32;
    if (i>=n) return;
    double3 xi=x[i];
    for (unsigned e=row[i]+threadIdx.x%32; e<unsigned(row[i+1]); e+=32)
        dx[e]=add(sub(x[dst[e]],xi),images[image[e]]);
}

struct Sample {
    double potential, kinetic;
    double3 force;
    int flags, step;
};
struct Sum {
    __device__ Sample operator()(Sample a, Sample b) const {
        return {a.potential+b.potential,a.kinetic+b.kinetic,add(a.force,b.force),a.flags|b.flags,0};
    }
};
using Reduce = cub::BlockReduce<Sample, threads>;
struct Motion {
    double dt, limit2, inv_mass[3];
    double3 vcm;
    int steps;
};

// At entry p is half a step behind x (except at step zero). Complete the
// kick, measure at equal time, then take the next half kick and drift. Only
// coordinates use the translating COM frame; momenta and KE retain ASE units.
static __global__ void verlet(int n, Motion m, const int* z, double3* x, double3* p,
                              const double3* ref, const double* E, const double3* F,
                              const Sample* state, Sample* partial) {
    __shared__ typename Reduce::TempStorage scratch;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    Sample a{};
    if (i<n) {
        int step=state->step;
        double u=m.inv_mass[z[i]];
        double3 f=F[i], kick=scale(f,0.5*m.dt);
        double3 pi=step ? add(p[i],kick) : p[i];
        a.potential=E[i]; a.kinetic=0.5*u*dot(pi,pi); a.force=f;
        if (step<m.steps) {
            pi=add(pi,kick);
            double3 r=add(x[i],scale(sub(scale(pi,u),m.vcm),m.dt));
            x[i]=r;
            // Every pair's relative displacement is bounded by twice the max.
            double3 delta=sub(r,ref[i]);
            double d2=dot(delta,delta);
            a.flags=!isfinite(d2) ? 2 : d2>=m.limit2;
        }
        p[i]=pi;
    }
    Sample sum=Reduce(scratch).Reduce(a,Sum{});
    if (!threadIdx.x) partial[blockIdx.x]=sum;
}

static __global__ void collect(int count, const Sample* partial, Sample* state) {
    __shared__ typename Reduce::TempStorage scratch;
    Sample a{};
    for (int i=threadIdx.x; i<count; i+=threads) a=Sum{}(a,partial[i]);
    Sample sum=Reduce(scratch).Reduce(a,Sum{});
    if (!threadIdx.x) { sum.step=state->step+1; *state=sum; }
}

template<class P> auto reserve(P& p, int n, int cap, int) -> decltype(p.reserve(n,cap),void()) {
    p.reserve(n,cap);
}
template<class P> void reserve(P&,int,int,...) {} // Predictors without edge scratch.

struct Replay {
    cudaGraphExec_t exec=nullptr;
    ~Replay() { if (exec) cudaGraphExecDestroy(exec); }
    template<class F> void record(F& step) {
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
        if (exec) { check(cudaGraphExecDestroy(exec)); exec=nullptr; }
        check(cudaStreamBeginCapture(cudaStreamPerThread,cudaStreamCaptureModeThreadLocal));
        cudaGraph_t graph=nullptr;
        try { step(); }
        catch (...) {
            cudaStreamEndCapture(cudaStreamPerThread,&graph);
            if (graph) cudaGraphDestroy(graph);
            throw;
        }
        check(cudaStreamEndCapture(cudaStreamPerThread,&graph));
        auto result=cudaGraphInstantiate(&exec,graph,0);
        check(cudaGraphDestroy(graph));
        check(result);
#endif
    }
};

} // namespace relay_dynamics

// Predict overwrites E,F,W on the default stream and applies its own cutoff:
// the directed CSR contains the entire skin. Compile with --default-stream
// per-thread for graph replay. A predictor with dynamic scratch may implement
// reserve(n,edge_capacity); it runs outside capture, only when capacity grows.
template<class Predict>
void relay_md(Predict predict, const char* xyz, bool water, double cutoff, int repeat,
              int steps, double dt, double skin) {
    using namespace relay_dynamics;
    if (!xyz || repeat<1 || steps<1 || !(dt>0 && cutoff>0 && skin>=0) ||
        !std::isfinite(dt+cutoff+skin)) throw std::invalid_argument("Relay MD: invalid arguments");
    const double radius=cutoff+skin;
    System s=load(xyz,water,repeat,radius);
    const Box h=s.box;
    const int n=int(s.x.size()), nb=h.bins.x*h.bins.y*h.bins.z;
    const int grid=blocks(n), warps=1+(n-1)/(threads/32), size=std::max(n,nb)+1;
    // ASE units (CODATA 2014): p in sqrt(amu eV), x in Angstrom.
    constexpr double fs=0.09822694788464063, kb=8.617330337217213e-5;
    Motion m{dt*fs,0.25*skin*skin,{s.inv_mass[0],s.inv_mass[1],s.inv_mass[2]},s.com_velocity,steps};
    Buffer<int> z(n), row(n+1), starts(nb+1), cursor(size), dst, rev;
    Buffer<int3> cell(n);
    Buffer<unsigned long long> total(1);
    Buffer<double3> x(n), p(n), ref(n), F(n), dx, images(27);
    Buffer<SortedAtom> sorted(n);
    Buffer<double> E(n), W(9ull*n);
    Buffer<Sample> partial(grid), state(1);
    Buffer<unsigned char> image;
    double3 shifts[27];
    for (int i=0;i<27;++i) shifts[i]=h.cart(i%3-1,i/3%3-1,i/9-1);
    images.upload(shifts,27);
    x.upload(s.x.data(),n); p.upload(s.p.data(),n); z.upload(s.species.data(),n);
    check(cudaMemset(state.p,0,sizeof(Sample)));
    size_t bytes=0;
    check(cub::DeviceScan::ExclusiveSum(nullptr,bytes,cursor.p,cursor.p,size));
    Buffer<unsigned char> scratch(bytes);
    auto prefix = [&](int* data, int length) {
        size_t available=bytes;
        check(cub::DeviceScan::ExclusiveSum(scratch.p,available,data,data,length+1));
        check(cudaMemcpyAsync(cursor.p,data,length*sizeof(int),cudaMemcpyDeviceToDevice));
    };
    int capacity=0, edges=0, rebuilds=0;
    auto rebuild = [&]() {
        check(cudaMemsetAsync(starts.p,0,(nb+1)*sizeof(int)));
        bin_atoms<<<grid,threads>>>(n,h,x.p,ref.p,cell.p,starts.p);
        check(cudaGetLastError());
        prefix(starts.p,nb);
        scatter<<<grid,threads>>>(n,h,x.p,cell.p,cursor.p,sorted.p);
        check(cudaGetLastError());
        check(cudaMemsetAsync(row.p,0,(n+1)*sizeof(int)));
        check(cudaMemsetAsync(total.p,0,sizeof(*total.p)));
        pairs<false><<<warps,threads>>>(n,h,radius*radius,x.p,cell.p,starts.p,sorted.p,images.p,
                                        row.p,total.p,nullptr,nullptr,nullptr);
        check(cudaGetLastError());
        unsigned long long count;
        check(cudaMemcpy(&count,total.p,sizeof(count),cudaMemcpyDeviceToHost));
        if (count>INT_MAX) throw std::overflow_error("Relay MD: directed CSR exceeds int32");
        edges=int(count);
        bool grow=!capacity || edges>capacity;
        if (grow) {
            capacity=int(std::min<unsigned long long>(INT_MAX,count+count/8+1));
            dst.allocate(capacity); rev.allocate(capacity); dx.allocate(capacity); image.allocate(capacity);
            relay_dynamics::reserve(predict,n,capacity,0);
        }
        prefix(row.p,n);
        pairs<true><<<warps,threads>>>(n,h,radius*radius,x.p,cell.p,starts.p,sorted.p,images.p,
                                       cursor.p,total.p,dst.p,rev.p,image.p);
        check(cudaGetLastError());
        return grow;
    };
    auto evaluate = [&]() {
        geometry<<<warps,threads>>>(n,row.p,dst.p,image.p,images.p,x.p,dx.p);
        check(cudaGetLastError());
        predict(n,z.p,row.p,dst.p,rev.p,dx.p,E.p,F.p,W.p);
        check(cudaGetLastError());
    };
    auto advance = [&]() {
        verlet<<<grid,threads>>>(n,m,z.p,x.p,p.p,ref.p,E.p,F.p,state.p,partial.p);
        check(cudaGetLastError());
        collect<<<1,threads>>>(grid,partial.p,state.p);
        check(cudaGetLastError());
    };
    auto step = [&]() { evaluate(); advance(); };
    Replay replay;
    rebuild();
    evaluate();
    check(cudaStreamSynchronize(0));
    replay.record(step);
    Sample obs{};
    double initial=0, initial_t=0, drift=0, peak=0, max_force=0;
    const double to_kelvin=2.0/(3.0*n*kb);
    using Clock=std::chrono::steady_clock;
    const auto start=Clock::now();
    advance();
    for (int k=0;;++k) {
        check(cudaMemcpy(&obs,state.p,sizeof(obs),cudaMemcpyDeviceToHost));
        const double energy=obs.potential+obs.kinetic;
        const double net=std::sqrt(dot(obs.force,obs.force));
        if (!std::isfinite(energy) || !std::isfinite(net) || (obs.flags&2))
            throw std::runtime_error("Relay MD: nonfinite dynamics at step " + std::to_string(k));
        if (!k) { initial=energy; initial_t=obs.kinetic*to_kelvin; }
        drift=(energy-initial)*(1000.0/n);
        peak=std::max(peak,std::abs(drift)); max_force=std::max(max_force,net);
        if (k==steps) break;
        if (obs.flags&1) {
            ++rebuilds;
            if (rebuild()) replay.record(step);
        }
        if (replay.exec) check(cudaGraphLaunch(replay.exec,cudaStreamPerThread));
        else step();
    }
    double seconds=std::chrono::duration<double>(Clock::now()-start).count();
    std::printf("relay_md n=%d steps=%d dt_fs=%.8g skin_A=%.8g edges=%d rebuilds=%d graph=%d "
                "T0_K=%.8g T_K=%.8g drift_meV_atom=%+.9g max_abs_drift_meV_atom=%.9g "
                "net_force_eV_A=(%.8g,%.8g,%.8g) max_net_force_eV_A=%.8g wall_s=%.8g ns_atom_step=%.8g\n",
                n,steps,dt,skin,edges,rebuilds,int(replay.exec!=nullptr),initial_t,obs.kinetic*to_kelvin,
                drift,peak,obs.force.x,obs.force.y,obs.force.z,max_force,seconds,1e9*seconds/n/steps);
}
