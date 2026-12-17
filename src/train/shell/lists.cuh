#pragma once
// Included within relay_dynamics. No degree assumptions: each accepted pair
// reserves exactly the directed incidences it needs, in both directions for
// water. The outgoing slot owns the endpoint adjoint; index[] is its transpose.
struct ShellBuild {
    const int* species;
    int hub,oxygen;
    double local2,shell2;
    int *out,*in,*dst,*index;
    unsigned char* image;
    template<bool fill> __device__ void emit(int i,int j,int im,unsigned long long* count)const{
        if(species[i]!=hub||species[j]!=oxygen)return;
        int e=atomicAdd(out+i,1),p=atomicAdd(in+j,1);
        if constexpr(fill){dst[e]=j;index[p]=e;image[e]=im;}
        else atomicAdd(count+1,1ull);
    }
};
struct Child {
    int nh=0,capacity=0;
    Buffer<int> hubs,row,in,cursor,back,dst,index;
    Buffer<unsigned char> image;
    ShellBuild b{};
    Child(relay::Config c,const std::vector<int>& species,const int* sp,double skin){
        if(!c.mode)return;
        int n=int(species.size());std::vector<int> h;
        for(int i=0;i<n;i++)if(species[i]==c.hub())h.push_back(i);
        nh=int(h.size());if(nh){hubs.allocate(nh);hubs.upload(h.data(),nh);}
        row.allocate(n+1);in.allocate(n+1);cursor.allocate(n);back.allocate(n);
        b={sp,c.hub(),c.oxygen(),(c.R+skin)*(c.R+skin),(c.L+skin)*(c.L+skin),row.p,in.p,nullptr,nullptr,nullptr};
    }
    void reset(int n){
        if(!b.species)return;
        check(cudaMemsetAsync(row.p,0,(n+1)*sizeof(int)));check(cudaMemsetAsync(in.p,0,(n+1)*sizeof(int)));
        b.out=row.p;b.in=in.p;
    }
    template<class Prefix>bool allocate(int n,unsigned long long count,Prefix prefix){
        if(!b.species)return false;
        if(count>INT_MAX)throw std::overflow_error("shell CSR exceeds int32");
        bool grow=!capacity||count>capacity;
        if(grow){
            capacity=int(std::min<unsigned long long>(INT_MAX,count+count/8+1));
            dst.allocate(capacity);index.allocate(capacity);image.allocate(capacity);
            b.dst=dst.p;b.index=index.p;b.image=image.p;
        }
        prefix(row.p,n,cursor.p);prefix(in.p,n,back.p);b.out=cursor.p;b.in=back.p;
        return grow;
    }
    relay::ShellCSR view()const{return {nh,hubs.p,row.p,dst.p,in.p,index.p,nullptr,image.p};}
};
