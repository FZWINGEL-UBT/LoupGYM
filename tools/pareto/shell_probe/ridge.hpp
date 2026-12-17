#pragma once
#include "features.hpp"
#include <numeric>
#include <utility>

// Use the workstation's LP64 OpenBLAS/LAPACK via the symbols in scipy.libs.
extern "C" {
void scipy_dsyrk_(const char*,const char*,const int*,const int*,const double*,const double*,const int*,const double*,double*,const int*);
void scipy_dsyevd_(const char*,const char*,const int*,double*,const int*,double*,double*,const int*,int*,const int*,int*);
}
namespace probe {
struct Matrix {
    int n,m;
    vector<double> a;
    Matrix(int rows,int cols):n(rows),m(cols),a(size_t(rows)*cols){}
    double& operator()(int i,int j){return a[i+j*n];}
    double operator()(int i,int j)const{return a[i+j*n];}
    void addGram(const Table& d,double weight){
        double one=1;
        scipy_dsyrk_("U","T",&n,&d.rows,&weight,d.data.data(),&d.rows,&one,a.data(),&n);
    }
    void mirror(){for(int j=0;j<n;++j)for(int i=0;i<j;++i)(*this)(j,i)=(*this)(i,j);}
};
// A column is either a raw feature or a contrast such as R²-Dn+B.
using Combo=vector<std::pair<int,double>>;
using Block=vector<Combo>;
inline Block slice(int first,int last){
    Block b;
    for(int i=first;i<last;i++)b.push_back({{i,1}});
    return b;
}
inline Block shell(const Layout& l,int range,const vector<int>& ids,int count=gates){
    Block b;
    for(int k=0;k<count;++k){
        int a=l.shell+range*bank+k*width;
        for(int j:ids){
            // Negative IDs select exactly the cross-sender terms. Dn is
            // not D: axes have variable length off the reference shell.
            if(j==-3) b.push_back({{a+3,1},{a+6,-1}});
            else if(j==-4)b.push_back({{a+4,1},{a+15,-1},{a+6,1}});
            else if(j==-7)b.push_back({{a+7,1},{a+15,-1}});
            else b.push_back({{a+j,1}});
        }
    }
    return b;
}
inline Block join(Block a,const Block& b){a.insert(a.end(),b.begin(),b.end());return a;}
inline double product(const Matrix& g,const Combo& a,const Combo& b){
    double x=0;
    for(auto [i,u]:a)for(auto [j,v]:b)x+=u*v*g(i,j);
    return x;
}
inline Block standardize(const Matrix& g,Block b){
    for(auto& c:b){
        double norm=std::sqrt(std::max(0.,product(g,c,c)));
        if(norm>0)for(auto& it:c)it.second/=norm;
    }
    return b;
}
inline Matrix cross(const Matrix& g,const Block& x,const Block& y){
    Matrix a(x.size(),y.size());
    for(int j=0;j<a.m;++j)for(int i=0;i<a.n;++i)a(i,j)=product(g,x[i],y[j]);
    return a;
}
// LAPACK eigenvectors permit a reproducible relative spectral cutoff on
// the training Gram only. No explicit inverse and no use of validation scales.
struct Factor {
    Matrix q;
    vector<double> eig;
    int rank=0;
    explicit Factor(Matrix a):q(std::move(a)),eig(q.n){
        int n=q.n,info,lw=2*n*n+6*n+1,li=5*n+3;
        vector<double> work(lw);vector<int> iw(li);
        scipy_dsyevd_("V","U",&n,q.a.data(),&n,eig.data(),work.data(),&lw,iw.data(),&li,&info);
        if(info!=0||!std::isfinite(eig.back())||eig.front() < -1e-7*eig.back())throw std::runtime_error("invalid training Gram");
        for(double v:eig)rank+=v>eig.back()*1.e-9;
    }
    Matrix solve(const Matrix& b,double ridge)const{
        int n=q.n;
        Matrix ans(n,b.m);
        for(int j=0;j<b.m;++j) for(int k=n-rank;k<n;++k){
            double dot=0;
            for(int i=0;i<n;++i)dot+=q(i,k)*b(i,j);
            dot/=eig[k]+ridge;
            for(int i=0;i<n;++i)ans(i,j)+=q(i,k)*dot;
        }
        return ans;
    }
};
struct Fit { Matrix coef; int rank; double independent; };
struct Conditional {
    const Matrix& gram;
    const Block targets,base;
    const Factor q;
    const Matrix bty,beta;
    Conditional(const Matrix& g,Block nuisance):gram(g),targets(slice(g.n-2,g.n)),
        base(standardize(g,std::move(nuisance))),q(cross(g,base,base)),
        bty(cross(g,base,targets)),beta(q.solve(bty,0.)){}
    Fit fit(Block columns,double ridge=3.e-4)const{
        auto x=standardize(gram,std::move(columns));
        int rank=0;
        double independent=0;
        auto base_coef=beta;
        Matrix w(gram.n-2,2);
        auto accumulate=[&](const Block& b,const Matrix& coeff){
            for(int k=0;k<2;++k)for(int j=0;j<coeff.n;++j)
                for(auto [i,v]:b[j])w(i,k)+=v*coeff(j,k);
        };
        if(!x.empty()){
            auto btx=cross(gram,base,x),proj=q.solve(btx,0.);
            auto xtx=cross(gram,x,x),xty=cross(gram,x,targets);
            // Weighted Frisch-Waugh-Lovell: Z=X-B(B^+X). Apply train-only
            // projection to held-out energies, forces and stresses via beta.
            for(int i=0;i<xtx.n;++i){
                for(int k=0;k<proj.n;++k){
                    for(int j=0;j<xtx.n;++j)xtx(i,j)-=proj(k,i)*btx(k,j);
                    for(int j=0;j<2;++j)xty(i,j)-=proj(k,i)*bty(k,j);
                }
                independent+=xtx(i,i);
            }
            independent/=xtx.n;
            Factor z(std::move(xtx));rank=z.rank;
            auto gamma=z.solve(xty,ridge);
            accumulate(x,gamma);
            for(int j=0;j<2;++j)for(int i=0;i<proj.n;++i)for(int k=0;k<proj.m;++k)
                base_coef(i,j)-=proj(i,k)*gamma(k,j);
        }
        accumulate(base,base_coef);
        return {std::move(w),rank,independent};
    }
};
} // namespace probe
