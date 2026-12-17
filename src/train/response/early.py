"""Diagnostic-only first H lacking any O in the 1.28 Å covalent region."""
from trace import patch

patch('dynamics.cuh',
      ('const double* W,AtomLog* ring){','''const double* W,AtomLog* ring,const int* z,const int* off,const int* dst,
        const unsigned char* image,const double3* shifts,int* flag){'''),
      ('    int k=state->step;','''    int k=state->step;
    if(z[i]==1){
        bool seen=false;
        for(int e=off[i];e<off[i+1];e++)if(z[dst[e]]==0){
            auto d=add(sub(x[dst[e]],x[i]),shifts[image[e]]);
            if(dot(d,d)<1.28*1.28){seen=true;break;}
        }
        if(!seen)atomicExch(flag,1);
    }'''),
      ('    Buffer<AtomLog> ring((history+1)*n);','''    Buffer<AtomLog> ring((history+1)*n);
    Buffer<int> alert(1);check(cudaMemset(alert.p,0,sizeof(int)));'''),
      ('p.p,F.p,W.p,ring.p);','p.p,F.p,W.p,ring.p,z.p,row.p,dst.p,image.p,images.p,alert.p);'),
      ('        if(std::abs(drift)>.1||k==steps){','''        int issue;check(cudaMemcpy(&issue,alert.p,sizeof(int),cudaMemcpyDeviceToHost));
        if(issue||std::abs(drift)>.1||k==steps){'''))
