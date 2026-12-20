// Pascal / GP104, compiled by NVRTC. No CUDA SDK headers required.
#define K extern "C" __global__ void
#define D __device__ __forceinline__
typedef unsigned char byte;
typedef unsigned short halfbits;
typedef unsigned int uint32;
#define T ((int)threadIdx.x)
#define Y ((int)blockIdx.y)
#define STATE 2207
#define B ((int)blockIdx.x)
#define W (T&31)
#define FULL 0xffffffffu
D float fp(halfbits h){float f;asm("cvt.f32.f16 %0,%1;":"=f"(f):"h"(h));return f;}
D halfbits hf(float x){halfbits h;asm("cvt.rn.f16.f32 %0,%1;":"=h"(h):"f"(x));return h;}
D int dot(int a,int b,int c){asm("dp4a.s32.s32 %0,%1,%2,%0;":"+r"(c):"r"(a),"r"(b));return c;}
D float sum(float x){
 #pragma unroll
 for(int i=16;i;i/=2)x+=__shfl_xor_sync(FULL,x,i);
 return x;
}
D float mx(float x){
 #pragma unroll
 for(int i=16;i;i/=2)x=fmaxf(x,__shfl_xor_sync(FULL,x,i));
 return x;
}
D float reduce(float v){
 __shared__ float a[32];
 v=sum(v);if(!W)a[T/32]=v;
 __syncthreads();
 float out=sum(W<blockDim.x/32?a[W]:0);
 __syncthreads();return out;
}
D float gelu(float v){return v/(1.f+__expf(-1.59576912f*v*(1.f+.044715f*v*v)));}

// Unswizzle GGUF once. Each lane reads an aligned 16-byte vector in the hot path.
D int q6(const byte* b,int i){
 int part=i>>7,j=(i>>5)&3,l=i&31;
 int lo=(b[part*64+(j&1)*32+l]>>(4*(j>>1)))&15;
 int hi=(b[128+part*32+l]>>(2*j))&3;
 return (lo+16*hi)-32;
}
D float s6(const byte* b,int i){return fp(*(const halfbits*)(b+208))*((const signed char*)b)[192+(i>>4)];}
// 16 signed six-bit values: eight low-nibble pairs and four high-bit planes.
K pack6(const byte* input,byte* dest,int off,int n){
 const byte* b=input+B*210;
 if(T>=16)return;
 int i=T*16,p=(off+B*256+i)/16;
 #pragma unroll
 for(int j=0;j<8;j++)dest[p*8+j]=((q6(b,i+j)+32)&15)|((q6(b,i+j+8)+32)<<4);
 #pragma unroll
 for(int j=0;j<4;j++){
 int h=0;
 #pragma unroll
 for(int l=0;l<4;l++)h|=((q6(b,i+j+4*l)+32)>>4)<<(2*l);
 dest[n/2+p*4+j]=h;
 }
 ((halfbits*)(dest+3*n/4))[p]=hf(s6(b,i));
}
D int signed6(int lo,int hi){
 return (((lo&0x0f0f0f0f)|(hi&0x30303030))+0x60606060u)^0x80808080u;
}
D int4 unpack6(const byte* w,int p,int n){
 uint2 a=((const uint2*)w)[p];unsigned h=((const unsigned*)(w+n/2))[p];
 return make_int4(signed6(a.x,h<<4),signed6(a.y,h<<2),signed6(a.x>>4,h),signed6(a.y>>4,h>>2));
}
K pack4(const byte* input,byte* dest,int off,int n){
 const byte* b=input+B*144;int g=T/8,j=(T%8)*2;
 int pos=(off+B*256)/32+g;
 const byte* q=b+16+32*(g/2);
 #pragma unroll
 for(int l=0;l<2;l++){
 int k=j+l,shift=4*(g%2);
 dest[pos*16+k]=((q[k]>>shift)&15)|((q[k+16]>>shift)<<4);
 }
 if(!j){
 const byte* a=b+4;
 int sc=g<4?a[g]&63:(a[g+4]&15)|((a[g-4]>>6)<<4);
 int mn=g<4?a[g+4]&63:(a[g+4]>>4)|((a[g]>>6)<<4);
 ((ushort2*)(dest+n/2))[pos]=make_ushort2(hf(fp(*(const halfbits*)b)*sc),hf(-fp(*(const halfbits*)(b+2))*mn));
 }
}

K embed(const int* state,const byte* w,float* x){
 x+=Y*2560;state+=Y*STATE;
 int i=B*256+T;int p=state[0]*2560+i;
 int4 a=unpack6(w,p/16,262144*2560);
 x[i]=((signed char*)&a)[p%16]*fp(((const halfbits*)(w+3*(262144*2560)/4))[p/16])*50.59644256f;
}
K project(const halfbits* w,const float* x,float* out){
 x+=Y*2560;out+=Y*10752;
 int r=B*8+T/32;float s=0;
 #pragma unroll 4
 for(int i=W;i<2560;i+=32)s+=__uint_as_float((unsigned)w[r*2560+i]<<16)*x[i];
 s=sum(s);if(!W)out[r]=s*(1.f/50.59644256f);
}
K ple_norm(const int* state,const float* weight,float* p){
 state+=Y*STATE;p+=Y*10752;
 float v=p[B*256+T];float inv=rsqrtf(reduce(v*v)/256.f+1e-6f);
 const byte* b=(const byte*)(state+2)+B*210;
 p[B*256+T]=(v*inv*weight[T]+16.f*s6(b,T)*q6(b,T))*.7071067812f;
}

// Quantize the input once per projection group. Also keep its sum for the Q4_K bias.
K quant(const float* x, int* q,int n,const float* gate){
 int i=B*256+T;q+=Y*4096;
 float v=x[i+Y*n];if(gate)v=gelu(v)*gate[i+Y*(n==256?10752:n)];
 float d=mx(fabsf(v))*(1.f/127.f);
 int u=d>0?__float2int_rn(v/d):0;
 ((signed char*)q)[i]=u;
 float s=sum(v);if(!W)((float2*)((byte*)q+n))[i/32]=make_float2(d,s);
}
D int dp4(int4 a,int4 b,int s){
 s=dot(a.x,b.x,s);s=dot(a.y,b.y,s);s=dot(a.z,b.z,s);return dot(a.w,b.w,s);
}

// Force the same rounding in scalar decode and four-token verification.
// Unconstrained FMA contraction otherwise depends on register scheduling.
D float q4_term(float scale,float bias,float2 d,int t){
 return __fmaf_rn(__fmul_rn(scale,d.x),(float)t,__fmul_rn(bias,d.y));
}
template<int N,int L,int R,int U>
D void mv4(const byte* __restrict__ w,const int4* __restrict__ x,float* out,int rows){
 int lane=T%L,r=(B*blockDim.x+T)/L*R;
 const int4* weights=(const int4*)w;
 const ushort2* scales=(const ushort2*)(w+rows*N/2);
 const float2* dx=(const float2*)(x+N/16);
 float acc[R]={};
 #pragma unroll U
 for(int i=lane;i<N/32;i+=L){
 float2 d=dx[i]; int4 u=x[2*i],v=x[2*i+1];
 #pragma unroll
 for(int j=0;j<R;j++){
 int p=(r+j)*(N/32)+i;
 int4 a=weights[p];
 float ds,ms;
 {
 ushort2 h=scales[p];
 ds=fp(h.x);ms=fp(h.y);
 }
 const int m=0x0f0f0f0f;
 int4 lo=make_int4(a.x&m,a.y&m,a.z&m,a.w&m);
 int4 hi=make_int4((a.x>>4)&m,(a.y>>4)&m,(a.z>>4)&m,(a.w>>4)&m);
 int t=dp4(lo,u,0);t=dp4(hi,v,t);
 acc[j]+=q4_term(ds,ms,d,t);
 }
 }
 #pragma unroll
 for(int j=0;j<R;j++){
 #pragma unroll
 for(int i=L/2;i;i/=2)acc[j]+=__shfl_down_sync(FULL,acc[j],i,L);
 if(!lane)out[r+j]=acc[j];}
}
template<int N>
D void mv6(const byte* __restrict__ w,const int4* __restrict__ x,float* out,int rows){
 int r=(B*blockDim.x+T)/16;
 const halfbits* scales=(const halfbits*)(w+3*(rows*N)/4);
 const float2* dx=(const float2*)(x+N/16);
 float acc=0;
 #pragma unroll 5
 for(int i=W%16;i<N/16;i+=16){
 int p=r*(N/16)+i;
 acc+=dp4(unpack6(w,p,rows*N),x[i],0)*fp(scales[p])*dx[i/2].x;
 }
 
 #pragma unroll
 for(int i=8;i;i/=2)acc+=__shfl_down_sync(FULL,acc,i,16);
 if(!(W%16))out[r]=acc;
}
#define M4(N,L) K m4_##N(const byte* w,const int4* x,float* out,int rows){mv4<N,L,(N==256?1:2),5>(w,x,out,rows);}
#define M6(N) K m6_##N(const byte* w,const int4* x,float* out,int rows){mv6<N>(w,x,out,rows);}
M4(256,8)
M4(2048,8)
M4(2560,8)
M4(4096,16)
M4(10240,16)
M6(2560)
M6(10240)

// Four verification or eight prompt tokens share each weight load.
template<int N,int L,int Count=8>
D void mm4(const byte* __restrict__ w,const int4* __restrict__ x,float* out,int rows){
 int lane=T%L,r=(B*blockDim.x+T)/L*2;
 const int4* weights=(const int4*)w;
 const ushort2* scales=(const ushort2*)(w+rows*N/2);
 const float2* dx=(const float2*)(x+N/16);
 float acc[Count]={},other[Count]={};
 #pragma unroll 1
 for(int i=lane;i<N/32;i+=L){
 int p=r*(N/32)+i;
 int4 a=weights[p];ushort2 h=scales[p];
 const int m=0x0f0f0f0f;
 int4 lo=make_int4(a.x&m,a.y&m,a.z&m,a.w&m);
 int4 hi=make_int4((a.x>>4)&m,(a.y>>4)&m,(a.z>>4)&m,(a.w>>4)&m);
 int4 b=weights[p+N/32];ushort2 bh=scales[p+N/32];
 int4 blo=make_int4(b.x&m,b.y&m,b.z&m,b.w&m);
 int4 bhi=make_int4((b.x>>4)&m,(b.y>>4)&m,(b.z>>4)&m,(b.w>>4)&m);
 #pragma unroll
 for(int j=0;j<Count;j++){
 const int4* input=x+1024*j;
 float2 d=dx[i+j*2048];
 int t=dp4(lo,input[i*2],0);t=dp4(hi,input[i*2+1],t);
 acc[j]+=q4_term(fp(h.x),fp(h.y),d,t);
 int u=dp4(blo,input[i*2],0);u=dp4(bhi,input[i*2+1],u);
 other[j]+=q4_term(fp(bh.x),fp(bh.y),d,u);
 }
 }
 #pragma unroll
 for(int j=0;j<Count;j++){
 #pragma unroll
 for(int i=L/2;i;i/=2)acc[j]+=__shfl_down_sync(FULL,acc[j],i,L);
 #pragma unroll
 for(int i=L/2;i;i/=2)other[j]+=__shfl_down_sync(FULL,other[j],i,L);
 if(!lane){out[r+j*rows]=acc[j];out[r+1+j*rows]=other[j];}
 }
}
template<int N,int L=8,int Count=8>
D void mm6(const byte* __restrict__ w,const int4* __restrict__ x,float* out,int rows){
 int r=(B*blockDim.x+T)/L*2;
 const halfbits* scales=(const halfbits*)(w+3*(rows*N)/4);
 const float2* dx=(const float2*)(x+N/16);
 float acc[Count]={},other[Count]={};
 #pragma unroll 1
 for(int i=W%L;i<N/16;i+=L){
 int p=r*(N/16)+i;
 int4 a=unpack6(w,p,rows*N);
 float scale=fp(scales[p]);int4 b=unpack6(w,p+N/16,rows*N);float bs=fp(scales[p+N/16]);
 #pragma unroll
 for(int j=0;j<Count;j++){acc[j]+=dp4(a,x[i+j*1024],0)*scale*dx[i/2+j*2048].x;other[j]+=dp4(b,x[i+j*1024],0)*bs*dx[i/2+j*2048].x;}
 }
 #pragma unroll
 for(int j=0;j<Count;j++){
 float v=acc[j];
 #pragma unroll
 for(int i=L/2;i;i/=2)v+=__shfl_down_sync(FULL,v,i,L);
 float u=other[j];
 #pragma unroll
 for(int i=L/2;i;i/=2)u+=__shfl_down_sync(FULL,u,i,L);
 if(!(W%L)){out[r+j*rows]=v;out[r+1+j*rows]=u;}
 }
}
#define B4(N,L) K b4_##N(const byte* w,const int4* x,float* out,int rows){mm4<N,L>(w,x,out,rows);}
#define B6(N) K b6_##N(const byte* w,const int4* x,float* out,int rows){mm6<N>(w,x,out,rows);}
B4(256,8)
B4(2048,8)
B4(2560,8)
B4(4096,8)
B4(10240,8)
B6(2560)
B6(10240)
#define V4(N,L) K v4_##N(const byte* w,const int4* x,float* out,int rows){mm4<N,L,4>(w,x,out,rows);}
#define V6(N) K v6_##N(const byte* w,const int4* x,float* out,int rows){mm6<N,16,4>(w,x,out,rows);}
V4(256,8)
V4(2048,8)
V4(2560,8)
V4(4096,16)
V4(10240,16)
V6(2560)
V6(10240)

K rms(const float* src,const float* w,float* out,const float* residual,const float* scale){
 src+=Y*2560;out+=Y*2560;if(residual)residual+=Y*2560;
 float v[10],s=0;
 #pragma unroll
 for(int i=0;i<10;i++){float x=src[T+i*256];v[i]=x;s+=x*x;}
 float inv=rsqrtf(reduce(s)/2560.f+1e-6f);
 #pragma unroll
 for(int i=0;i<10;i++){
 int p=T+256*i;
 float a=v[i]*inv*w[p];
 if(residual)a+=residual[p];if(scale)a*=*scale;out[p]=a;
 }
}

// Q/K use split-half rotary pairs. V has unweighted RMS normalization.
K heads(const int* state,float* q,const float* qw,const float* k,const float* kw,const float* v,halfbits* cache,const float* factors,int capacity){
 int stride=blockDim.x*2;
 q+=Y*stride*8;k+=Y*stride*2;v+=Y*stride*2;state+=Y*STATE;
 int n=2*blockDim.x,h=B<8?B:(B&1),pos=state[1];
 const float* in=(B<8?q:B<10?k:v)+h*n;
 float a=in[T],b=in[T+n/2];
 float inv=rsqrtf(reduce(a*a+b*b)/n+1e-6f);
 a*=inv;b*=inv;
 if(B<10){
 const float* w=B<8?qw:kw;
 a*=w[T];b*=w[T+n/2];
 float theta=pos*__powf(n==256?10000.f:1e6f,-2.f*T/n);
 if(n==512)theta/=factors[T];
 float sn,cs;__sincosf(theta,&sn,&cs);
 float r=a*cs-b*sn;b=a*sn+b*cs;a=r;
 }
 if(B<8){q[h*n+T]=a;q[h*n+T+n/2]=b;}
 else{
 int j=((pos%capacity)*4+B-8)*n;
 cache[j+T]=hf(a);cache[j+T+n/2]=hf(b);
 }
}

// Split each head across 64-token tiles, then merge partial softmax numerators.
template<int N>
D void attend(const int* state,const float* q,const halfbits* cache,float* tmp,int cap){
 int h=Y%8;state+=(Y/8)*STATE;q+=(Y/8)*8*N;
 int end=state[1]+1,base=B*64;
 int first=N==256?max(0,end-512):0;
 base+=first;
 if(base>=end)return;
 int len=min(64,end-base);
 __shared__ float scores[64];
 float x[N/32];
 #pragma unroll
 for(int i=0;i<N/32;i++)x[i]=q[h*N+i*32+W];
 for(int j=T/32;j<64;j+=4){
 float s=-1e30f;
 if(j<len){
 int p=(N==256?(base+j)%576:base+j)*4*N+(h/4)*N;
 s=0;
 #pragma unroll
 for(int i=0;i<N/32;i++)s+=x[i]*fp(cache[p+i*32+W]);
 s=sum(s);
 }
 if(!W)scores[j]=s;
 }
 __syncthreads();
 float peak=mx(fmaxf(scores[W],scores[W+32]));
 __syncthreads();
 if(T<64)scores[T]=__expf(scores[T]-peak);
 __syncthreads();
 float z=sum(scores[W]+scores[W+32]);
 float acc[N/128]={};
 for(int j=0;j<len;j++){
 int p=(N==256?(base+j)%576:base+j)*4*N+(h/4+2)*N;
 #pragma unroll
 for(int i=0;i<N/128;i++)acc[i]+=scores[j]*fp(cache[p+T+i*128]);
 }
 float* a=tmp+(Y*gridDim.x+B)*(N+2);
 if(!T){a[N]=peak;a[N+1]=z;}
 #pragma unroll
 for(int i=0;i<N/128;i++)a[T+i*128]=acc[i];
}
K local_attn(const int* s,const float* q,const halfbits* c,float* tmp,int cap){attend<256>(s,q,c,tmp,cap);}
K global_attn(const int* s,const float* q,const halfbits* c,float* tmp,int cap){attend<512>(s,q,c,tmp,cap);}
K combine(const int* state,const float* tmp,float* out,int tiles){
 state+=Y*STATE;out+=Y*8*blockDim.x;
 int n=blockDim.x,nt=min(tiles,state[1]/64+1);
 if(n==256 && tiles==9)nt=min(9,(state[1]-Y%8+7)/64+1);
 const float* a=tmp+(Y*8+B)*tiles*(n+2);
 float peak=-1e30f;
 for(int i=0;i<nt;i++)peak=fmaxf(peak,a[i*(n+2)+n]);
 float v=0,z=0;
 for(int i=0;i<nt;i++){
 float w=__expf(a[n]-peak);
 v+=w*a[T];z+=w*a[n+1];a+=n+2;
 }
 out[B*n+T]=v/z;
}

// Greedy ordering is invariant under Gemma's monotone final softcap.
K best(const float* x,float2* y,int n){
 x+=Y*n;y+=Y*32;
 __shared__ float2 buf[8];
 float v=-1e30f;int id=0;
 for(int i=B*256+T;i<n;i+=gridDim.x*256)if(x[i]>v){v=x[i];id=i;}
 float top=mx(v);int lane=__ffs(__ballot_sync(FULL,v==top))-1;
 int win=__shfl_sync(FULL,id,lane);
 if(!W)buf[T/32]=make_float2(top,win);
 __syncthreads();
 if(!T){float2 b=buf[0];for(int i=1;i<8;i++)if(buf[i].x>b.x)b=buf[i];y[B]=b;}
}
K finish(const float2* a,int* id){
 a+=Y*32;id+=Y;
 float v=a[T].x;float top=mx(v);
 int lane=__ffs(__ballot_sync(FULL,v==top))-1;if(W==lane)*id=(int)a[T].y;
}

// A CTA consumes one 64 x 64 output tile in 128-column slices.
// The pitch avoids bank conflicts when loading four adjacent 32-weight groups.
template<int Bits>
__device__ void tilewide(const byte* __restrict__ w,const int* __restrict__ x,float* out,int rows,int n) {
 constexpr int R=8,C=4,M=64,A=64,G=4, NT=M*A/(R*C);
 __shared__ int weights[G][8*M+32/G], acts[G][8*A+32/G];
 __shared__ float2 ws[G][M+16/G], xs[G][A+16/G];
 const int row=T%(M/R), col=T/(M/R);
 float acc[C][R]={};
 for(int k=0;k<n/32;k+=G){
  __syncthreads();
  #pragma unroll
  for(int a=T;a<M*G;a+=NT){
   int r=a/G,g=a%G,i=k+g;
   int p=(B*M+r)*(n/32)+i;
   int4 l,h;
   if(Bits==4){
    int4 b=((const int4*)w)[p];
    const int m=0x0f0f0f0f;
    l=make_int4(b.x&m,b.y&m,b.z&m,b.w&m);
    h=make_int4((b.x>>4)&m,(b.y>>4)&m,(b.z>>4)&m,(b.w>>4)&m);
    ushort2 d=((const ushort2*)(w+rows*n/2))[p];
    ws[g][r]=make_float2(fp(d.x),fp(d.y));
   }else{
    l=unpack6(w,p*2,rows*n);h=unpack6(w,p*2+1,rows*n);
    ushort2 d=((const ushort2*)(w+3*(rows*n)/4))[p];
    ws[g][r]=make_float2(fp(d.x),fp(d.y));
   }

   weights[g][(0)*M+r]=l.x;weights[g][(1)*M+r]=l.y;weights[g][(2)*M+r]=l.z;weights[g][(3)*M+r]=l.w;
   weights[g][(4)*M+r]=h.x;weights[g][(5)*M+r]=h.y;weights[g][(6)*M+r]=h.z;weights[g][(7)*M+r]=h.w;
  }
  #pragma unroll
  for(int a=T;a<A*G;a+=NT){
   int r=a/G,g=a%G,i=k+g;
   const int* t=x+(Y*A+r)*4096;
   int4 u=((const int4*)t)[i*2], v=((const int4*)t)[i*2+1];
   xs[g][r]=((const float2*)(t+n/4))[i];
   acts[g][(0)*A+r]=u.x;acts[g][(1)*A+r]=u.y;acts[g][(2)*A+r]=u.z;acts[g][(3)*A+r]=u.w;
   acts[g][(4)*A+r]=v.x;acts[g][(5)*A+r]=v.y;acts[g][(6)*A+r]=v.z;acts[g][(7)*A+r]=v.w;
  }
  __syncthreads();
  #pragma unroll 1
  for(int g=0;g<G;g++){
   #pragma unroll
   for(int part=0;part<(Bits==4?1:2);part++){
    int d[C][R]={};
    #pragma unroll
    for(int l=0;l<(Bits==4?8:4);l++){
     #pragma unroll
     for(int j=0;j<C;j++){
      int b=acts[g][(part*4+l)*A+col+j*(A/C)];
      #pragma unroll
      for(int i=0;i<R;i++)d[j][i]=dot(weights[g][(part*4+l)*M+row+i*(M/R)],b,d[j][i]);
     }
    }
    #pragma unroll
    for(int j=0;j<C;j++){
     float2 b=xs[g][col+j*(A/C)];
     #pragma unroll
     for(int i=0;i<R;i++){
      float2 a=ws[g][row+i*(M/R)];
      if(Bits==4)acc[j][i]+=a.x*b.x*d[j][i]+a.y*b.y;
      else acc[j][i]+=(part?a.y:a.x)*b.x*d[j][i];
     }
    }
   }
  }
 }
 #pragma unroll
 for(int j=0;j<C;j++){
  #pragma unroll
  for(int i=0;i<R;i++)out[(Y*A+col+j*(A/C))*rows+B*M+row+i*(M/R)]=acc[j][i];
 }
}
K tile4_84(const byte* w,const int* x,float* out,int rows,int n){tilewide<4>(w,x,out,rows,n);}
K tile6_84(const byte* w,const int* x,float* out,int rows,int n){tilewide<6>(w,x,out,rows,n);}

// Reuse the BF16 model projection for a complete prompt tile.
K project64(const halfbits* w,const float* x,float* out){
 __shared__ float a[64][33],b[64][33];
 float v[4][4]={};
 for(int k=0;k<2560;k+=32){
  __syncthreads();
  #pragma unroll
  for(int i=T/32;i<64;i+=8){
   a[i][W]=__uint_as_float((unsigned)w[(B*64+i)*2560+k+W]<<16);
   b[i][W]=x[i*2560+k+W];
  }
  __syncthreads();
  #pragma unroll
  for(int l=0;l<32;l++){
   #pragma unroll
   for(int j=0;j<4;j++){
    #pragma unroll
    for(int i=0;i<4;i++)v[j][i]+=a[T%16+i*16][l]*b[T/16+j*16][l];
   }
  }
 }
 #pragma unroll
 for(int j=0;j<4;j++){
  #pragma unroll
  for(int i=0;i<4;i++)out[(T/16+j*16)*10752+B*64+T%16+i*16]=v[j][i]*(1.f/50.59644256f);
 }
}

// Each CTA shares a tile of 64 keys among 8 positions x 4 GQA heads.
// Only partial softmax statistics and weighted values go to device memory.
template<int N>
D void attention8(const int* state,const float* q,const halfbits* cache,float* tmp){
 const int h=Y%2, tok=Y/2*8;
 const int start=state[STATE*tok+1], end=start+8;
 const int base=(N==256?max(0,start-511):0)+B*64;
 if(base>=end)return;
 __shared__ float key[64][33],query[32][33],scores[32][65];
 float z[2][4]={};
 int keyrow=base+T/32;
 #pragma unroll 1
 for(int k=0;k<N;k+=32){
  __syncthreads();
  #pragma unroll
  for(int j=0;j<8;j++){
   int p=keyrow+j*8;
   int slot=N==256?p%576:p;
   key[T/32+j*8][W]=p<end?fp(cache[(slot*4+h)*N+k+W]):0;
  }
  #pragma unroll
  for(int j=T/32;j<32;j+=8)query[j][W]=q[((tok+j/4)*8+h*4+j%4)*N+k+W];
  __syncthreads();
  #pragma unroll
  for(int l=0;l<32;l++){
   #pragma unroll
   for(int i=0;i<2;i++){
    #pragma unroll
    for(int j=0;j<4;j++)z[i][j]+=query[T/16+16*i][l]*key[T%16+16*j][l];
   }
  }
 }
 #pragma unroll
 for(int i=0;i<2;i++){
  int r=T/16+i*16, pos=start+r/4;
  #pragma unroll
  for(int j=0;j<4;j++){
   int c=T%16+j*16;
   bool visible=base+c<=pos && (N==512 || base+c>pos-512);
   scores[r][c]=visible?z[i][j]:-1e30f;
  }
 }
 __syncthreads();
 #pragma unroll
 for(int i=T/32;i<32;i+=8){
  int o=(tok+i/4)*8+h*4+i%4;
  float* part=tmp+(o*gridDim.x+B)*(N+2);
  float a=scores[i][W],b=scores[i][W+32];
  float peak=mx(fmaxf(a,b));
  a=a>-1e29f?__expf(a-peak):0;b=b>-1e29f?__expf(b-peak):0;
  float d=sum(a+b);scores[i][W]=a;scores[i][W+32]=b;
  if(!W){part[N]=peak;part[N+1]=d;}
 }
 __syncthreads();
 // Split the embedding dimension in two. Each warp reuses a value across eight queries.
 constexpr int V=N/64;
 int group=T/64, col=(T/32%2)*(N/2)+W;
 float v[8][V]={};
 #pragma unroll 2
 for(int j=0;j<min(64,end-base);j++){
  int slot=N==256?(base+j)%576:base+j;
  int p=(slot*4+h+2)*N+col;
  #pragma unroll
  for(int m=0;m<V;m++){
   float b=fp(cache[p+32*m]);
   #pragma unroll
   for(int i=0;i<8;i++)v[i][m]+=b*scores[group*8+i][j];
  }
 }
 #pragma unroll
 for(int i=0;i<8;i++){
  int r=group*8+i;
  int o=(tok+r/4)*8+h*4+r%4;
  float* part=tmp+(o*gridDim.x+B)*(N+2);
  #pragma unroll
  for(int m=0;m<V;m++)part[col+32*m]=v[i][m];
 }
}
K local8(const int* s,const float* q,const halfbits* c,float* tmp){attention8<256>(s,q,c,tmp);}
K global8(const int* s,const float* q,const halfbits* c,float* tmp){attention8<512>(s,q,c,tmp);}

// At long contexts use a single K/V stream per group of four query heads.
K decode_global(const int* s,const float* q,const halfbits* cache,float* tmp,int cap){
 constexpr int N=512;
 s+=(Y/2)*STATE;q+=(Y/2)*8*N;
 int end=s[1]+1,base=B*64;
 if(base>=end)return;
 int len=min(64,end-base);
 __shared__ float logits[4][64];
 float x[4][16];
 #pragma unroll
 for(int h=0;h<4;h++){
  #pragma unroll
  for(int m=0;m<16;m++)x[h][m]=q[(Y%2*4+h)*N+m*32+W];
 }
 #pragma unroll 1
 for(int j=T/32;j<64;j+=8){
  float scores[4]={};
  if(j<len){
   int p=((base+j)*4+Y%2)*N;
   #pragma unroll
   for(int m=0;m<16;m++){
    float k=fp(cache[p+m*32+W]);
    #pragma unroll
    for(int h=0;h<4;h++)scores[h]+=x[h][m]*k;
   }
  }
  #pragma unroll
  for(int h=0;h<4;h++){
   float v=sum(scores[h]);
   if(!W)logits[h][j]=j<len?v:-1e30f;
  }
 }
 __syncthreads();
 if(T<128){
  int h=T/32;
  float a=logits[h][W],b=logits[h][W+32],peak=mx(fmaxf(a,b));
  a=__expf(a-peak);b=__expf(b-peak);
  logits[h][W]=a;logits[h][W+32]=b;
  float z=sum(a+b);
  float* part=tmp+((Y*4+h)*gridDim.x+B)*(N+2);
  if(!W){part[N]=peak;part[N+1]=z;}
 }
 __syncthreads();
 float acc[4][2]={};
 #pragma unroll 4
 for(int j=0;j<len;j++){
  int p=((base+j)*4+2+Y%2)*N+T;
  float a=fp(cache[p]),b=fp(cache[p+256]);
  #pragma unroll
  for(int h=0;h<4;h++){acc[h][0]+=logits[h][j]*a;acc[h][1]+=logits[h][j]*b;}
 }
 #pragma unroll
 for(int h=0;h<4;h++){
  float* part=tmp+((Y*4+h)*gridDim.x+B)*(N+2);
  part[T]=acc[h][0];part[T+256]=acc[h][1];
 }
}

// RMSNorm directly feeds the packed projection input. One warp owns each group of 32.
K rms_quant(const float* src,const float* w,float* residual,int* q){
 src+=Y*2560;q+=Y*4096;if(residual)residual+=Y*2560;
 float v[10],s=0;
 #pragma unroll
 for(int i=0;i<10;i++){float x=src[T+i*256];v[i]=x;s+=x*x;}
 float inv=rsqrtf(reduce(s)/2560.f+1e-6f);
 #pragma unroll
 for(int i=0;i<10;i++){
  int p=T+256*i;
  float a=v[i]*inv*w[p];
  if(residual){a+=residual[p];residual[p]=a;}
  float d=mx(fabsf(a))*(1.f/127.f);
  int u=d>0?__float2int_rn(a/d):0;
  ((signed char*)q)[p]=u;
  float z=sum(a);if(!W)((float2*)(q+640))[p/32]=make_float2(d,z);
 }
}

