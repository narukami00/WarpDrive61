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
 // Keep the expanded scales for tiled prefill. Single-token generation
 // streams the original 16 signed coefficients and FP16 base per block.
 byte* compact=dest+(n/8)*7;
 compact[p]=b[192+T];
 if(!T)((halfbits*)(compact+n/16))[p/16]=*(const halfbits*)(b+208);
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
 // Lossless decode representation: unpacked 6-bit coefficients plus
 // the original pair of FP16 bases, shared across eight weight groups.
 byte* compact=dest+(n/8)*5;
 ((uchar2*)compact)[pos]=make_uchar2(sc,mn);
 if(!g)((ushort2*)(compact+n/16))[pos/8]=make_ushort2(*(const halfbits*)b,hf(-fp(*(const halfbits*)(b+2))));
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
 const ushort2* scales=(const ushort2*)(w+(rows*N/8)*5);
 const float2* dx=(const float2*)(x+N/16);
 float acc[R]={};
 #pragma unroll U
 for(int i=lane;i<N/32;i+=L){
 float2 d=dx[i]; int4 u=x[2*i],v=x[2*i+1];
 #pragma unroll
 for(int j=0;j<R;j++){
 int p=(r+j)*(N/32)+i;
 int4 a=weights[p];
 // Round back to the same half as pack4 before multiplying the activation.
 uchar2 c=((const uchar2*)scales)[p];
 ushort2 h=scales[rows*N/64+p/8];
 float ds=fp(hf(fp(h.x)*c.x)),ms=fp(hf(fp(h.y)*c.y));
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
D float compact6(const halfbits* scales,int p,int n){
 return fp(hf(fp(scales[n/32+p/16])*((const signed char*)scales)[p]));
}
template<int N,int R,int U>
D void mv6(const byte* __restrict__ w,const int4* __restrict__ x,float* out,int rows){
 int r=(B*blockDim.x+T)/16*R;
 const halfbits* scales=(const halfbits*)(w+(rows*N/8)*7);
 const float2* dx=(const float2*)(x+N/16);
 float acc[R]={};
 #pragma unroll U
 for(int i=W%16;i<N/16;i+=16){
 int4 a=x[i];float b=dx[i/2].x;
 #pragma unroll
 for(int j=0;j<R;j++){
 int p=(r+j)*(N/16)+i;
 float scale=compact6(scales,p,rows*N);
 acc[j]+=dp4(unpack6(w,p,rows*N),a,0)*scale*b;
 }
 }
 #pragma unroll
 for(int j=0;j<R;j++){
 #pragma unroll
 for(int i=8;i;i/=2)acc[j]+=__shfl_down_sync(FULL,acc[j],i,16);
 if(!(W%16))out[r+j]=acc[j];
 }
}
#define M4(N,L) K m4_##N(const byte* w,const int4* x,float* out,int rows){mv4<N,L,(N==256?1:2),5>(w,x,out,rows);}
#define M6(N) K m6_##N(const byte* w,const int4* x,float* out,int rows){mv6<N,(N==2560?2:1),5>(w,x,out,rows);}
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
K heads(const int* state,float* q,const float* qw,const float* k,const float* kw,const float* v,halfbits* cache,const float* factors,int capacity,halfbits* transposed){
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
 if(transposed && B<10){
  int at=(((pos/64)*2+B-8)*512+T)*64+pos%64;
  transposed[at]=hf(a);transposed[at+256*64]=hf(b);
 }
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
 int p=(N==256?(base+j)%768:base+j)*4*N+(h/4)*N;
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
 int p=(N==256?(base+j)%768:base+j)*4*N+(h/4+2)*N;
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

// 64x64 prompt tiles, adjacent components kept in the same lane for vector shared loads.
template<int Bits,int R,int C,int G>
__device__ void vecmul(const byte* __restrict__ w,const int* __restrict__ x,float* out,int rows,int n) {
 constexpr int M=64,A=64, NT=M*A/(R*C);
 __shared__ __align__(16) int weights[G][8*M+32/G], acts[G][8*A+32/G];
 __shared__ float2 ws[G][M+16/G], xs[G][A+16/G];
 const int row=T%(M/R), col=T/(M/R);
 float acc[C][R]={};
 const int ri=row*(4),ci=col*(4);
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
     int wreg[R];
     #pragma unroll
     for(int i=0;i<R;i++)wreg[i]=weights[g][(part*4+l)*M+ri+(i%4+(i/4)*(M/R)*4)];
     #pragma unroll
     for(int j=0;j<C;j++){
      int b=acts[g][(part*4+l)*A+ci+(j%4+(j/4)*(A/C)*4)];
      #pragma unroll
      for(int i=0;i<R;i++)d[j][i]=dot(wreg[i],b,d[j][i]);
     }
    }
    float2 wsr[R];
    #pragma unroll
    for(int i=0;i<R;i++)wsr[i]=ws[g][ri+(i%4+(i/4)*(M/R)*4)];
    #pragma unroll
    for(int j=0;j<C;j++){
     float2 b=xs[g][ci+(j%4+(j/4)*(A/C)*4)];
     #pragma unroll
     for(int i=0;i<R;i++){
      float2 a=wsr[i];
      if(Bits==4)acc[j][i]=__fmaf_rn(a.x*b.x,float(d[j][i]),__fmaf_rn(a.y,b.y,acc[j][i]));
      else acc[j][i]+=(part?a.y:a.x)*b.x*d[j][i];
     }
    }
   }
  }
 }
 #pragma unroll
 for(int j=0;j<C;j++){
  #pragma unroll
  for(int i=0;i<R;i++)out[(Y*A+ci+(j%4+(j/4)*(A/C)*4))*rows+B*M+ri+(i%4+(i/4)*(M/R)*4)]=acc[j][i];
 }
}

K tile4_48(const byte* w,const int* x,float* out,int rows,int n){vecmul<4,4,8,4>(w,x,out,rows,n);}
K tile6_48(const byte* w,const int* x,float* out,int rows,int n){vecmul<6,4,8,4>(w,x,out,rows,n);}

// Reuse the BF16 model projection for a complete prompt tile.
K project64(const halfbits* w,const float* x,float* out){
 x+=Y*64*2560;out+=Y*64*10752;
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
template<int N,int P,int U>
D void gqa(const int* state,const float* q,const halfbits* cache,float* tmp){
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
   int slot=N==256?p%768:p;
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
 // Place one or two values in each lane, broadcast them over P queries.
 constexpr int V=N*32/(256*P);
 int group=T/(N/V), col=T%(N/V);
 float v[P][V]={};
 #pragma unroll U
 for(int j=0;j<min(64,end-base);j++){
  int slot=N==256?(base+j)%768:base+j;
  int p=(slot*4+h+2)*N+col;
  #pragma unroll
  for(int m=0;m<V;m++){
   float b=fp(cache[p+m*(N/V)]);
   #pragma unroll
   for(int i=0;i<P;i++)v[i][m]+=b*scores[group*P+i][j];
  }
 }
 #pragma unroll
 for(int i=0;i<P;i++){
  int r=group*P+i;
  int o=(tok+r/4)*8+h*4+r%4;
  float* part=tmp+(o*gridDim.x+B)*(N+2);
  #pragma unroll
  for(int m=0;m<V;m++)part[col+m*(N/V)]=v[i][m];
 }
}
K local8(const int* s,const float* q,const halfbits* c,float* tmp){gqa<256,8,2>(s,q,c,tmp);}
K global8(const int* s,const float* q,const halfbits* c,float* tmp){gqa<512,16,4>(s,q,c,tmp);}

// Each warp normalizes one softmax tile per lane. Broadcast the scale factors
// through shared memory instead of rereading every peak from every thread.
K merge(const int* state,const float* tmp,float* out,int tiles){
 state+=Y*STATE;out+=Y*8*blockDim.x;
 int n=blockDim.x,nt=min(tiles,state[1]/64+1);
 if(n==256 && tiles==9)nt=min(9,(state[1]-Y%8+7)/64+1);
 const float* a=tmp+(Y*8+B)*tiles*(n+2);
 __shared__ float scale[2048];
 __shared__ float maxima[16];
 float peak=-1e30f;
 for(int i=T;i<nt;i+=n)peak=fmaxf(peak,a[i*(n+2)+n]);
 peak=mx(peak);
 if(!W)maxima[T/32]=peak;
 __syncthreads();
 peak=mx(W<n/32?maxima[W]:-1e30f);
 float z=0;
 for(int i=T;i<nt;i+=n){
  float w=__expf(a[i*(n+2)+n]-peak);
  scale[i]=w;z+=w*a[i*(n+2)+n+1];
 }
 z=reduce(z);
 float v=0;
 #pragma unroll 8
 for(int i=0;i<nt;i++)v+=scale[i]*a[i*(n+2)+T];
 out[B*n+T]=v/z;
}

// At long contexts use a single K/V stream per group of four query heads.
K decode_global(const int* s,const float* q,const halfbits* cache,float* tmp,int cap){
 // One warp per softmax row. Each thread accumulates two adjacent
 // pairs of values, preserving the order of every per-head reduction.
 constexpr int N=512,NT=128,V=2;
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
 for(int j=T/32;j<64;j+=NT/32){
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
 constexpr int A=N/NT;
 float acc[4][A]={};
 #pragma unroll 4
 for(int j=0;j<len;j++){
  int p=((base+j)*4+2+Y%2)*N+T*V;
  #pragma unroll
  for(int m=0;m<A;m++){
   float a=fp(cache[p+(m/V)*NT*V+m%V]);
   #pragma unroll
   for(int h=0;h<4;h++)acc[h][m]+=logits[h][j]*a;
  }
 }
 #pragma unroll
 for(int h=0;h<4;h++){
  float* part=tmp+((Y*4+h)*gridDim.x+B)*(N+2);
  #pragma unroll
  for(int m=0;m<A;m++)part[T*V+(m/V)*NT*V+m%V]=acc[h][m];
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
// Tiled prefill attention. Mode 0 computes Q K^T and mode 1 multiplies the
// probabilities by V. A local group spans 16 queries and at most 527 keys.
// Its 576-wide score rows are padded to a whole number of 64-column tiles.
// The global result is reduced from partial products of 1024 keys each.
template<int Mode,int R,int C,int S,int Q,int Tile,bool Local>
D void product(const int* state,const float* q,const halfbits* cache,float* output,int pitch){
 constexpr int NT=Q*Tile/(R*C), N=Local?256:512, Step=1024;
 static_assert(Q==64 || Q==128, "query tile size");
 __shared__ __align__(16) float left[S][Q],right[S][Tile];
 const int h=Y%2,tok=Y/2*(Q/4),end=state[1]+tok+(Q/4);
 const int base=Local?max(0,end-Q/4-511):0;
 int tile=Mode==0 || Local?B:B%(N/Tile);
 int start=Mode==0 || Local?0:B/(N/Tile)*Step;
 if(!Local && (Mode==0?B*Tile:start)>=end)return;
 int row=T/(Tile/C)*4,col=T%(Tile/C)*4;
 float acc[R][C]={};
 int stop=Mode==0?N:Local?512+Q/4:min(start+Step,end);
 #pragma unroll 1
 for(int k=start;k<stop;k+=S){
  __syncthreads();
  #pragma unroll
  for(int i=T;i<Q*S/4;i+=NT){
   int r=i/(S/4),l=(i%(S/4))*4;
   int qi=(tok+r/4)*8+h*4+r%4;
   int offset=(Mode==0?qi*N:(Y*Q+r)*pitch)+k+l;
   float4 u=*(const float4*)(q+offset);
   int rr=r^((l/4)*8);
   left[l][rr]=u.x;left[l+1][rr]=u.y;left[l+2][rr]=u.z;left[l+3][rr]=u.w;
  }
  #pragma unroll
  for(int i=T;i<Tile*S/4;i+=NT){
   if(Mode==0 && Local){
    int r=i/(S/4),l=(i%(S/4))*4;
    int pos=base+tile*Tile+r;
    ushort4 a=pos<end?*(const ushort4*)(cache+((pos%768*4+h)*N+k+l)):make_ushort4(0,0,0,0);
    int rr=r^((l/4)*8);
    right[l][rr]=fp(a.x);right[l+1][rr]=fp(a.y);right[l+2][rr]=fp(a.z);right[l+3][rr]=fp(a.w);
   }else{
   int r=i%(Tile/4)*4, l=i/(Tile/4);
   int pos=Mode==0?tile*Tile+r:base+k+l,d=Mode==0?k+l:tile*Tile+r;
   int slot=Local?pos%768:pos;
   int idx=Mode==0?(((pos/64)*2+h)*512+d)*64+pos%64:((slot*4+h+2)*N+d);
   ushort4 a=pos<end?*(const ushort4*)(cache+idx):make_ushort4(0,0,0,0);
   right[l][r]=fp(a.x);right[l][r+1]=fp(a.y);right[l][r+2]=fp(a.z);right[l][r+3]=fp(a.w);}
  }
  __syncthreads();
  #pragma unroll
  for(int l=0;l<S;l++){
   int xor_off=(l/4)*8;
   float lr[R],rr[C];
   #pragma unroll
   for(int i=0;i<R;i+=4){
    int r0=(row+(i/4)*Q/(R/4))^xor_off;
    float4 lv=*(const float4*)&left[l][r0];
    lr[i]=lv.x;lr[i+1]=lv.y;lr[i+2]=lv.z;lr[i+3]=lv.w;
   }
   #pragma unroll
   for(int j=0;j<C;j+=4){
    int c0=col+(j/4)*Tile/(C/4);
    if(Mode==0 && Local)c0^=xor_off;
    float4 rv=*(const float4*)&right[l][c0];
    rr[j]=rv.x;rr[j+1]=rv.y;rr[j+2]=rv.z;rr[j+3]=rv.w;
   }
   #pragma unroll
   for(int i=0;i<R;i++){
    #pragma unroll
    for(int j=0;j<C;j++)acc[i][j]+=lr[i]*rr[j];
   }
  }
 }
 #pragma unroll
 for(int i=0;i<R;i++){
  int r=row+i%4+(i/4)*Q/(R/4),qi=(tok+r/4)*8+h*4+r%4;
  #pragma unroll
  for(int j=0;j<C;j++){
   int c=tile*Tile+col+j%4+(j/4)*Tile/(C/4);
   if(Mode==0){
    int pos=state[1]+tok+r/4;
    output[(Y*Q+r)*pitch+c]=base+c<=pos && (!Local || base+c>pos-512)?acc[i][j]:-1e30f;
   }else if(Local)output[qi*N+c]=acc[i][j];
   else output[(qi*(pitch/Step)+start/Step)*512+c]=acc[i][j];
  }
 }
}

K scores16(const int* a,const float* q,const halfbits* w,float* y,int p){product<0,8,8,8,64,128,false>(a,q,w,y,p);}
K values16(const int* a,const float* q,const halfbits* w,float* y,int p){product<1,8,8,8,64,128,false>(a,q,w,y,p);}
K local_scores(const int* a,const float* q,const halfbits* w,float* y){product<0,8,4,8,64,64,true>(a,q,w,y,576);}
K local_values(const int* a,const float* q,const halfbits* w,float* y){product<1,4,8,32,64,64,true>(a,q,w,y,576);}

K soft_local(float* scores){
 float* p=scores+B*576;
 float a=p[T],b=p[T+192],c=p[T+384];
 __shared__ float mm[6];
 float peak=mx(fmaxf(fmaxf(a,b),c));
 if(!W)mm[T/32]=peak;
 __syncthreads();
 peak=mx(W<6?mm[W]:-1e30f);
 a=__expf(a-peak);b=__expf(b-peak);c=__expf(c-peak);
 float z=1.f/reduce(a+b+c);
 p[T]=a*z;p[T+192]=b*z;p[T+384]=c*z;
}

// The full score plane stays in FP32. Masking is done by QK; process aligned
// runs so every lane in a warp participates even on the last causal tile.
template<int Threads>
D void soft(const int* state,float* scores,int pitch){
 const int end=state[1]+(B/64/2+1)*16;
 const int len=((end+63)/64)*64;
 float* x=scores+B*pitch;
 __shared__ float mxs[Threads/32];
 float peak=-1e30f;
 #pragma unroll 4
 for(int i=T;i<len;i+=Threads)peak=fmaxf(peak,x[i]);
 peak=mx(peak);if(!W)mxs[T/32]=peak;
 __syncthreads();
 peak=mx(W<Threads/32?mxs[W]:-1e30f);
 float z=0;
 #pragma unroll 4
 for(int i=T;i<len;i+=Threads)z+=__expf(x[i]-peak);
 z=1.f/reduce(z);
 #pragma unroll 4
 for(int i=T;i<len;i+=Threads)x[i]=__expf(x[i]-peak)*z;
}
K soft1024(const int* s,float* x,int p){soft<1024>(s,x,p);}
K sumPV(const int* state,const float* tmp,float* out,int pitch){
 int end=state[1]+(B/128+1)*16;
 const float* a=tmp+B*(pitch/1024)*512;
 float v=0;
 #pragma unroll 8
 for(int i=0;i<(end+1023)/1024;i++)v+=a[i*512+T];
 out[B*512+T]=v;
}

// Vectorized BF16 model projection: uint4 (8 BF16s) per load, 2 rows per warp.
K project_v2(const halfbits* __restrict__ w,const float* __restrict__ x,float* __restrict__ out){
 x+=Y*2560;out+=Y*10752;
 int r=(B*(blockDim.x/32)+T/32)*2;
 float s0=0.f,s1=0.f;
 const uint4* w0=(const uint4*)(w+r*2560);
 const uint4* w1=(const uint4*)(w+(r+1)*2560);
 const float4* xf=(const float4*)x;
 #pragma unroll 2
 for(int i=W;i<320;i+=32){
  float4 x0=xf[2*i],x1=xf[2*i+1];
  uint4 a=__ldg(w0+i);
  s0+=__uint_as_float((a.x&0xffffu)<<16)*x0.x+__uint_as_float(a.x&0xffff0000u)*x0.y
     +__uint_as_float((a.y&0xffffu)<<16)*x0.z+__uint_as_float(a.y&0xffff0000u)*x0.w
     +__uint_as_float((a.z&0xffffu)<<16)*x1.x+__uint_as_float(a.z&0xffff0000u)*x1.y
     +__uint_as_float((a.w&0xffffu)<<16)*x1.z+__uint_as_float(a.w&0xffff0000u)*x1.w;
  uint4 b=__ldg(w1+i);
  s1+=__uint_as_float((b.x&0xffffu)<<16)*x0.x+__uint_as_float(b.x&0xffff0000u)*x0.y
     +__uint_as_float((b.y&0xffffu)<<16)*x0.z+__uint_as_float(b.y&0xffff0000u)*x0.w
     +__uint_as_float((b.z&0xffffu)<<16)*x1.x+__uint_as_float(b.z&0xffff0000u)*x1.y
     +__uint_as_float((b.w&0xffffu)<<16)*x1.z+__uint_as_float(b.w&0xffff0000u)*x1.w;
 }
 s0=sum(s0);s1=sum(s1);
 if(!W){out[r]=s0*(1.f/50.59644256f);out[r+1]=s1*(1.f/50.59644256f);}
}

// 8x8 register-tiled BF16 projection for 64-token prompt tiles (64 threads).
K project64_v2(const halfbits* __restrict__ w,const float* __restrict__ x,float* __restrict__ out){
 x+=Y*64*2560;out+=Y*64*10752;
 __shared__ __align__(16) float a[32][64],b[32][64];
 float v[8][8]={};
 int row=(T%8)*4,col=(T/8)*4;
 for(int k=0;k<2560;k+=32){
  __syncthreads();
  #pragma unroll
  for(int idx=T;idx<64*8;idx+=64){
   int r=idx/8,c=(idx%8)*4;
   ushort4 w4=__ldg((const ushort4*)(w+(B*64+r)*2560+k+c));
   a[c+0][r]=__uint_as_float((unsigned)w4.x<<16);
   a[c+1][r]=__uint_as_float((unsigned)w4.y<<16);
   a[c+2][r]=__uint_as_float((unsigned)w4.z<<16);
   a[c+3][r]=__uint_as_float((unsigned)w4.w<<16);
   float4 x4=__ldg((const float4*)(x+r*2560+k+c));
   b[c+0][r]=x4.x;b[c+1][r]=x4.y;b[c+2][r]=x4.z;b[c+3][r]=x4.w;
  }
  __syncthreads();
  #pragma unroll
  for(int l=0;l<32;l++){
   float4 a0=*(const float4*)&a[l][row],a1=*(const float4*)&a[l][row+32];
   float4 b0=*(const float4*)&b[l][col],b1=*(const float4*)&b[l][col+32];
   float ar[8]={a0.x,a0.y,a0.z,a0.w,a1.x,a1.y,a1.z,a1.w};
   float br[8]={b0.x,b0.y,b0.z,b0.w,b1.x,b1.y,b1.z,b1.w};
   #pragma unroll
   for(int j=0;j<8;j++)
    #pragma unroll
    for(int i=0;i<8;i++)v[j][i]+=ar[i]*br[j];
  }
 }
 const float s=1.f/50.59644256f;
 #pragma unroll
 for(int j=0;j<8;j++){
  int oc=col+(j%4)+(j/4)*32;
  #pragma unroll
  for(int i=0;i<8;i++){
   int orow=row+(i%4)+(i/4)*32;
   out[oc*10752+B*64+orow]=v[j][i]*s;
  }
 }
}

// Grouped 4-GQA local decode attention (16 tiles x 32 tokens x 2 KV heads = 32 CTAs).
K decode_local_t32(const int* s,const float* q,const halfbits* cache,float* tmp,int cap){
 constexpr int N=256,NT=128;
 s+=(Y/2)*STATE;q+=(Y/2)*8*N;
 int end=s[1]+1,first=max(0,end-512),base=first+B*32;
 if(base>=end)return;
 int len=min(32,end-base);
 __shared__ float logits[4][32];
 float4 x[4][2];
 #pragma unroll
 for(int h=0;h<4;h++){
  const float4* qh=(const float4*)(q+(Y%2*4+h)*N);
  x[h][0]=qh[W];x[h][1]=qh[32+W];
 }
 #pragma unroll 1
 for(int j=T/32;j<32;j+=NT/32){
  float sc[4]={};
  if(j<len){
   const ushort4* kp=(const ushort4*)(cache+(((base+j)%768)*4+Y%2)*N);
   ushort4 k0=__ldg(kp+W),k1=__ldg(kp+32+W);
   float f0=fp(k0.x),f1=fp(k0.y),f2=fp(k0.z),f3=fp(k0.w);
   float f4=fp(k1.x),f5=fp(k1.y),f6=fp(k1.z),f7=fp(k1.w);
   #pragma unroll
   for(int h=0;h<4;h++)
    sc[h]=x[h][0].x*f0+x[h][0].y*f1+x[h][0].z*f2+x[h][0].w*f3
         +x[h][1].x*f4+x[h][1].y*f5+x[h][1].z*f6+x[h][1].w*f7;
  }
  #pragma unroll
  for(int h=0;h<4;h++){
   float v=sum(sc[h]);
   if(!W)logits[h][j]=j<len?v:-1e30f;
  }
 }
 __syncthreads();
 {
  int h=T/32;
  float a=logits[h][W],peak=mx(a);
  a=__expf(a-peak);logits[h][W]=a;
  float z=sum(a);
  float* part=tmp+((Y*4+h)*gridDim.x+B)*(N+2);
  if(!W){part[N]=peak;part[N+1]=z;}
 }
 __syncthreads();
 float acc[4][2]={};
 #pragma unroll 4
 for(int j=0;j<len;j++){
  ushort2 v2=__ldg((const ushort2*)(cache+(((base+j)%768)*4+2+Y%2)*N+T*2));
  float a0=fp(v2.x),a1=fp(v2.y);
  #pragma unroll
  for(int h=0;h<4;h++){float w=logits[h][j];acc[h][0]+=w*a0;acc[h][1]+=w*a1;}
 }
 #pragma unroll
 for(int h=0;h<4;h++){
  float* part=tmp+((Y*4+h)*gridDim.x+B)*(N+2);
  part[T*2]=acc[h][0];part[T*2+1]=acc[h][1];
 }
}

// Vectorized ushort2 global decode attention (lean register footprint at 7.6K..100K).
K decode_global_u2(const int* s,const float* q,const halfbits* cache,float* tmp,int cap){
 constexpr int N=512,NT=128;
 s+=(Y/2)*STATE;q+=(Y/2)*8*N;
 int end=s[1]+1,base=B*64;
 if(base>=end)return;
 int len=min(64,end-base);
 __shared__ float logits[4][64];
 float2 x[4][8];
 #pragma unroll
 for(int h=0;h<4;h++){
  const float2* qh=(const float2*)(q+(Y%2*4+h)*N);
  #pragma unroll
  for(int m=0;m<8;m++)x[h][m]=qh[m*32+W];
 }
 #pragma unroll 1
 for(int j=T/32;j<64;j+=NT/32){
  float scores[4]={};
  if(j<len){
   const ushort2* kp=(const ushort2*)(cache+((base+j)*4+Y%2)*N);
   #pragma unroll
   for(int m=0;m<8;m++){
    ushort2 k2=__ldg(kp+m*32+W);
    float k0=fp(k2.x),k1=fp(k2.y);
    #pragma unroll
    for(int h=0;h<4;h++)scores[h]+=x[h][m].x*k0+x[h][m].y*k1;
   }
  }
  #pragma unroll
  for(int h=0;h<4;h++){
   float v=sum(scores[h]);
   if(!W)logits[h][j]=j<len?v:-1e30f;
  }
 }
 __syncthreads();
 {
  int h=T/32;
  float a=logits[h][W],b=logits[h][W+32],peak=mx(fmaxf(a,b));
  a=__expf(a-peak);b=__expf(b-peak);
  logits[h][W]=a;logits[h][W+32]=b;
  float z=sum(a+b);
  float* part=tmp+((Y*4+h)*gridDim.x+B)*(N+2);
  if(!W){part[N]=peak;part[N+1]=z;}
 }
 __syncthreads();
 float acc[4][4]={};
 #pragma unroll 4
 for(int j=0;j<len;j++){
  const ushort2* vp=(const ushort2*)(cache+((base+j)*4+2+Y%2)*N);
  ushort2 a0=__ldg(vp+T),a1=__ldg(vp+T+128);
  float f0=fp(a0.x),f1=fp(a0.y),f2=fp(a1.x),f3=fp(a1.y);
  #pragma unroll
  for(int h=0;h<4;h++){
   float w=logits[h][j];
   acc[h][0]+=w*f0;acc[h][1]+=w*f1;acc[h][2]+=w*f2;acc[h][3]+=w*f3;
  }
 }
 #pragma unroll
 for(int h=0;h<4;h++){
  float* part=tmp+((Y*4+h)*gridDim.x+B)*(N+2);
  part[T*2]=acc[h][0];part[T*2+1]=acc[h][1];
  part[T*2+256]=acc[h][2];part[T*2+257]=acc[h][3];
 }
}

// Warp-parallel local tile reduction + fused Q8_1 quantization directly into d.
K combine_quant_fast(const int* state,const float* tmp,int* qout,int tiles,int tile_len){
 state+=Y*STATE;qout+=Y*4096;
 int n=blockDim.x;
 int nt=min(tiles,state[1]/tile_len+1);
 if(n==256 && tiles==9 && tile_len==64)nt=min(9,(state[1]-Y%8+7)/64+1);
 const float* a=tmp+(Y*8+B)*tiles*(n+2);
 __shared__ float sc[32];
 if(T<32){
  float pk=T<nt?a[T*(n+2)+n]:-1e30f;
  float peak=mx(pk);
  float w=T<nt?__expf(pk-peak):0.f;
  float z=sum(T<nt?w*a[T*(n+2)+n+1]:0.f);
  sc[T]=w/z;
 }
 __syncthreads();
 float val=0.f;
 #pragma unroll 4
 for(int i=0;i<nt;i++)val+=sc[i]*a[i*(n+2)+T];
 int idx=B*n+T;
 float d=mx(fabsf(val))*(1.f/127.f);
 int u=d>0.f?__float2int_rn(val/d):0;
 ((signed char*)qout)[idx]=u;
 float s=sum(val);
 if(!W)((float2*)((byte*)qout+8*n))[idx/32]=make_float2(d,s);
}

// Global softmax tile merge + fused Q8_1 quantization directly into d.
K merge_quant(const int* state,const float* tmp,int* qout,int tiles){
 state+=Y*STATE;qout+=Y*4096;
 int n=blockDim.x,nt=min(tiles,state[1]/64+1);
 const float* a=tmp+(Y*8+B)*tiles*(n+2);
 __shared__ float scale[2048];
 __shared__ float maxima[16];
 float peak=-1e30f;
 for(int i=T;i<nt;i+=n)peak=fmaxf(peak,a[i*(n+2)+n]);
 peak=mx(peak);
 if(!W)maxima[T/32]=peak;
 __syncthreads();
 peak=mx(W<n/32?maxima[W]:-1e30f);
 float z=0.f;
 for(int i=T;i<nt;i+=n){
  float w=__expf(a[i*(n+2)+n]-peak);
  scale[i]=w;z+=w*a[i*(n+2)+n+1];
 }
 z=reduce(z);
 float v=0.f;
 #pragma unroll 8
 for(int i=0;i<nt;i++)v+=scale[i]*a[i*(n+2)+T];
 float val=v/z;
 int idx=B*n+T;
 float d=mx(fabsf(val))*(1.f/127.f);
 int u=d>0.f?__float2int_rn(val/d):0;
 ((signed char*)qout)[idx]=u;
 float s=sum(val);
 if(!W)((float2*)((byte*)qout+8*n))[idx/32]=make_float2(d,s);
}

// Fuses post-norm + residual (+ optional layer scale) + next RMSNorm + Q8_1 quant.
K rms_add_rms_quant(const float* __restrict__ src,const float* __restrict__ w1,float* __restrict__ res,const float* __restrict__ scale,const float* __restrict__ w2,int* __restrict__ q){
 src+=Y*2560;res+=Y*2560;q+=Y*4096;
 float v[10],s=0.f;
 #pragma unroll
 for(int i=0;i<10;i++){float x=src[T+i*256];v[i]=x;s+=x*x;}
 float inv1=rsqrtf(reduce(s)/2560.f+1e-6f);
 float sc=scale?*scale:1.f;
 float s2=0.f;
 #pragma unroll
 for(int i=0;i<10;i++){
  int p=T+256*i;
  float a=(v[i]*inv1*w1[p]+res[p])*sc;
  res[p]=a;v[i]=a;s2+=a*a;
 }
 float inv2=rsqrtf(reduce(s2)/2560.f+1e-6f);
 #pragma unroll
 for(int i=0;i<10;i++){
  int p=T+256*i;
  float a=v[i]*inv2*w2[p];
  float d=mx(fabsf(a))*(1.f/127.f);
  int u=d>0.f?__float2int_rn(a/d):0;
  ((signed char*)q)[p]=u;
  float z=sum(a);
  if(!W)((float2*)(q+640))[p/32]=make_float2(d,z);
 }
}

// Tuned decode matvecs with __ldg / wider lane-row tiling (originals preserved for verify-*.py).
template<int N,int L,int R,int U>
D void mv4_ldg(const byte* __restrict__ w,const int4* __restrict__ x,float* __restrict__ out,int rows){
 int lane=T%L,r=(B*blockDim.x+T)/L*R;
 const int4* weights=(const int4*)w;
 const ushort2* scales=(const ushort2*)(w+(rows*N/8)*5);
 const float2* dx=(const float2*)(x+N/16);
 float acc[R]={};
 #pragma unroll U
 for(int i=lane;i<N/32;i+=L){
  float2 d=dx[i];int4 u=x[2*i],v=x[2*i+1];
  #pragma unroll
  for(int j=0;j<R;j++){
   int p=(r+j)*(N/32)+i;
   int4 a=__ldg(weights+p);
   uchar2 c=__ldg((const uchar2*)scales+p);
   ushort2 h=__ldg(scales+rows*N/64+p/8);
   float ds=fp(hf(fp(h.x)*c.x)),ms=fp(hf(fp(h.y)*c.y));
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
  if(!lane)out[r+j]=acc[j];
 }
}
template<int N,int L,int R,int U>
D void mv6_wide(const byte* __restrict__ w,const int4* __restrict__ x,float* __restrict__ out,int rows){
 int lane=T%L,r=(B*blockDim.x+T)/L*R;
 const halfbits* scales=(const halfbits*)(w+(rows*N/8)*7);
 const float2* dx=(const float2*)(x+N/16);
 float acc[R]={};
 #pragma unroll U
 for(int i=lane;i<N/16;i+=L){
  int4 a=x[i];float b=dx[i/2].x;
  #pragma unroll
  for(int j=0;j<R;j++){
   int p=(r+j)*(N/16)+i;
   float scale=compact6(scales,p,rows*N);
   acc[j]+=dp4(unpack6(w,p,rows*N),a,0)*scale*b;
  }
 }
 #pragma unroll
 for(int j=0;j<R;j++){
  #pragma unroll
  for(int i=L/2;i;i/=2)acc[j]+=__shfl_down_sync(FULL,acc[j],i,L);
  if(!lane)out[r+j]=acc[j];
 }
}
K m4_256_fast(const byte* w,const int4* x,float* o,int m){mv4_ldg<256,4,2,1>(w,x,o,m);}
K m4_4096_fast(const byte* w,const int4* x,float* o,int m){mv4_ldg<4096,8,2,2>(w,x,o,m);}
K m4_10240_fast(const byte* w,const int4* x,float* o,int m){mv4_ldg<10240,16,2,1>(w,x,o,m);}
K m6_10240_fast(const byte* w,const int4* x,float* o,int m){mv6_wide<10240,32,4,1>(w,x,o,m);}

// Fused Q+K+V for active KV layers (batch=1): all-Q4 or Q4/Q4/Q6V in a single launch.
K m4_2560_qkv(const byte* __restrict__ wq,const byte* __restrict__ wk,const byte* __restrict__ wv,
              const int4* __restrict__ x,float* __restrict__ oq,float* __restrict__ ok,float* __restrict__ ov,
              int mq,int mk){
 constexpr int N=2560,L=8,R=2;
 int lane=T%L,r=(B*blockDim.x+T)/L*R;
 const byte* w;float* out;int rows,lr;
 if(r<mq){w=wq;out=oq;rows=mq;lr=r;}
 else if(r<mq+mk){w=wk;out=ok;rows=mk;lr=r-mq;}
 else{w=wv;out=ov;rows=mk;lr=r-mq-mk;}
 const int4* weights=(const int4*)w;
 const ushort2* scales=(const ushort2*)(w+(rows*N/8)*5);
 const float2* dx=(const float2*)(x+N/16);
 float acc[R]={};
 #pragma unroll 2
 for(int i=lane;i<N/32;i+=L){
  float2 d=dx[i];int4 u=x[2*i],v=x[2*i+1];
  #pragma unroll
  for(int j=0;j<R;j++){
   int p=(lr+j)*(N/32)+i;
   int4 a=__ldg(weights+p);
   uchar2 c=__ldg((const uchar2*)scales+p);
   ushort2 h=__ldg(scales+rows*N/64+p/8);
   float ds=fp(hf(fp(h.x)*c.x)),ms=fp(hf(fp(h.y)*c.y));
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
  if(!lane)out[lr+j]=acc[j];
 }
}
K m4_2560_qkv_q6v(const byte* __restrict__ wq,const byte* __restrict__ wk,const byte* __restrict__ wv,
                  const int4* __restrict__ x,float* __restrict__ oq,float* __restrict__ ok,float* __restrict__ ov,
                  int mq,int mk){
 constexpr int N=2560;
 int tid=B*blockDim.x+T;
 int qk_threads=(mq+mk)*4;
 if(tid<qk_threads){
  int lane=T%8,r=(tid/8)*2;
  const byte* w=r<mq?wq:wk;
  float* out=r<mq?oq:ok;
  int rows=r<mq?mq:mk,lr=r<mq?r:r-mq;
  const int4* weights=(const int4*)w;
  const ushort2* scales=(const ushort2*)(w+(rows*N/8)*5);
  const float2* dx=(const float2*)(x+N/16);
  float acc0=0.f,acc1=0.f;
  #pragma unroll 2
  for(int i=lane;i<N/32;i+=8){
   float2 d=dx[i];int4 u=x[2*i],v=x[2*i+1];
   const int m=0x0f0f0f0f;
   int p0=lr*(N/32)+i;
   int4 a=__ldg(weights+p0);uchar2 c=__ldg((const uchar2*)scales+p0);ushort2 h=__ldg(scales+rows*N/64+p0/8);
   acc0+=q4_term(fp(hf(fp(h.x)*c.x)),fp(hf(fp(h.y)*c.y)),d,
         dp4(make_int4((a.x>>4)&m,(a.y>>4)&m,(a.z>>4)&m,(a.w>>4)&m),v,
             dp4(make_int4(a.x&m,a.y&m,a.z&m,a.w&m),u,0)));
   int p1=p0+N/32;
   a=__ldg(weights+p1);c=__ldg((const uchar2*)scales+p1);h=__ldg(scales+rows*N/64+p1/8);
   acc1+=q4_term(fp(hf(fp(h.x)*c.x)),fp(hf(fp(h.y)*c.y)),d,
         dp4(make_int4((a.x>>4)&m,(a.y>>4)&m,(a.z>>4)&m,(a.w>>4)&m),v,
             dp4(make_int4(a.x&m,a.y&m,a.z&m,a.w&m),u,0)));
  }
  #pragma unroll
  for(int i=4;i;i/=2){acc0+=__shfl_down_sync(FULL,acc0,i,8);acc1+=__shfl_down_sync(FULL,acc1,i,8);}
  if(!lane){out[lr]=acc0;out[lr+1]=acc1;}
 }else{
  int vr=((tid-qk_threads)/16)*2;
  if(vr>=mk)return;
  const halfbits* scales=(const halfbits*)(wv+(mk*N/8)*7);
  const float2* dx=(const float2*)(x+N/16);
  float acc0=0.f,acc1=0.f;
  #pragma unroll 2
  for(int i=W%16;i<N/16;i+=16){
   int4 a=x[i];float b=dx[i/2].x;
   int p0=vr*(N/16)+i;
   acc0+=dp4(unpack6(wv,p0,mk*N),a,0)*compact6(scales,p0,mk*N)*b;
   int p1=p0+N/16;
   acc1+=dp4(unpack6(wv,p1,mk*N),a,0)*compact6(scales,p1,mk*N)*b;
  }
  #pragma unroll
  for(int i=8;i;i/=2){acc0+=__shfl_down_sync(FULL,acc0,i,16);acc1+=__shfl_down_sync(FULL,acc1,i,16);}
  if(!(W%16)){ov[vr]=acc0;ov[vr+1]=acc1;}
 }
}

// Fused FFN gate + up + GELU + Q8_1 quant for decode (batch=1, 32 rows/CTA, 128t).
K m4_2560_gu_quant(const byte* __restrict__ wg,const byte* __restrict__ wu,const int4* __restrict__ x,int* __restrict__ qout,int rows){
 constexpr int N=2560,L=8;
 int lane=T%L,g=T/L,r=B*32+g*2;
 const int4* wgate=(const int4*)wg;
 const int4* wup=(const int4*)wu;
 const ushort2* sg=(const ushort2*)(wg+(rows*N/8)*5);
 const ushort2* su=(const ushort2*)(wu+(rows*N/8)*5);
 const float2* dx=(const float2*)(x+N/16);
 float ag0=0.f,ag1=0.f,au0=0.f,au1=0.f;
 #pragma unroll 5
 for(int i=lane;i<N/32;i+=L){
  float2 d=dx[i];int4 u=x[2*i],v=x[2*i+1];
  int p0=r*(N/32)+i,p1=p0+(N/32);
  const int m=0x0f0f0f0f;
  #define DO_Q4(W_,S_,P_,ACC_) { \
   int4 a=W_[P_];uchar2 c=((const uchar2*)S_)[P_];ushort2 h=S_[rows*N/64+(P_)/8]; \
   float ds=fp(hf(fp(h.x)*c.x)),ms=fp(hf(fp(h.y)*c.y)); \
   int t=dp4(make_int4((a.x>>4)&m,(a.y>>4)&m,(a.z>>4)&m,(a.w>>4)&m),v, \
             dp4(make_int4(a.x&m,a.y&m,a.z&m,a.w&m),u,0)); \
   ACC_+=q4_term(ds,ms,d,t); \
  }
  DO_Q4(wgate,sg,p0,ag0);DO_Q4(wgate,sg,p1,ag1);
  DO_Q4(wup,su,p0,au0);DO_Q4(wup,su,p1,au1);
  #undef DO_Q4
 }
 #pragma unroll
 for(int i=L/2;i;i/=2){
  ag0+=__shfl_down_sync(FULL,ag0,i,L);ag1+=__shfl_down_sync(FULL,ag1,i,L);
  au0+=__shfl_down_sync(FULL,au0,i,L);au1+=__shfl_down_sync(FULL,au1,i,L);
 }
 __shared__ float vals[32];
 if(!lane){vals[g*2]=gelu(ag0)*au0;vals[g*2+1]=gelu(ag1)*au1;}
 __syncthreads();
 if(T<32){
  float v=vals[T];
  float d=mx(fabsf(v))*(1.f/127.f);
  int qi=d>0.f?__float2int_rn(v/d):0;
  ((signed char*)qout)[B*32+T]=qi;
  float s=sum(v);
  if(!T)((float2*)((byte*)qout+rows))[B]=make_float2(d,s);
 }
}

// Fused inp_gate (2560->256) + GELU * PLE + Q8_1 quant for decode (batch=1, 8 CTAs x 512t).
K m4_2560_inpgate_quant(const byte* __restrict__ w,const int4* __restrict__ x,const float* __restrict__ ple_row,int* __restrict__ qout){
 constexpr int N=2560,rows=256,L=16;
 int lane=T%L,local_r=T/L,r=B*32+local_r;
 const int4* weights=(const int4*)w;
 const ushort2* scales=(const ushort2*)(w+(rows*N/8)*5);
 const float2* dx=(const float2*)(x+N/16);
 float acc=0.f;
 #pragma unroll 2
 for(int i=lane;i<N/32;i+=L){
  float2 d=dx[i];int4 u=x[2*i],v=x[2*i+1];
  int p=r*(N/32)+i;
  int4 a=weights[p];uchar2 c=((const uchar2*)scales)[p];ushort2 h=scales[rows*N/64+p/8];
  const int m=0x0f0f0f0f;
  int t=dp4(make_int4((a.x>>4)&m,(a.y>>4)&m,(a.z>>4)&m,(a.w>>4)&m),v,
            dp4(make_int4(a.x&m,a.y&m,a.z&m,a.w&m),u,0));
  acc+=q4_term(fp(hf(fp(h.x)*c.x)),fp(hf(fp(h.y)*c.y)),d,t);
 }
 #pragma unroll
 for(int i=L/2;i;i/=2)acc+=__shfl_down_sync(FULL,acc,i,L);
 __shared__ float vals[32];
 if(!lane)vals[local_r]=gelu(acc)*ple_row[r];
 __syncthreads();
 if(T<32){
  float v=vals[T];
  float d=mx(fabsf(v))*(1.f/127.f);
  int qi=d>0.f?__float2int_rn(v/d):0;
  ((signed char*)qout)[B*32+T]=qi;
  float s=sum(v);
  if(!T)((float2*)((byte*)qout+256))[B]=make_float2(d,s);
 }
}

// Fused LM head + per-CTA argmax (avoids writing/reading 1 MiB of FP32 logits).
K m6_2560_argmax(const byte* __restrict__ w,const int4* __restrict__ x,float2* __restrict__ top,int rows){
 constexpr int N=2560,R=2;
 int r=(B*blockDim.x+T)/16*R;
 const halfbits* scales=(const halfbits*)(w+(rows*N/8)*7);
 const float2* dx=(const float2*)(x+N/16);
 float acc[R]={};
 #pragma unroll 5
 for(int i=W%16;i<N/16;i+=16){
  int4 a=x[i];float b=dx[i/2].x;
  #pragma unroll
  for(int j=0;j<R;j++){
   int p=(r+j)*(N/16)+i;
   float scale=compact6(scales,p,rows*N);
   acc[j]+=dp4(unpack6(w,p,rows*N),a,0)*scale*b;
  }
 }
 #pragma unroll
 for(int j=0;j<R;j++){
  #pragma unroll
  for(int i=8;i;i/=2)acc[j]+=__shfl_down_sync(FULL,acc[j],i,16);
 }
 float best_v=-1e30f;int best_r=0;
 if(!(W%16)){
  if(acc[0]>=acc[1]){best_v=acc[0];best_r=r;}
  else{best_v=acc[1];best_r=r+1;}
 }
 float wmax=mx(best_v);
 int wlane=__ffs(__ballot_sync(FULL,best_v==wmax))-1;
 int wrow=__shfl_sync(FULL,best_r,wlane);
 __shared__ float2 sbuf[8];
 if(!W)sbuf[T/32]=make_float2(wmax,(float)wrow);
 __syncthreads();
 if(!T){
  float2 b=sbuf[0];
  for(int i=1;i<blockDim.x/32;i++)if(sbuf[i].x>b.x)b=sbuf[i];
  top[B]=b;
 }
}
K best_pairs(const float2* x,float2* y,int n){
 x+=Y*n;y+=Y*32;
 __shared__ float2 buf[8];
 float v=-1e30f,id=0.f;
 for(int i=B*256+T;i<n;i+=gridDim.x*256){float2 e=x[i];if(e.x>v){v=e.x;id=e.y;}}
 float top=mx(v);int lane=__ffs(__ballot_sync(FULL,v==top))-1;
 float win=__shfl_sync(FULL,id,lane);
 if(!W)buf[T/32]=make_float2(top,win);
 __syncthreads();
 if(!T){float2 b=buf[0];for(int i=1;i<8;i++)if(buf[i].x>b.x)b=buf[i];y[B]=b;}
}

// Zero-extra-register fused prefill FFN gate + up + GELU + Q8_1 quant (32 rows x 64 tokens/CTA).
K tile4_gu_quant(const byte* __restrict__ wg,const byte* __restrict__ wu,const int* __restrict__ x,int* __restrict__ qout,int rows,int n){
 constexpr int M=64,A=64,R=4,C=8,G=4,NT=128;
 union Smem{
  struct{int weights[G][8*M+32/G],acts[G][8*A+32/G];float2 ws[G][M+16/G],xs[G][A+16/G];}mm;
  struct{float up[64][33],prod[64][33];}ep;
 };
 __shared__ __align__(16) Smem sm;
 const int row=T%(M/R),col=T/(M/R);
 float acc[C][R]={};
 const int ri=row*4,ci=col*4;
 for(int k=0;k<n/32;k+=G){
  __syncthreads();
  #pragma unroll
  for(int a=T;a<M*G;a+=NT){
   int r=a/G,g=a%G,i=k+g;
   const byte* w=r<32?wg:wu;
   int lr=r<32?r:r-32;
   int p=(B*32+lr)*(n/32)+i;
   int4 b=((const int4*)w)[p];
   const int m=0x0f0f0f0f;
   int4 l=make_int4(b.x&m,b.y&m,b.z&m,b.w&m);
   int4 h=make_int4((b.x>>4)&m,(b.y>>4)&m,(b.z>>4)&m,(b.w>>4)&m);
   ushort2 d=((const ushort2*)(w+rows*n/2))[p];
   sm.mm.ws[g][r]=make_float2(fp(d.x),fp(d.y));
   sm.mm.weights[g][0*M+r]=l.x;sm.mm.weights[g][1*M+r]=l.y;sm.mm.weights[g][2*M+r]=l.z;sm.mm.weights[g][3*M+r]=l.w;
   sm.mm.weights[g][4*M+r]=h.x;sm.mm.weights[g][5*M+r]=h.y;sm.mm.weights[g][6*M+r]=h.z;sm.mm.weights[g][7*M+r]=h.w;
  }
  #pragma unroll
  for(int a=T;a<A*G;a+=NT){
   int r=a/G,g=a%G,i=k+g;
   const int* t=x+(Y*A+r)*4096;
   int4 u=((const int4*)t)[i*2],v=((const int4*)t)[i*2+1];
   sm.mm.xs[g][r]=((const float2*)(t+n/4))[i];
   sm.mm.acts[g][0*A+r]=u.x;sm.mm.acts[g][1*A+r]=u.y;sm.mm.acts[g][2*A+r]=u.z;sm.mm.acts[g][3*A+r]=u.w;
   sm.mm.acts[g][4*A+r]=v.x;sm.mm.acts[g][5*A+r]=v.y;sm.mm.acts[g][6*A+r]=v.z;sm.mm.acts[g][7*A+r]=v.w;
  }
  __syncthreads();
  #pragma unroll 1
  for(int g=0;g<G;g++){
   int d[C][R]={};
   #pragma unroll
   for(int l=0;l<8;l++){
    int wreg[R];
    #pragma unroll
    for(int i=0;i<R;i++)wreg[i]=sm.mm.weights[g][l*M+ri+i];
    #pragma unroll
    for(int j=0;j<C;j++){
     int b=sm.mm.acts[g][l*A+ci+(j%4+(j/4)*(A/C)*4)];
     #pragma unroll
     for(int i=0;i<R;i++)d[j][i]=dot(wreg[i],b,d[j][i]);
    }
   }
   float2 wsr[R];
   #pragma unroll
   for(int i=0;i<R;i++)wsr[i]=sm.mm.ws[g][ri+i];
   #pragma unroll
   for(int j=0;j<C;j++){
    float2 b=sm.mm.xs[g][ci+(j%4+(j/4)*(A/C)*4)];
    #pragma unroll
    for(int i=0;i<R;i++){
     float2 a=wsr[i];
     acc[j][i]=__fmaf_rn(a.x*b.x,float(d[j][i]),__fmaf_rn(a.y,b.y,acc[j][i]));
    }
   }
  }
 }
 __syncthreads();
 if(row>=8){
  int r0=(row-8)*4;
  #pragma unroll
  for(int j=0;j<C;j++){
   int tok=ci+(j%4+(j/4)*(A/C)*4);
   #pragma unroll
   for(int i=0;i<R;i++)sm.ep.up[tok][r0+i]=acc[j][i];
  }
 }
 __syncthreads();
 if(row<8){
  int r0=row*4;
  #pragma unroll
  for(int j=0;j<C;j++){
   int tok=ci+(j%4+(j/4)*(A/C)*4);
   #pragma unroll
   for(int i=0;i<R;i++)sm.ep.prod[tok][r0+i]=gelu(acc[j][i])*sm.ep.up[tok][r0+i];
  }
 }
 __syncthreads();
 for(int tok=T/32;tok<64;tok+=4){
  float v=sm.ep.prod[tok][W];
  float d=mx(fabsf(v))*(1.f/127.f);
  int qi=d>0.f?__float2int_rn(v/d):0;
  int* qo=qout+(Y*64+tok)*4096;
  ((signed char*)qo)[B*32+W]=qi;
  float s=sum(v);
  if(!W)((float2*)((byte*)qo+rows))[B]=make_float2(d,s);
 }
}
