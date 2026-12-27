// WarpDrive61. Single-token Qwen 3.5 MoE on sm_61.
#define K extern "C" __global__ void
#define D __device__ __forceinline__
#define T ((int)threadIdx.x)
#define B ((int)blockIdx.x)
#define Y ((int)blockIdx.y)
#define W (T&31)
#define FULL 0xffffffffu
typedef unsigned char u8;
typedef unsigned short u16;
D float fp(u16 x){float f;asm("cvt.f32.f16 %0,%1;":"=f"(f):"h"(x));return f;}
D u16 hf(float f){u16 x;asm("cvt.rn.f16.f32 %0,%1;":"=h"(x):"f"(f));return x;}
D float sum(float x){
 #pragma unroll
 for(int i=16;i;i>>=1)x+=__shfl_xor_sync(FULL,x,i);
 return x;
}
D float mx(float x){
 #pragma unroll
 for(int i=16;i;i>>=1)x=fmaxf(x,__shfl_xor_sync(FULL,x,i));
 return x;
}
D float red(float x){
 __shared__ float v[32];
 x=sum(x);if(!W)v[T/32]=x;
 __syncthreads();
 float a=sum(W<blockDim.x/32?v[W]:0);
 __syncthreads();return a;
}
D float sig(float x){return 1.f/(1.f+__expf(-x));}
D float silu(float x){return x*sig(x);}
D float softplus(float x){return fmaxf(x,0.f)+__logf(1.f+__expf(-fabsf(x)));}

// Separate Q8_0 scales from 32-byte vectors for aligned DP4A reads.
K pack8(const u8* src,u8* dst,int blocks,int off,int count){
 int i=B*8+T/32;
 if(i>=count)return;
 dst[(off+i)*32+W]=src[i*34+2+W];
 if(!W)((u16*)(dst+blocks*32))[off+i]=((const u16*)src)[i*17];
}
K qact(const float* x,signed char* dst,int n){
 int i=B*256+T;
 float v=x[i],d=mx(fabsf(v))/127.f;
 dst[i]=d>0?__float2int_rn(v/d):0;
 if(!W)((float*)(dst+n))[i/32]=d;
}
D int dp(int x,int y,int a){asm("dp4a.s32.s32 %0,%1,%2,%0;":"+r"(a):"r"(x),"r"(y));return a;}
K mv8(const int4* __restrict__ w,const int4* __restrict__ x,float* y,int n,int m){
 int row=(B*128+T)/8,l=T%8;
 if(row>=m)return;
 const float* scale=(const float*)(x+n/16);
 const u16* d=(const u16*)(w+n*m/16);
 float v=0;
 #pragma unroll 4
 for(int i=l;i<n/32;i+=8){
  int p=row*(n/32)+i;
  int4 a=w[p*2],b=w[p*2+1],c=x[i*2],e=x[i*2+1];
  int s=dp(a.x,c.x,0);s=dp(a.y,c.y,s);s=dp(a.z,c.z,s);s=dp(a.w,c.w,s);
  s=dp(b.x,e.x,s);s=dp(b.y,e.y,s);s=dp(b.z,e.z,s);s=dp(b.w,e.w,s);
  v+=s*fp(d[p])*scale[i];
 }
 #pragma unroll
 for(int i=4;i;i/=2)v+=__shfl_xor_sync(FULL,v,i,8);
 if(!l)y[row]=v;
}
K mvf(const float4* w,const float4* x,float* y){
 x+=512*Y;y+=4*gridDim.x*Y;
 int r=B*4+T/32;
 float v=0;
 #pragma unroll 4
 for(int i=W;i<512;i+=32){
  float4 a=w[r*512+i],b=x[i];
  v+=a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;
 }
 v=sum(v);if(!W)y[r]=v;
}
K rms(float* x,const float* w,float* out,const float* add){
 x+=Y*2048;out+=Y*2048;if(add)add+=Y*2048;
 float a[8],s=0;
 #pragma unroll
 for(int j=0;j<8;j++){
  int i=T+256*j;
  a[j]=x[i]+(add?add[i]:0.f);
  if(add)x[i]=a[j];
  s+=a[j]*a[j];
 }
 float inv=rsqrtf(red(s)/2048.f+1e-6f);
 #pragma unroll
 for(int j=0;j<8;j++){int i=T+256*j;out[i]=a[j]*inv*w[i];}
}
K residual(float* x,const float* v){int i=B*256+T;x[i]+=v[i];}
K embed(const float* in,float* x,float* pos){int i=B*256+T;x[i]=in[i];if(!i)*pos=in[2048];}
K gated(float* x,const float* u){int i=B*256+T;x[i]=silu(x[i])*u[i];}
K shared_add(float* x,const float* y,const float* score){
 int i=(Y*8+B)*256+T;x[i]+=y[i]*sig(score[Y]);
}
// Select eight experts and normalize their probabilities. Resolve ties by lower index.
K route(const float* logits,float* out){
 __shared__ float w[8],chosen[8];
 __shared__ float maxima[8];
 __shared__ int ids[8];
 float v=logits[T+Y*256];out+=16*Y;
 for(int i=0;i<8;i++){
  float top=mx(v);
  int lane=__ffs(__ballot_sync(FULL,top==v))-1;
  if(!W){maxima[T/32]=top;ids[T/32]=T+lane;}
  __syncthreads();
  if(!T){
   int k=0;for(int j=1;j<8;j++)if(maxima[j]>maxima[k])k=j;
   chosen[i]=ids[k];w[i]=maxima[k];
  }
  __syncthreads();
  if(T==(int)chosen[i])v=-1e30f;
 }
 if(T<8){
  float z=0;for(int j=0;j<8;j++)z+=__expf(w[j]-w[0]);
  out[T]=chosen[T];out[T+8]=__expf(w[T]-w[0])/z;
 }
}
// Depthwise causal convolution and gated delta rule. GGUF tiles the value
// heads in two groups, so value head h reads key head h modulo 16.
K conv(float* qkv,const float* w,float* history){
 int i=B*256+T;
 float a=history[i],b=history[i+8192],c=history[i+16384],d=qkv[i];
 history[i]=b;history[i+8192]=c;history[i+16384]=d;
 float4 f=((const float4*)w)[i];
 qkv[i]=silu(f.x*a+f.y*b+f.z*c+f.w*d);
}
K l2(float* qkv){
 int i=Y*8192+B*128+T;float v=qkv[i];
 float s=rsqrtf(red(v*v)+1e-6f);
 qkv[i]=v*s*(B<16?0.08838834764831845f:1.f);
}
K delta(float* state,const float* qkv,const float* a,const float* dt,const float* alpha,const float* beta,float* out){
 int h=B/16, m=h%16, r=(B%16)*8+T/32;
 float g=__expf(a[h]*softplus(alpha[h]+dt[h]));
 float b=sig(beta[h]);
 float4* p=(float4*)(state+(h*128+r)*128);
 float4 v=p[W],q=((const float4*)(qkv+m*128))[W],k=((const float4*)(qkv+2048+m*128))[W];
 v.x*=g;v.y*=g;v.z*=g;v.w*=g;
 float d=sum(k.x*v.x+k.y*v.y+k.z*v.z+k.w*v.w);
 float u=b*(qkv[4096+h*128+r]-d);
 v.x+=k.x*u;v.y+=k.y*u;v.z+=k.z*u;v.w+=k.w*u;p[W]=v;
 float z=sum(q.x*v.x+q.y*v.y+q.z*v.z+q.w*v.w);
 if(!W)out[h*128+r]=z;
}
K gated_norm(float* x,const float* w,const float* gate){
 int i=Y*4096+B*128+T;
 float a=x[i];x[i]=a*rsqrtf(red(a*a)/128.f+1e-6f)*w[T]*silu(gate[i]);
}
// Full attention uses 64 rotary dimensions of each 256-wide head.
K heads(const float* pos,const float* qw,const float* kw,const float* qg,const float* k,const float* v,float* q,u16* cache){
 int t=(int)*pos+Y,h=B<16?B:B-16;
 qg+=Y*8192;k+=Y*512;v+=Y*512;q+=Y*4096;
 float a=(B<16?qg[h*512+T]:k[h*256+T]);
 a*=rsqrtf(red(a*a)/256.f+1e-6f)*(B<16?qw[T]:kw[T]);
 __shared__ float tile[64];
 if(T<64)tile[T]=a;
 __syncthreads();
 if(T<64){
  float s,c;__sincosf(t*__powf(1e7f,-(T%32)/32.f),&s,&c);
  a=a*c+(T<32?-s:s)*tile[T^32];
 }
 if(B<16)q[h*256+T]=a;
 else{int i=t*1024+h*256+T;cache[i]=hf(a);cache[i+512]=hf(v[h*256+T]);}
}
D int attn_row(const int* selected,int token,int i,int visible,bool indexed){
 if(!indexed)return i;
 int pool=i<2048?selected[token*512+i/4]:visible/4;
 return pool*4+i%4;
}
template<bool Sparse> D void attn_impl(const int* selected,const float* pos,const float* q,const u16* kv,float* partial){
 // Y flattens [token, head]. Decode only supplies the first 16 rows.
 int visible=(int)*pos+Y/16+1;
 bool indexed=Sparse && visible/4>512;
 int first=B*64,end=min((indexed?2048+visible%4:visible)-first,64);
 if(end<=0)return;
 __shared__ float score[64];
 float v[8];
 #pragma unroll
 for(int i=0;i<8;i++)v[i]=q[Y*256+i*32+W];
 for(int j=T/32;j<64;j+=4){
  float a=-1e30f;
  if(j<end){
   int k=attn_row(selected,Y/16,first+j,visible,indexed)*1024+((Y%16)/8)*256;
   a=0;
   #pragma unroll
   for(int i=0;i<8;i++)a+=fp(kv[k+i*32+W])*v[i];
   a=sum(a)*0.0625f;
  }
  if(!W)score[j]=a;
 }
 __syncthreads();
 float peak=mx(fmaxf(score[W],score[W+32]));
 __syncthreads();
 if(T<64)score[T]=__expf(score[T]-peak);
 __syncthreads();
 float z=sum(score[W]+score[W+32]);
 float a=0,b=0;
 #pragma unroll 4
 for(int j=0;j<end;j++){
  int p=attn_row(selected,Y/16,first+j,visible,indexed)*1024+512+((Y%16)/8)*256+T;
  a+=score[j]*fp(kv[p]);b+=score[j]*fp(kv[p+128]);
 }
 float* out=partial+(Y*gridDim.x+B)*258;
 out[T]=a;out[T+128]=b;if(!T){out[256]=peak;out[257]=z;}
}
template<bool Sparse> D void merge_impl(const float* pos,const float* partial,const float* qg,float* out,int tiles){
 int visible=(int)*pos+B/16+1;
 int n=((Sparse && visible/4>512?2048+visible%4:visible)+63)/64;
 const float* a=partial+B*tiles*258;
 float peak=-1e30f;
 for(int i=0;i<n;i++)peak=fmaxf(peak,a[i*258+256]);
 float z=0,v=0;
 for(int i=0;i<n;i++){
  float s=__expf(a[i*258+256]-peak);
  z+=s*a[i*258+257];v+=s*a[i*258+T];
 }
 out[B*256+T]=v/z*sig(qg[B*512+256+T]);
}
K attention(const float* pos,const float* q,const u16* kv,float* partial){
 attn_impl<false>(nullptr,pos,q,kv,partial);
}
K merge(const float* pos,const float* partial,const float* qg,float* out,int tiles){
 merge_impl<false>(pos,partial,qg,out,tiles);
}
// Routed expert rows stay in their native GGUF layout. Each warp consumes
// one output row. Adjacent lanes follow the packed 32-value groups.
template<int Kind>
D float matrow(const u8* weights,const float* x,int cols,int row){
 constexpr int Bytes=Kind==12?144:Kind==13?176:210;
 const u8* p=weights+row*(cols/256)*Bytes;
 float v=0;
 #pragma unroll 1
 for(int b=0;b<cols/256;b++,p+=Bytes){
  if(Kind==14){
   float d=fp(*(const u16*)(p+208));
   #pragma unroll
   for(int j=0;j<8;j++){
    int m=j/4,k=j%4;
    int l=(p[m*64+(k%2)*32+W]>>(4*(k/2)))&15;
    int h=(p[128+m*32+W]>>(2*k))&3;
    float a=d*((const signed char*)p)[192+j*2+W/16];
    v+=x[b*256+j*32+W]*(a*(l+16*h-32));
   }
  }else{
   float d=fp(*(const u16*)p),z=fp(*(const u16*)(p+2));
   const u8* a=p+4;
   int hi=Kind==13?p[16+W]:0;
   #pragma unroll
   for(int j=0;j<8;j++){
    int sc=j<4?a[j]&63:(a[j+4]&15)|((a[j-4]>>6)<<4);
    int mn=j<4?a[j+4]&63:(a[j+4]>>4)|((a[j]>>6)<<4);
    int lo=(p[Bytes-128+(j/2)*32+W]>>((j%2)*4))&15;
    int q=lo+((hi>>j)&1)*16;
    v+=x[b*256+j*32+W]*(d*sc*q-z*mn);
   }
  }
 }
 return sum(v);
}
template<int Kind> D void expert(const u8* w,const float* x,const float* ids,float* out,int cols){
 int rows=1048576/cols;
 // Y flattens [token, rank]. Gate and up share the token input.
 int r=B*4+T/32,id=(int)ids[(Y/8)*16+Y%8];
 float v=matrow<Kind>(w,x+(cols==512?Y*512:(Y/8)*2048),cols,id*rows+r);
 if(!W)out[Y*rows+r]=v;
}
#define EXP(KIND) K ex##KIND(const u8* w,const float* x,const float* ids,float* out,int cols){expert<KIND>(w,x,ids,out,cols);}
EXP(12)
EXP(13)
EXP(14)
K add_experts(float* x,const float* experts,const float* ids){
 x+=2048*Y;experts+=16384*Y;ids+=16*Y;
 int i=B*256+T;float v=0;
 #pragma unroll
 for(int h=0;h<8;h++)v+=ids[h+8]*experts[2048*h+i];
 x[i]+=v;
}
K argmax(const float* x,float* result,int n){
 __shared__ int ix[32];
 __shared__ float peak[32];
 float v=-1e30f;int id=0;
 for(int i=T;i<n;i+=1024)if(x[i]>v){v=x[i];id=i;}
 float top=mx(v);int l=__ffs(__ballot_sync(FULL,v==top))-1;
 int k=__shfl_sync(FULL,id,l);
 if(!W){ix[T/32]=k;peak[T/32]=top;}
 __syncthreads();
 if(!T){
  int a=0;for(int j=1;j<32;j++)if(peak[j]>peak[a])a=j;
  result[0]=ix[a];result[1]=peak[a];
 }
}

K shared_gate(const float* w,const float* x,float* out){
 float v=0;
 #pragma unroll
 for(int i=T;i<2048;i+=256)v+=w[i]*x[i+2048*Y];
 v=red(v);if(!T)out[Y]=v;
}

// Decode reads one key/value tile for all eight query heads in its group.
// Use the same reduction order and partial layout as the scalar kernel.
template<int NT,int Unroll>
D void grouped_tile(const float* pos,const float* q,const u16* cache,float* tmp){
 constexpr int N=256;
 int end=(int)*pos+1,base=B*64;
 if(base>=end)return;
 int len=min(64,end-base);
 __shared__ float logits[8][64];
 float x[8][8];
 #pragma unroll
 for(int h=0;h<8;h++){
  #pragma unroll
  for(int m=0;m<8;m++)x[h][m]=q[(Y*8+h)*N+m*32+W];
 }
 #pragma unroll 1
 for(int j=T/32;j<64;j+=NT/32){
  float scores[8]={};
  if(j<len){
   int p=((base+j)*4+Y)*N;
   #pragma unroll
   for(int m=0;m<8;m++){
    float k=fp(cache[p+m*32+W]);
    #pragma unroll
    for(int h=0;h<8;h++)scores[h]+=x[h][m]*k;
   }
  }
  #pragma unroll
  for(int h=0;h<8;h++){
   float v=sum(scores[h]);
   if(!W)logits[h][j]=j<len?v*0.0625f:-1e30f;
  }
 }
 __syncthreads();
 for(int h=T/32;h<8;h+=NT/32){
  float a=logits[h][W],b=logits[h][W+32],peak=mx(fmaxf(a,b));
  a=__expf(a-peak);b=__expf(b-peak);
  logits[h][W]=a;logits[h][W+32]=b;
  float z=sum(a+b);
  float* part=tmp+((Y*8+h)*gridDim.x+B)*(N+2);
  if(!W){part[N]=peak;part[N+1]=z;}
 }
 __syncthreads();
 // In the optimized variant two warps cover a tile. Each lane loads four columns, then reuses
 // those values for the eight query heads before advancing to the next key.
 float acc[8][256/NT]={};
 #pragma unroll Unroll
 for(int j=0;j<len;j++){
  const u16* v=cache+((base+j)*4+2+Y)*N;
  #pragma unroll
  for(int i=0;i<256/NT;i++){
   float a=fp(v[T+i*NT]);
   #pragma unroll
   for(int h=0;h<8;h++)acc[h][i]+=logits[h][j]*a;
  }
 }
 #pragma unroll
 for(int h=0;h<8;h++){
  float* p=tmp+((Y*8+h)*gridDim.x+B)*(N+2);
  #pragma unroll
  for(int i=0;i<256/NT;i++)p[T+i*NT]=acc[h][i];
 }
}

K grouped(const float* pos,const float* q,const u16* cache,float* tmp){
 grouped_tile<64,16>(pos,q,cache,tmp);
}
// Baseline for paired decode measurements. Same key/value and partial layouts.
K grouped256(const float* pos,const float* q,const u16* cache,float* tmp){
 grouped_tile<256,4>(pos,q,cache,tmp);
}

// Split each head over independent column strips and keep the tile summation order.
K merge_long(const float* pos,const float* partial,const float* qg,float* out,int tiles){
 constexpr int NT=64;
 int n=(int)*pos/64+1,head=B/(256/NT),col=(B*NT+T)%256;
 const float* a=partial+head*tiles*258;
 float peak=-1e30f;
 #pragma unroll 4
 for(int i=T;i<n;i+=NT)peak=fmaxf(peak,a[i*258+256]);
 peak=mx(peak);
 __shared__ float top[NT/32];
 if(!W)top[T/32]=peak;
 __syncthreads();
 peak=mx(W<NT/32?top[W]:-1e30f);
 float z=0,v=0;
 #pragma unroll 16
 for(int i=0;i<n;i++){
  float s=__expf(a[i*258+256]-peak);
  z+=s*a[i*258+257];v+=s*a[i*258+col];
 }
 out[head*256+col]=v/z*sig(qg[head*512+256+col]);
}

// Exact counterpart to expert::quant_block on the CPU. One block per 256
// activations. Keep divisions correctly rounded even with fast math enabled.
K hot_quant(const float* x,signed char* bytes){
 __shared__ float peaks[8];
 int i=B*256+T;
 float v=x[i],m=mx(fabsf(v));
 if(!W)peaks[T/32]=m;
 __syncthreads();
 float a=mx(W<8?peaks[W]:0.f);
 int q=a>0?__float2int_rn(__fmul_rn(v,__fdiv_rn(127.f,a))):0;
 bytes[i]=q;
 float s=sum(float(q));
 if(!W)((int*)(bytes+2048))[i/32]=(int)s;
 if(!T)((float*)(bytes+2304))[B]=__fdiv_rn(a,127.f);
}

// Each selected Q4_K expert has 512 gate and 512 up rows. Lanes sum
// signed integer dots over a 256-element block before applying its scales.
// Explicit FP32 rounding matches the AVX2 accumulator, including the order
// in which the eight blocks of each output row are combined.
K hot_rows(const u8* const* table,const float* ids,const int4* q,float* result){
 const u8* w=table[(int)ids[Y]];
 if(!w)return;
 const int row=B*4+T/32;
 int j=W%8;
 float total=0;
 #pragma unroll
 for(int k=0;k<8;k+=4){
  int b=k+W/8;
  const u8* p=w+(row*8+b)*144;
  const u8* a=p+4;
  int sc=j<4?a[j]&63:(a[j+4]&15)|((a[j-4]>>6)<<4);
  int mn=j<4?a[j+4]&63:(a[j+4]>>4)|((a[j]>>6)<<4);
  const int4* lo=(const int4*)(p+16+32*(j/2));
  int d=0;
  #pragma unroll
  for(int z=0;z<2;z++){
   int4 l=lo[z],x=q[(b*8+j)*2+z];
   int sh=(j%2)*4;
   d=dp((l.x>>sh)&0x0f0f0f0f,x.x,d);
   d=dp((l.y>>sh)&0x0f0f0f0f,x.y,d);
   d=dp((l.z>>sh)&0x0f0f0f0f,x.z,d);
   d=dp((l.w>>sh)&0x0f0f0f0f,x.w,d);
  }
  d*=sc;
  int bias=((const int*)(q+128))[b*8+j]*mn;
  #pragma unroll
  for(int t=4;t;t>>=1){
   d+=__shfl_xor_sync(FULL,d,t,8);
   bias+=__shfl_xor_sync(FULL,bias,t,8);
  }
  float v=__fsub_rn(__fmul_rn(float(d),fp(*(const u16*)p)),
                    __fmul_rn(float(bias),fp(*(const u16*)(p+2))));
  v=__fmul_rn(v,((const float*)(q+144))[b]);
  #pragma unroll
  for(int t=0;t<4;t++)total=__fadd_rn(total,__shfl_sync(FULL,v,t*8));
 }
 if(!W)result[Y*1024+row]=total;
}
