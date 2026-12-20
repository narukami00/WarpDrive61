// Layer-major prefill. The convolution and delta rule advance only real tokens.
K scan_conv(float* x,const float* w,float* history,int count){
 int i=B*256+T;
 float a=history[i],b=history[i+8192],c=history[i+16384];
 float4 f=((const float4*)w)[i];
 for(int j=0;j<count;j++,x+=8192){
  float d=x[i];
  x[i]=silu(f.x*a+f.y*b+f.z*c+f.w*d);
  a=b;b=c;c=d;
 }
 history[i]=a;history[i+8192]=b;history[i+16384]=c;
}
K scan_delta(float* state,const float* qkv,const float* a,const float* dt,const float* alpha,const float* beta,float* out,int count){
 int h=B/16, m=h%16, r=(B%16)*8+T/32;
 float4* p=(float4*)(state+(h*128+r)*128);
 float4 v=p[W];
 for(int i=0;i<count;i++,alpha+=32,beta+=32,qkv+=8192,out+=4096){
 float g=__expf(a[h]*softplus(alpha[h]+dt[h]));
 float b=sig(beta[h]);
 float4 q=((const float4*)(qkv+m*128))[W],k=((const float4*)(qkv+2048+m*128))[W];
 v.x*=g;v.y*=g;v.z*=g;v.w*=g;
 float d=sum(k.x*v.x+k.y*v.y+k.z*v.z+k.w*v.w);
 float u=b*(qkv[4096+h*128+r]-d);
 v.x+=k.x*u;v.y+=k.y*u;v.z+=k.z*u;v.w+=k.w*u;
 float z=sum(q.x*v.x+q.y*v.y+q.z*v.z+q.w*v.w);
 if(!W)out[h*128+r]=z;
 }
 p[W]=v;
}

// One scale and dequantized sum per 32 values. Aligned rows contain
// n quantized bytes and n/32 float2 pairs.
K quant_rows(const float* x,signed char* y,int n){
 int i=Y*256+T;
 float v=x[B*n+i],a=mx(fabsf(v))/127.f;
 int q=a>0?__float2int_rn(v/a):0;
 y+=B*(n+n/4);y[i]=q;
 float s=sum(float(q));
 if(!W)((float2*)(y+n))[i/32]=make_float2(a,a*s);
}

// One queue per expert. Each token selects eight distinct experts.
// Slot numbers retain both the original token index and the top-k rank.
K enqueue(const float* ids,int* queues,int* counts,int count){
 int slot=B*256+T;if(slot>=8*count)return;
 int e=(int)ids[slot/8*16+slot%8];
 queues[e*count+atomicAdd(&counts[e],1)]=slot;
}
K make_tiles(const int* counts,int* tiles){
 int n=counts[T];
 int base=atomicAdd(tiles,(n+31)/32);
 for(int i=0;i<n;i+=32)tiles[1+base+i/32]=(i<<8)|T;
}

// Q6_K blocks start at two-byte boundaries.
D int read32(const u8* p){const u16* a=(const u16*)p;return a[0]|(a[1]<<16);}
template<int Bits>
D int4 expand(int4 v,const int4* high,int j){
 int4 hi=Bits==13?*high:make_int4(0,0,0,0);
 #define UNPACK(f) (((v.f>>(4*(j%2)))&0x0f0f0f0f)|(((hi.f>>j)&0x01010101)<<4))
 return make_int4(UNPACK(x),UNPACK(y),UNPACK(z),UNPACK(w));
 #undef UNPACK
}

// 64 output rows per block. The dense variant handles 64 tokens, and the
// routed variants consume up to 32 selections of a single expert.
template<int Bits,int R,int C,int G>
__device__ void vecmul(const u8* __restrict__ w,const int* __restrict__ x,float* out,int rows,int n,int count,const int* queues,const int* counts,const int* tiles) {
 constexpr int M=64,A=Bits==8?64:32, NT=M*A/(R*C);
 __shared__ __align__(16) int weights[G][8*M+32/G], acts[G][8*A+32/G];
 __shared__ float2 ws[G][M+16/G], xs[G][A+16/G];
 const int row=T%(M/R), col=T/(M/R);
 int e=0,start=Y*A,valid=count-start;
 if(Bits!=8){
  if(Y>=*tiles)return;
  int tile=tiles[Y+1];e=tile&255;start=tile>>8;valid=counts[e]-start;
 }
 __shared__ int slots[A];
 if(T<A)slots[T]=T>=valid?0:Bits==8?start+T:queues[e*count+start+T];
 float acc[C][R]={};
 const int ri=row*(4),ci=col*(4);
 for(int k=0;k<n/32;k+=G){
  __syncthreads();
  #pragma unroll
  for(int a=T;a<M*G;a+=NT){
   int r=a/G,g=a%G,i=k+g;
   int p=((e*rows+B*M+r)*(n/32))+i;
   int4 l,h;
   if(Bits==8){
    l=((const int4*)w)[2*p];h=((const int4*)w)[2*p+1];
    ws[g][r]=make_float2(fp(((const u16*)(w+n*rows))[p]),0);
   }else if(Bits==14){
    const u8* b=w+(p/8)*210;
    int j=i%8,m=j/4,z=j%4;
    const u8* a=b+m*64+(z%2)*32;
    const u8* u=b+128+m*32;
    int q[8];
    #pragma unroll
    for(int t=0;t<8;t++){
     int lo=read32(a+4*t),hi=read32(u+4*t);
     int f=((lo>>(4*(z/2)))&0x0f0f0f0f)|(((hi>>(2*z))&0x03030303)<<4);
     q[t]=(f+0x60606060)^0x80808080;
    }
    l=make_int4(q[0],q[1],q[2],q[3]);h=make_int4(q[4],q[5],q[6],q[7]);
    float d=fp(*(const u16*)(b+208));
    const signed char* sc=(const signed char*)(b+192+2*j);
    ws[g][r]=make_float2(d*sc[0],d*sc[1]);
   }else{
    constexpr int Bytes=Bits==12?144:176;
    const u8* b=w+p/8*Bytes;
    const u8* a=b+4;
    int j=i%8;
    int sc=j<4?a[j]&63:(a[j+4]&15)|((a[j-4]>>6)<<4);
    int mn=j<4?a[j+4]&63:(a[j+4]>>4)|((a[j]>>6)<<4);
    ws[g][r]=make_float2(fp(*(const u16*)b)*sc,-fp(*(const u16*)(b+2))*mn);
    const int4* lo=(const int4*)(b+Bytes-128+(j/2)*32);
    const int4* hi=(const int4*)(b+16);
    l=expand<Bits>(lo[0],hi,j);h=expand<Bits>(lo[1],hi+1,j);
   }
   weights[g][(0)*M+r]=l.x;weights[g][(1)*M+r]=l.y;weights[g][(2)*M+r]=l.z;weights[g][(3)*M+r]=l.w;
   weights[g][(4)*M+r]=h.x;weights[g][(5)*M+r]=h.y;weights[g][(6)*M+r]=h.z;weights[g][(7)*M+r]=h.w;
  }
  #pragma unroll
  for(int a=T;a<A*G;a+=NT){
   int r=a/G,g=a%G,i=k+g;
   int slot=slots[r];
   const int* t=x+(Bits!=8 && n==2048?slot/8:slot)*(n*5/16);
   int4 u=((const int4*)t)[i*2], v=((const int4*)t)[i*2+1];
   xs[g][r]=((const float2*)(t+n/4))[i];
   acts[g][(0)*A+r]=u.x;acts[g][(1)*A+r]=u.y;acts[g][(2)*A+r]=u.z;acts[g][(3)*A+r]=u.w;
   acts[g][(4)*A+r]=v.x;acts[g][(5)*A+r]=v.y;acts[g][(6)*A+r]=v.z;acts[g][(7)*A+r]=v.w;
  }
  __syncthreads();
  #pragma unroll 1
  for(int g=0;g<G;g++){
   #pragma unroll
   for(int part=0;part<(Bits!=14?1:2);part++){
    int d[C][R]={};
    #pragma unroll
    for(int l=0;l<(Bits!=14?8:4);l++){
     #pragma unroll
     for(int j=0;j<C;j++){
      int b=acts[g][(part*4+l)*A+ci+(j%4+(j/4)*(A/C)*4)];
      #pragma unroll
      for(int i=0;i<R;i++)d[j][i]=dp(weights[g][(part*4+l)*M+ri+(i%4+(i/4)*(M/R)*4)],b,d[j][i]);
     }
    }
    #pragma unroll
    for(int j=0;j<C;j++){
     float2 b=xs[g][ci+(j%4+(j/4)*(A/C)*4)];
     #pragma unroll
     for(int i=0;i<R;i++){
      float2 a=ws[g][ri+(i%4+(i/4)*(M/R)*4)];
      if(Bits==8)acc[j][i]+=a.x*b.x*d[j][i];
      else if(Bits!=14)acc[j][i]=__fmaf_rn(a.x*b.x,float(d[j][i]),__fmaf_rn(a.y,b.y,acc[j][i]));
      else acc[j][i]+=(part?a.y:a.x)*b.x*d[j][i];
     }
    }
   }
  }
 }
 #pragma unroll
 for(int j=0;j<C;j++){
  int a=ci+j%4+(j/4)*(A/C)*4;
  if(a<valid){
   #pragma unroll
   for(int i=0;i<R;i++)out[slots[a]*rows+B*M+ri+i%4+(i/4)*(M/R)*4]=acc[j][i];
  }
 }
}
K mm8(const u8* w,const int* x,float* y,int m,int n,int batch){
 vecmul<8,4,8,4>(w,x,y,m,n,batch,nullptr,nullptr,nullptr);
}
#define ROUTED(KIND) K mm##KIND(const u8* w,const int* x,float* y,int m,int n,int batch,const int* q,const int* c,const int* t){vecmul<KIND,4,4,4>(w,x,y,m,n,batch,q,c,t);}
ROUTED(12)
ROUTED(13)
ROUTED(14)

// Pack queries and keys into dimension-major strips. This scratch view is
// rebuilt per layer. The persistent FP16 cache stays token-major for decode.
template<bool Keys,class V>
D void transpose(const V* src,V* dst,int count){
 __shared__ V block[32][33];
 int h=Y%2,base=(Y/2)*128+(B/8)*32,dim=(B%8)*32;
 #pragma unroll
 for(int i=T/32;i<32;i+=8){
  int r=base+i;
  int t=Keys?r:r/8;
  int p=Keys?(t*4+h)*256:((t*16+h*8+r%8)*256);
  block[i][W]=t<count?src[p+dim+W]:0;
 }
 __syncthreads();
 #pragma unroll
 for(int i=T/32;i<32;i+=8){
  dst[(Y*256+dim+i)*128+base%128+W]=block[W][i];
 }
}
K pack_keys(const u16* src,u16* dst,int n){transpose<true>(src,dst,n);}
K pack_queries(const float* src,float* dst,int n){transpose<false>(src,dst,n);}

// 16 positions x 8 heads share a tile of 128 keys or value columns.
// Mode 0 computes Q K^T. Mode 1 multiplies softmax scores by V.
// Each thread computes four 4x4 blocks in FP32.
template<int Mode,bool Transposed>
D void tiled(int off,int count,const float* __restrict__ x,const u16* __restrict__ kv,float* __restrict__ y,int pitch,const float2* stats) {
 constexpr int S=8;
 const int h=Y%2,tok=Y/2*16,end=off+min(count,tok+16);
 const int start=Mode==0?0:B/2*1024;
 const int tile=Mode==0?B:B%2;
 if((Mode==0?B*128:start)>=end)return;
 const int stop=Mode==0?256:min(start+1024,end);
 const float2 stat=Mode==0?make_float2(0,1):stats[Y*128+T/2];
 const int row=T/16*4,col=T%16*4;
 __shared__ __align__(16) float left[2][8][128],right[2][8][128];
 float acc[8][8]={};
 for(int k=start,i=0;k<stop;k+=S,i++){
  // The barrier below also retires all reads from the previous page.
  const int page=i%2;
  float4 u;
  int r=T/2,l=T%2*4;
  int a=T%32*4,d=T/32;
  if(Mode==0){
    u=*(const float4*)(x+(Y*256+k+d)*128+a);
  }else{
    int idx=(Y*128+r)*pitch+k+l;
    u=tok+r/8<count?*(const float4*)(x+idx):make_float4(0,0,0,0);
  }
  ushort4 v;
  if(Mode==1){
   v=k+d<end?*(const ushort4*)(kv+((k+d)*4+h+2)*256+tile*128+a):make_ushort4(0,0,0,0);
  }else if(Transposed){
   v=*(const ushort4*)(kv+(((tile*2+h)*256+k+d)*128+a));
  }else{
   int p=tile*128+r;
   v=p<end?*(const ushort4*)(kv+(p*4+h)*256+k+l):make_ushort4(0,0,0,0);
  }
  // Normalize as scores enter shared memory, saving one full read and write.
  if(Mode==1){
   u.x=__expf(u.x-stat.x)*stat.y;u.y=__expf(u.y-stat.x)*stat.y;
   u.z=__expf(u.z-stat.x)*stat.y;u.w=__expf(u.w-stat.x)*stat.y;
  }
  int rr=r^(l*2);
  if(Mode==0){
    *(float4*)(&left[page][d][a])=u;
  }else{
    left[page][l][rr]=u.x;left[page][l+1][rr]=u.y;
    left[page][l+2][rr]=u.z;left[page][l+3][rr]=u.w;
  }
  if(Mode==1 || Transposed){
   *(float4*)(&right[page][d][a])=make_float4(fp(v.x),fp(v.y),fp(v.z),fp(v.w));
  }else{
   right[page][l][rr]=fp(v.x);right[page][l+1][rr]=fp(v.y);
   right[page][l+2][rr]=fp(v.z);right[page][l+3][rr]=fp(v.w);
  }
  __syncthreads();
  #pragma unroll
  for(int z=0;z<8;z++){
   #pragma unroll
   for(int ii=0;ii<8;ii++){
    int rr=row+ii%4+ii/4*64;
    #pragma unroll
    for(int jj=0;jj<8;jj++){
     int c=col+jj%4+jj/4*64;
     acc[ii][jj]+=left[page][z][(Mode==0)?rr:rr^((z/4)*8)]*
                  right[page][z][Mode==1||Transposed?c:c^((z/4)*8)];
    }
   }
  }
 }
 #pragma unroll
 for(int i=0;i<8;i++){
  // One half warp owns each row. Append its peak to the score plane
  // so the row reduction does not need a second pass through the logits.
  float row_peak=-1e30f;
  int r=row+i%4+i/4*64, qi=(tok+r/8)*16+h*8+r%8;
  #pragma unroll
  for(int j=0;j<8;j++){
   int c=tile*128+col+j%4+j/4*64;
   if(Mode==0){
    float val=c<=off+tok+r/8?acc[i][j]*0.0625f:-1e30f;
    y[(Y*128+r)*pitch+c]=val;
    row_peak=fmaxf(row_peak,val);
   }
   else y[(qi*(pitch/1024)+start/1024)*256+c]=acc[i][j];
  }
  if(Mode==0){
   #pragma unroll
   for(int q=8;q;q>>=1)row_peak=fmaxf(row_peak,__shfl_xor_sync(FULL,row_peak,q,16));
   if(T%16==0)y[gridDim.y*128*pitch+(Y*128+r)*(pitch/128)+B]=row_peak;
  }
 }
}
K scores(int off,int n,const float* q,const u16* k,float* y,int pitch){
 tiled<0,true>(off,n,q,k,y,pitch,nullptr);
}
K direct_scores(int off,int n,const float* q,const u16* k,float* y,int pitch){
 tiled<0,false>(off,n,q,k,y,pitch,nullptr);
}
K values(int off,int n,const float* x,const u16* kv,float* y,int pitch,const float2* stats){
 tiled<1,false>(off,n,x,kv,y,pitch,stats);
}
// At most 1024 tiles per row at the 131072-position limit.
K stats(int off,int count,const float* scores,int pitch,float2* out){
 constexpr int Threads=1024;
 const int end=off+min(count,(B/256+1)*16);
 const int len=((end+127)/128)*128;
 const float* x=scores+B*pitch;
 __shared__ float mxs[Threads/32];
 const float* maxima=scores+gridDim.x*pitch+B*(pitch/128);
 float peak=T<len/128?maxima[T]:-1e30f;
 peak=mx(peak);if(!W)mxs[T/32]=peak;
 __syncthreads();
 peak=mx(W<Threads/32?mxs[W]:-1e30f);
 float z=0;
 #pragma unroll 4
 for(int i=T;i<len;i+=Threads)z+=__expf(x[i]-peak);
 z=1.f/red(z);
 if(!T)out[B]=make_float2(peak,z);
}

K combine(int off,int count,const float* tmp,float* out,int pitch,const float* gate){
 int end=off+min(count,(B/256+1)*16);
 const float* a=tmp+B*(pitch/1024)*256;
 float v=0;
 #pragma unroll 8
 for(int i=0;i<(end+1023)/1024;i++)v+=a[i*256+T];
 out[B*256+T]=v*sig(gate[B*512+256+T]);
}
