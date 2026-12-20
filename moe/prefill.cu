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

// Sixteen successive tokens and eight query heads share one tile of keys
// or values. Keep scores in FP32 and reuse the buffer across query slices.
template<int Mode,int R,int C,int S,int Q,int Tile>
D void product(int offset0,int count,const float* q,const u16* cache,float* output,int pitch){
 constexpr int NT=Q*Tile/(R*C), N=256, Step=1024;
 static_assert(Q==64 || Q==128, "query tile size");
 __shared__ __align__(16) float left[S][Q],right[S][Tile];
 const int h=Y%2,tok=Y/2*(Q/8),end=offset0+min(count,tok+Q/8);
 int tile=Mode==0?B:B%(N/Tile);
 int start=Mode==0?0:B/(N/Tile)*Step;
 if((Mode==0?B*Tile:start)>=end)return;
 int row=T/(Tile/C)*4,col=T%(Tile/C)*4;
 float acc[R][C]={};
 int stop=Mode==0?N:min(start+Step,end);
 #pragma unroll 1
 for(int k=start;k<stop;k+=S){
  __syncthreads();
  #pragma unroll
  for(int i=T;i<Q*S/4;i+=NT){
   int r=i/(S/4),l=(i%(S/4))*4;
   int qi=(tok+r/8)*16+h*8+r%8;
   int offset=(Mode==0?qi*N:(Y*Q+r)*pitch)+k+l;
   float4 u=tok+r/8<count?*(const float4*)(q+offset):make_float4(0,0,0,0);
   int rr=r^((l/4)*8);
   left[l][rr]=u.x;left[l+1][rr]=u.y;left[l+2][rr]=u.z;left[l+3][rr]=u.w;
  }
  #pragma unroll
  for(int i=T;i<Tile*S/4;i+=NT){
   if(Mode==0){
    int r=i/(S/4),l=(i%(S/4))*4;
    int pos=tile*Tile+r;
    ushort4 a=pos<end?*(const ushort4*)(cache+((pos*4+h)*N+k+l)):make_ushort4(0,0,0,0);
    int rr=r^((l/4)*8);
    right[l][rr]=fp(a.x);right[l+1][rr]=fp(a.y);right[l+2][rr]=fp(a.z);right[l+3][rr]=fp(a.w);
   }else{
   int r=i%(Tile/4)*4, l=i/(Tile/4);
   int pos=k+l,idx=(pos*4+h+2)*N+tile*Tile+r;
   ushort4 a=pos<end?*(const ushort4*)(cache+idx):make_ushort4(0,0,0,0);
   right[l][r]=fp(a.x);right[l][r+1]=fp(a.y);right[l][r+2]=fp(a.z);right[l][r+3]=fp(a.w);}
  }
  __syncthreads();
  #pragma unroll
  for(int l=0;l<S;l++){
   #pragma unroll
   for(int i=0;i<R;i++){
    int r=row+i%4+(i/4)*Q/(R/4);
    #pragma unroll
    for(int j=0;j<C;j++){
     int c=col+j%4+(j/4)*Tile/(C/4);
     acc[i][j]+=left[l][r^((l/4)*8)]*right[l][Mode==0?c^((l/4)*8):c];
    }
   }
  }
 }
 #pragma unroll
 for(int i=0;i<R;i++){
  int r=row+i%4+(i/4)*Q/(R/4),qi=(tok+r/8)*16+h*8+r%8;
  #pragma unroll
  for(int j=0;j<C;j++){
   int c=tile*Tile+col+j%4+(j/4)*Tile/(C/4);
   if(Mode==0){
    int pos=offset0+tok+r/8;
    output[(Y*Q+r)*pitch+c]=c<=pos?acc[i][j]*0.0625f:-1e30f;
   }else output[(qi*(pitch/Step)+start/Step)*256+c]=acc[i][j];
  }
 }
}

K scores(int off,int count,const float* q,const u16* w,float* y,int p){product<0,8,8,8,128,128>(off,count,q,w,y,p);}
K values(int off,int count,const float* q,const u16* w,float* y,int p){product<1,8,8,8,128,128>(off,count,q,w,y,p);}
K normalize(int off,int count,float* scores,int pitch){
 constexpr int Threads=1024;
 const int end=off+min(count,(B/256+1)*16);
 const int len=((end+127)/128)*128;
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
 z=1.f/red(z);
 #pragma unroll 4
 for(int i=T;i<len;i+=Threads)x[i]=__expf(x[i]-peak)*z;
}

K combine(int off,int count,const float* tmp,float* out,int pitch,const float* gate){
 int end=off+min(count,(B/256+1)*16);
 const float* a=tmp+B*(pitch/1024)*256;
 float v=0;
 #pragma unroll 8
 for(int i=0;i<(end+1023)/1024;i++)v+=a[i*256+T];
 out[B*256+T]=v*sig(gate[B*512+256+T]);
}
