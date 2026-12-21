// Qwen4 experimental kernels. Compiled after moe.cu, separate from Cyber's cubin.
// Grid y is the token inside a contiguous chunk. Use 256 threads except for the warp-per-row projections.
// x and gamma use stream-major order within a token.
K q4_stream_norm(const float* x,const float* gamma,float* out){
    int base=Y*8192+B*2048; // grid.x = 4
    float a[8],sq=0;
    #pragma unroll
    for(int j=0;j<8;j++){
        a[j]=x[base+T+j*256];
        sq+=a[j]*a[j];
    }
    float r=rsqrtf(red(sq)/2048.f+1e-6f);
    #pragma unroll
    for(int j=0;j<8;j++){
        int i=T+j*256;
        out[base+i]=a[j]*r*gamma[B*2048+i];
    }
}

// A single warp owns each scale, just as in qact. Decode can pack
// a value directly from a register before the following projection.
D void q4_store_q8(signed char* packed,int n,int i,float v){
    float d=mx(fabsf(v))/127.f;
    packed[i]=d>0?__float2int_rn(v/d):0;
    if(!W)((float*)(packed+n))[i/32]=d;
}

// After the combined 8192->260 projection, leave four injection weights
// ready for the residual add. The final head uses only 256 projection rows.
K q4_hc_low(const float* projected,float* low,float* inject){
    int base=Y*(inject?260:256);
    low[Y*256+T]=silu(projected[base+T]*0.25f);
    if(inject && T<4) inject[4*Y+T]=2.f*sig(projected[base+256+T]*0.25f);
}

K q4_low_packed(const float* projected,signed char* packed,float* inject){
    q4_store_q8(packed,256,T,silu(projected[T]*0.25f));
    if(inject && T<4)inject[T]=2.f*sig(projected[256+T]*0.25f);
}

D float q4_mix_value(const float* normalized,const float* gate){
    int i=B*256+T; // grid.x = 8
    float s=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int k=Y*8192+j*2048+i;
        s+=normalized[k]*sig(gate[k]);
    }
    return s*0.25f;
}
K q4_hc_mix(const float* normalized,const float* gate,float* mixed){
    mixed[Y*2048+B*256+T]=q4_mix_value(normalized,gate);
}
K q4_mix_packed(const float* normalized,const float* gate,float* mixed,signed char* packed){
    int i=B*256+T;
    float v=q4_mix_value(normalized,gate);
    mixed[i]=v;
    q4_store_q8(packed,2048,i,v);
}
K q4_hc_add(float* residual,const float* out,const float* inject){
    int i=B*256+T; // grid.x = 8
    float v=out[Y*2048+i];
    #pragma unroll
    for(int j=0;j<4;j++) residual[Y*8192+j*2048+i]+=v*inject[Y*4+j];
}

// Finish a single FFN in register order: routed sum, shared expert,
// then the four residual updates. No temporary zero fill on GPU layers.
K q4_finish_ffn(float* streams,const float* input,const float* ex,const float* ids,
                const float* shared,const float* score,const float* inject){
    int i=B*256+T;
    float v=0;
    if(ex){
        #pragma unroll
        for(int h=0;h<8;h++)v+=ids[h+8]*ex[2048*h+i];
    }else v=input[i];
    v+=shared[i]*sig(*score);
    #pragma unroll
    for(int j=0;j<4;j++)streams[j*2048+i]+=v*inject[j];
}

// Both projected key and hidden query have already undergone stream RMSNorm.
// Produce the gated value and the normalized input to the dilated convolution.
K q4_ple_gate(const float* key,const float* query,const float* value,
              const float* gamma,float* gated,float* normalized){
    int base=Y*8192+B*2048; // grid.x = 4
    float dot=0;
    #pragma unroll
    for(int j=0;j<8;j++){
        int k=base+T+256*j;
        dot+=key[k]*query[k];
    }
    float s=red(dot)*rsqrtf(2048.f);
    float gate=sig(s==0.f?0.f:copysignf(sqrtf(fmaxf(fabsf(s),1e-6f)),s));
    float a[8],sq=0;
    #pragma unroll
    for(int j=0;j<8;j++){
        a[j]=gate*value[Y*2048+T+256*j];
        sq+=a[j]*a[j];
    }
    float r=rsqrtf(red(sq)/2048.f+1e-6f);
    #pragma unroll
    for(int j=0;j<8;j++){
        int i=T+j*256;
        gated[base+i]=a[j];
        normalized[base+i]=a[j]*r*gamma[B*2048+i];
    }
}

// padded = [9 rows of saved history | normalized chunk]. The host must
// retain the last nine rows only after the committed prefix is known.
K q4_ple_conv(float* hidden,const float* gated,const float* padded,const u16* weights){
    int i=B*256+T; // grid.x = 32
    float v=0;
    #pragma unroll
    for(int j=0;j<4;j++) v+=fp(weights[i*4+j])*padded[(Y+3*j)*8192+i];
    int k=Y*8192+i;
    hidden[k]+=gated[k]+silu(v);
}

// QSA score tile. Query [token,4,128] and pooled keys [block,128] are
// normalized and rotated. One warp per pool. Do not read future KV cells.
// Launch grid.x=ceil(tile/8). Select up to 512 full blocks across tiles,
// then include the unfinished causal tail independently.
D void q4_scores(const float* query,const float* pooled,float* scores,
                 int first_token,int first_pool,int tile){
    int col=B*8+T/32;
    if(col>=tile)return;
    int pool=first_pool+col;
    if(pool>=(first_token+Y+1)/4){
        if(!W)scores[Y*tile+col]=-1.e30f;
        return;
    }
    float dots[4]={};
    #pragma unroll
    for(int j=0;j<4;j++){
        int i=W+32*j;
        float k=pooled[pool*128+i];
        #pragma unroll
        for(int h=0;h<4;h++)dots[h]+=k*query[Y*512+h*128+i];
    }
    float score=0;
    #pragma unroll
    for(int h=0;h<4;h++)score+=fmaxf(0.f,sum(dots[h]));
    if(!W)scores[Y*tile+col]=score*rsqrtf(128.f);
}

K q4_index_score(const float* q,const float* k,float* scores,int off,int pool,int tile){
    q4_scores(q,k,scores,off,pool,tile);
}
K qsa_score(const float* pos,const float* q,const float* k,float* scores,int stride){
    int n=((int)*pos+Y+1)/4;
    if(n<=512 || B*8+T/32>=n)return;
    q4_scores(q,k,scores,(int)*pos,0,stride);
}
K qsa_attention(const float* pos,const float* q,const u16* kv,float* partial,const int* ids){
    attn_impl<true>(ids,pos,q,kv,partial);
}
K qsa_merge(const float* pos,const float* partial,const float* qg,float* out,int tiles){
    merge_impl<true>(pos,partial,qg,out,tiles);
}
// One warp per BF16 projection row. PLE is only applied at layer 1.
K q4_bf16(const u16* weights,const float* x,float* y){
    int row=B*4+T/32;
    x+=Y*2048;y+=Y*gridDim.x*4;
    float v=0;
    for(int i=W;i<2048;i+=32)
        v+=__uint_as_float(((unsigned)weights[row*2048+i])<<16)*x[i];
    v=sum(v);
    if(!W)y[row]=v;
}
K q4_head(const u8* weights,const float* x,float* y){
    int row=B*4+T/32;
    float v=matrow<14>(weights,x,2048,row);
    if(!W)y[row]=v;
}
K q4_expand(const float* input,float* streams,float* pos){
    int i=B*256+T;
    streams[i]=input[i%2048];
    if(!i)*pos=input[2048];
}

// Qwen4's recurrent output gate is sigmoid. Qwen3.5 uses SiLU here.
K q4_gated_packed(const float* x,const float* w,const float* gate,signed char* packed){
    int i=B*128+T;
    float a=x[i];
    float v=a*rsqrtf(red(a*a)/128.f+1e-6f)*w[T]*sig(gate[i]);
    q4_store_q8(packed,4096,i,v);
}
K q4_gated_norm(float* x,const float* w,const float* gate){
    int i=Y*4096+B*128+T;
    float a=x[i];
    x[i]=a*rsqrtf(red(a*a)/128.f+1e-6f)*w[T]*sig(gate[i]);
}

// Preserve every Q6_K value and half scale. Each lane reads its eight
// signed weights in one int2. For each block, group even scales for lanes
// 0..15, then odd scales for lanes 16..31. The staging source is chunked.
K q4_pack_head(const u8* src, u8* dst, int blocks, int offset, int count){
    int b=B*8+T/32;
    if(b>=count)return;
    const u8* p=src+b*210;
    int r=b+offset;
    #pragma unroll
    for(int j=0;j<8;j++){
        int m=j/4,k=j%4;
        int lo=(p[m*64+(k%2)*32+W]>>(4*(k/2)))&15;
        int hi=(p[128+m*32+W]>>(2*k))&3;
        dst[(r*32+W)*8+j]=lo+16*hi-32;
    }
    if(W<16)dst[blocks*256+16*r+(W%2)*8+W/2]=p[192+W];
    if(W<2)dst[blocks*272+2*r+W]=p[208+W];
}

// Transpose Q6_K into two coalesced planes (32 + 16 bits per lane).
// The sign bit is flipped once at load time, so extracting each signed
// six-bit field needs no per-token zero point adjustment. No padding.
K q4_pack_six(const u8* src,u8* dst,int blocks,int offset,int count){
    int b=B*8+T/32;
    if(b>=count)return;
    const u8* p=src+b*210;
    int r=b+offset;
    unsigned long long fields=0;
    #pragma unroll
    for(int j=0;j<8;j++){
        int m=j/4,k=j%4;
        int lo=(p[m*64+(k%2)*32+W]>>(4*(k/2)))&15;
        int hi=(p[128+m*32+W]>>(2*k))&3;
        fields|=(unsigned long long)((lo+16*hi)^32)<<(6*j);
    }
    ((unsigned*)dst)[r*32+W]=(unsigned)fields;
    ((u16*)(dst+blocks*128))[r*32+W]=(u16)(fields>>32);
    if(W<16)dst[blocks*192+16*r+(W%2)*8+W/2]=p[192+W];
    if(W<2)dst[blocks*208+2*r+W]=p[208+W];
}
K q4_six_head(const unsigned* __restrict__ vals,const float* __restrict__ x,
              float* out,int blocks){
    int row=B*4+T/32;
    float v=0;
    #pragma unroll 1
    for(int b=0;b<8;b++){
        int r=row*8+b;
        unsigned a=vals[r*32+W];
        unsigned hi=((const u16*)(vals+blocks*32))[r*32+W];
        unsigned tail=(hi<<2)|(a>>30);
        int2 sc=((const int2*)(vals+blocks*48))[2*r+W/16];
        float d=fp(((const u16*)(vals+blocks*52))[r]);
        #pragma unroll
        for(int j=0;j<8;j++){
            unsigned bits=j<5?a:tail;
            int q=(int)(bits<<(26-6*(j%5)))>>26;
            int s=(signed char)((j<4?sc.x:sc.y)>>((j%4)*8));
            v+=x[b*256+j*32+W]*((d*s)*q);
        }
    }
    v=sum(v);
    if(!W)out[row]=v;
}

// Same accumulation order as q4_head. Inputs and dot products stay FP32.
K q4_fast_head(const int2* __restrict__ vals,const float* __restrict__ x,
               float* out,int blocks){
    int row=B*4+T/32;
    float v=0;
    #pragma unroll 1
    for(int b=0;b<8;b++){
        int r=row*8+b;
        int2 a=vals[r*32+W];
        int2 sc=vals[blocks*32+2*r+W/16];
        float d=fp(((const u16*)(vals+blocks*34))[r]);
        #pragma unroll
        for(int j=0;j<8;j++){
            int q=(signed char)((j<4?a.x:a.y)>>((j%4)*8));
            int s=(signed char)((j<4?sc.x:sc.y)>>((j%4)*8));
            v+=x[b*256+j*32+W]*((d*s)*q);
        }
    }
    v=sum(v);
    if(!W)out[row]=v;
}


// Four rows by eight tokens per eight lanes. All Qwen4 projection sizes
// are multiples of four rows. Reuse weights across tokens and activations
// across rows, preserving mv8's lane assignments and reduction order.
// Duplicate the last valid input on a short tile, but never write padding.
K q4_mm8(const int4* __restrict__ w,const int4* __restrict__ x,
         float* out,int n,int m,int count){
    constexpr int R=4,A=8;
    int row0=(B*blockDim.x+T)/8*R,l=T%8,first=Y*A;
    if(row0>=m)return;
    const u16* d=(const u16*)(w+n*m/16);
    float v[A][R]={};
    for(int i=l;i<n/32;i+=8){
        int4 a[R],b[R];float scale[R];
        #pragma unroll
        for(int r=0;r<R;r++){
           int p=(row0+r)*(n/32)+i;
           a[r]=w[p*2];b[r]=w[p*2+1];scale[r]=fp(d[p]);
        }
        #pragma unroll
        for(int j=0;j<A;j++){
            const int4* t=x+min(first+j,count-1)*(n*5/64);
            int4 c=t[i*2],e=t[i*2+1];
            float z=((const float2*)(t+n/16))[i].x;
            #pragma unroll
            for(int r=0;r<R;r++){
                int s=dp(a[r].x,c.x,0);s=dp(a[r].y,c.y,s);s=dp(a[r].z,c.z,s);s=dp(a[r].w,c.w,s);
                s=dp(b[r].x,e.x,s);s=dp(b[r].y,e.y,s);s=dp(b[r].z,e.z,s);s=dp(b[r].w,e.w,s);
                v[j][r]+=s*scale[r]*z;
            }
        }
    }
    #pragma unroll
    for(int j=0;j<A;j++){
      #pragma unroll
      for(int r=0;r<R;r++){
        #pragma unroll
        for(int i=4;i;i/=2)v[j][r]+=__shfl_xor_sync(FULL,v[j][r],i,8);
        if(!l && first+j<count)out[(first+j)*m+row0+r]=v[j][r];
      }
    }
}

K q4_expand_rows(const float* input,float* streams){
    int i=B*256+T;
    streams[Y*8192+i]=input[Y*2048+i%2048];
}

// Qwen4 fuses both projections. Give the causal scans the same contiguous
// QKV, gate and beta/alpha arrays consumed by the original scan kernels.
K q4_split(const float* fused,const float* ba,float* qkv,float* gate,
            float* beta,float* alpha){
    int i=B*256+T;
    if(i<8192)qkv[Y*8192+i]=fused[Y*12288+i];
    else gate[Y*4096+i-8192]=fused[Y*12288+i];
    if(i<32){
        beta[Y*32+i]=ba[Y*64+i];
        alpha[Y*32+i]=ba[Y*64+i+32];
    }
}

// Native Qwen4 sparse attention, one contiguous sequence. Keep an
// unrotated tail across chunks. A completed pool uses its first position.
D float qsa_norm(float x,const float* gamma,int position){
    x*=rsqrtf(red(x*x)/128.f+1e-6f)*gamma[T];
    __shared__ float pair[64];
    if(T<64)pair[T]=x;
    __syncthreads();
    if(T<64){
        float s,c;__sincosf(position*__powf(1e7f,-(T%32)/32.f),&s,&c);
        x=x*c+(T<32?-s:s)*pair[T^32];
    }
    return x;
}
K qsa_query(const float* pos,float* q,const float* gamma){
    int p=(Y*4+B)*128+T;
    q[p]=qsa_norm(q[p],gamma,(int)*pos+Y);
}
K qsa_pool(const float* pos,const float* raw,const float* tail,const float* gamma,float* pooled){
    int off=(int)*pos, last=off+Y;
    if(last%4!=3)return;
    float v=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int t=Y-3+j;
        v+=(t<0?tail[(3+t)*128+T]:raw[t*128+T]);
    }
    pooled[(last/4)*128+T]=qsa_norm(v*0.25f,gamma,last-3);
}
K qsa_tail(const float* pos,const float* raw,float* tail,int count){
    int n=((int)*pos+count)%4;
    float v[3];
    #pragma unroll
    for(int j=0;j<3;j++){
        int t=count-3+j;
        v[j]=j<3-n?0.f:(t<0?tail[(3+t)*128+T]:raw[t*128+T]);
    }
    #pragma unroll
    for(int j=0;j<3;j++)tail[j*128+T]=v[j];
}

// Scores are nonnegative floats. Find the exact 512th highest bit
// pattern by radix selection, then compact in chronological order.
// Resolve ties by lower pool number. One 512-thread block per query.
K qsa_choose(const float* pos,const unsigned* scores,int stride,int* selected){
    int n=((int)*pos+B+1)/4;
    if(n<=512)return;
    scores+=B*stride;selected+=B*512;
    __shared__ int hist[256],rank,above[1024],equal[1024];
    __shared__ unsigned prefix;
    if(!T){rank=512;prefix=0;}
    __syncthreads();
    unsigned mask=0;
    #pragma unroll 1
    for(int shift=24;shift>=0;shift-=8){
        if(T<256)hist[T]=0;
        __syncthreads();
        unsigned key=prefix;
        for(int i=T;i<n;i+=512){
            unsigned a=scores[i];
            if((a&mask)==key)atomicAdd(&hist[(a>>shift)&255],1);
        }
        __syncthreads();
        if(!T){
            int r=rank;
            for(int j=255;j>=0;j--){
                if(r<=hist[j]){prefix|=(unsigned)j<<shift;break;}
                r-=hist[j];
            }
            rank=r;
        }
        mask|=255u<<shift;
        __syncthreads();
    }
    unsigned threshold=prefix;
    int words=(n+31)/32;
    // Each thread reads one or two stripes of 32. Vectorize the scan
    // across the block with warp ballots and prefix sums of warp counts.
    __shared__ int groups[32],ties[32];
    for(int i=T;i<words;i+=512){
        unsigned a=0,e=0;
        for(int j=0;j<32 && i*32+j<n;j++){
            unsigned x=scores[i*32+j];
            if(x>threshold)a|=1u<<j;
            if(x==threshold)e|=1u<<j;
        }
        above[i]=a;equal[i]=e;
    }
    __syncthreads();
    int g[2],e[2];
    #pragma unroll
    for(int k=0;k<2;k++){
        int i=T+512*k;
        int a=i<words?__popc(above[i]):0,b=i<words?__popc(equal[i]):0;
        int x=a,y=b;
        #pragma unroll
        for(int j=1;j<32;j*=2){
            int u=__shfl_up_sync(FULL,x,j),v=__shfl_up_sync(FULL,y,j);
            if(W>=j){x+=u;y+=v;}
        }
        if(W==31){groups[i/32]=x;ties[i/32]=y;}
        g[k]=x-a;e[k]=y-b;
    }
    __syncthreads();
    if(T<32){
        int x=groups[T],y=ties[T];
        #pragma unroll
        for(int j=1;j<32;j*=2){
            int u=__shfl_up_sync(FULL,x,j),v=__shfl_up_sync(FULL,y,j);
            if(W>=j){x+=u;y+=v;}
        }
        groups[T]=x;ties[T]=y;
    }
    __syncthreads();
    #pragma unroll
    for(int k=0;k<2;k++){
        int i=T+512*k;
        if(i<words){
            int prev=i/32-1;
            int a=g[k]+(prev>=0?groups[prev]:0);
            int b=e[k]+(prev>=0?ties[prev]:0);
            int slot=a+min(b,rank);
            unsigned hits=above[i],t=equal[i];
            for(int r=rank-b;r>0 && t;r--){hits|=t&-t;t&=t-1;}
            while(hits){selected[slot++]=i*32+__ffs(hits)-1;hits&=hits-1;}
        }
    }
}
