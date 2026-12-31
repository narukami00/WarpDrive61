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

// Multi-token warp Q8_0 packing matching quant_rows (stride = n + n/4 bytes per row).
D void q4_store_q8_row(signed char* packed,int n,int row,int i,float v){
    float d=mx(fabsf(v))/127.f;
    signed char* y=packed+(size_t)row*(n+n/4);
    y[i]=d>0?__float2int_rn(v/d):0;
    if(!W)((float2*)(y+n))[i/32]=make_float2(d,0.f);
}
K q4_stream_norm_packed_rows(const float* __restrict__ x,const float* __restrict__ gamma,
                             float* __restrict__ out,signed char* __restrict__ packed){
    int base=Y*8192+B*2048;
    float a[8],sq=0;
    #pragma unroll
    for(int j=0;j<8;j++){
        a[j]=x[base+T+j*256];
        sq+=a[j]*a[j];
    }
    float r=rsqrtf(red(sq)/2048.f+1e-6f);
    #pragma unroll
    for(int j=0;j<8;j++){
        int i=B*2048+T+j*256;
        float v=a[j]*r*gamma[i];
        out[Y*8192+i]=v;
        q4_store_q8_row(packed,8192,Y,i,v);
    }
}
K q4_low_packed_rows(const float* __restrict__ projected,signed char* __restrict__ packed,
                     float* __restrict__ inject){
    int base=Y*(inject?260:256);
    q4_store_q8_row(packed,256,Y,T,silu(projected[base+T]*0.25f));
    if(inject && T<4)inject[4*Y+T]=2.f*sig(projected[base+256+T]*0.25f);
}
K q4_gated_packed_rows(const float* __restrict__ x,const float* __restrict__ w,
                       const float* __restrict__ gate,signed char* __restrict__ packed){
    int i=B*128+T;
    int off=Y*4096+i;
    float a=x[off];
    float v=a*rsqrtf(red(a*a)/128.f+1e-6f)*w[T]*sig(gate[off]);
    q4_store_q8_row(packed,4096,Y,i,v);
}
K q4_shared_pack_rows(const float* __restrict__ w,const float* __restrict__ x,float* __restrict__ share,
                      const float* __restrict__ eg,const float* __restrict__ eu,signed char* __restrict__ packed){
    if(B==2){
        float v=0.f;
        #pragma unroll
        for(int i=T;i<2048;i+=256)v+=w[i]*x[Y*2048+i];
        v=red(v);if(!T)share[Y]=v;
    }else{
        int i=B*256+T;
        int off=Y*512+i;
        q4_store_q8_row(packed,512,Y,i,silu(eg[off])*eu[off]);
    }
}

// Multi-token warp-per-row 8192 -> 260/256 hyper-connection down projection (65 blocks x 128T).
// 4 rows/block keeps smem <= 16 KiB for A=4 (3 blocks/SM on sm_61). Exact 8-lane order (0 differing bits).
template<int A>
D void q4_hc_down8_rows_impl(const int4* __restrict__ w,const int4* __restrict__ x,
                             float* __restrict__ y,int m,int count){
    __shared__ float partial[A][4][256];
    const int row=B*4+T/32;
    const int first=Y*A;
    const u16* d=(const u16*)(w+(size_t)512*m);
    if(row<m){
        #pragma unroll
        for(int i=W;i<256;i+=32){
            int p=row*256+i;
            int4 a=__ldg(w+p*2),b=__ldg(w+p*2+1);
            float wd=fp(__ldg(d+p));
            #pragma unroll
            for(int j=0;j<A;j++){
                const int4* t=x+(size_t)min(first+j,count-1)*640;
                int4 c=__ldg(t+i*2),e=__ldg(t+i*2+1);
                int s=dp(a.x,c.x,0);s=dp(a.y,c.y,s);s=dp(a.z,c.z,s);s=dp(a.w,c.w,s);
                s=dp(b.x,e.x,s);s=dp(b.y,e.y,s);s=dp(b.z,e.z,s);s=dp(b.w,e.w,s);
                partial[j][T/32][i]=s*wd;
            }
        }
    }
    __syncthreads();
    int r=B*4+T/8,l=T%8;
    if(T<32 && r<m){
        #pragma unroll
        for(int j=0;j<A;j++){
            const int4* t=x+(size_t)min(first+j,count-1)*640;
            const float2* sc=(const float2*)(t+512);
            float v=0;
            #pragma unroll
            for(int i=l;i<256;i+=8)v+=partial[j][T/8][i]*__ldg(sc+i).x;
            #pragma unroll
            for(int i=4;i;i/=2)v+=__shfl_xor_sync(FULL,v,i,8);
            if(!l && first+j<count)y[(first+j)*m+r]=v;
        }
    }
}
K q4_hc_down8_t2(const int4* __restrict__ w,const int4* __restrict__ x,float* __restrict__ y,int m,int count){
    q4_hc_down8_rows_impl<2>(w,x,y,m,count);
}
K q4_hc_down8_t3(const int4* __restrict__ w,const int4* __restrict__ x,float* __restrict__ y,int m,int count){
    q4_hc_down8_rows_impl<3>(w,x,y,m,count);
}
K q4_hc_down8_t4(const int4* __restrict__ w,const int4* __restrict__ x,float* __restrict__ y,int m,int count){
    q4_hc_down8_rows_impl<4>(w,x,y,m,count);
}
K q4_hc_down8_t5(const int4* __restrict__ w,const int4* __restrict__ x,float* __restrict__ y,int m,int count){
    q4_hc_down8_rows_impl<5>(w,x,y,m,count);
}
K q4_hc_down8_t6(const int4* __restrict__ w,const int4* __restrict__ x,float* __restrict__ y,int m,int count){
    q4_hc_down8_rows_impl<6>(w,x,y,m,count);
}

// For the narrow 8192 -> 260/256 hyper-connection, mv8 has barely
// one CTA per SM. Compute the integer products with a warp per row,
// then combine them in the original eight-lane floating-point order.
// One 256-thread block processes eight rows. The last four rows in
// the 260-row projection still take part in the barrier.
K q4_hc_down8(const int4* __restrict__ w,const int4* __restrict__ x,
              float* y,int n,int m){
    __shared__ float partial[8][256];
    int row=B*8+T/32;
    const float* scale=(const float*)(x+512);
    const u16* d=(const u16*)(w+512*m);
    if(row<m){
        #pragma unroll
        for(int i=W;i<256;i+=32){
            int p=row*256+i;
            int4 a=w[p*2],b=w[p*2+1],c=x[i*2],e=x[i*2+1];
            int s=dp(a.x,c.x,0);s=dp(a.y,c.y,s);s=dp(a.z,c.z,s);s=dp(a.w,c.w,s);
            s=dp(b.x,e.x,s);s=dp(b.y,e.y,s);s=dp(b.z,e.z,s);s=dp(b.w,e.w,s);
            partial[T/32][i]=s*fp(d[p]);
        }
    }
    __syncthreads();
    int r=B*8+T/8,l=T%8;
    if(T<64 && r<m){
        float v=0;
        #pragma unroll
        for(int i=l;i<256;i+=8)v+=partial[T/8][i]*scale[i];
        #pragma unroll
        for(int i=4;i;i/=2)v+=__shfl_xor_sync(FULL,v,i,8);
        if(!l)y[r]=v;
    }
}

// Shorter unroll for bandwidth-bound, large Q8 projections on sm_61.
K q4_mv8_pair(const int4* __restrict__ w,const int4* __restrict__ x,float* y,int n,int m){
    int row=(B*128+T)/8,l=T%8;
    if(row>=m)return;
    const float* scale=(const float*)(x+n/16);
    const u16* d=(const u16*)(w+n*m/16);
    float v=0;
    #pragma unroll 2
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

// A shared activation feeds two or three independent Q8_0 projections.
// Each CTA belongs to exactly one matrix. Rows, eight-lane reductions and
// half scales retain the mv8 layout. No weight concatenation or repacking.
K q4_multi_mv8(const int4* x,
               const int4* a,float* ya,int ma,
               const int4* b,float* yb,int mb,
               const int4* c,float* yc,int mc){
    int row=B*16+T/8, lane=T%8;
    const int4* w=a;
    float* y=ya;
    int rows=ma;
    if(row>=ma){
        row-=ma;
        w=b;y=yb;rows=mb;
        if(row>=mb){row-=mb;w=c;y=yc;rows=mc;}
    }
    if(row>=rows)return;
    const float* scale=(const float*)(x+128);
    const u16* d=(const u16*)(w+rows*128);
    float v=0.f;
    #pragma unroll 4
    for(int i=lane;i<64;i+=8){
        int p=row*64+i;
        int4 l=w[p*2],r=w[p*2+1],u=x[i*2],t=x[i*2+1];
        int s=dp(l.x,u.x,0);s=dp(l.y,u.y,s);s=dp(l.z,u.z,s);s=dp(l.w,u.w,s);
        s=dp(r.x,t.x,s);s=dp(r.y,t.y,s);s=dp(r.z,t.z,s);s=dp(r.w,t.w,s);
        v+=s*fp(d[p])*scale[i];
    }
    #pragma unroll
    for(int i=4;i;i/=2)v+=__shfl_xor_sync(FULL,v,i,8);
    if(!lane)y[row]=v;
}

// Each 128-thread block owns one complete head, retaining the original
// L2 reduction order for Q and K. V only needs the depthwise convolution.
K q4_conv_l2(float* qkv,const float4* w,float* history){
    int i=B*128+T;
    float a=history[i],b=history[i+8192],c=history[i+16384],d=qkv[i];
    history[i]=b;history[i+8192]=c;history[i+16384]=d;
    float4 f=w[i];
    float v=silu(f.x*a+f.y*b+f.z*c+f.w*d);
    if(B<32){
        float s=rsqrtf(red(v*v)+1e-6f);
        v=v*s*(B<16?0.08838834764831845f:1.f);
    }
    qkv[i]=v;
}

// Compute the gate scalar in a separate CTA of the same launch. The
// other two CTAs pack the activated rows for the shared down projection.
K q4_shared_pack(const float* w,const float* x,float* share,
                 const float* eg,const float* eu,signed char* packed){
    if(B==2){
        float v=0.f;
        #pragma unroll
        for(int i=T;i<2048;i+=256)v+=w[i]*x[i];
        v=red(v);if(!T)share[0]=v;
    }else{
        int i=B*256+T;
        q4_store_q8(packed,512,i,silu(eg[i])*eu[i]);
    }
}

// Fused stream RMSNorm + Q8_0 activation packing for decode (grid.x = 4, 256 threads).
// Preserves exact q4_stream_norm output and qact warp quantization.
K q4_stream_norm_packed(const float* __restrict__ x,const float* __restrict__ gamma,
                        float* __restrict__ out,signed char* __restrict__ packed){
    int base=B*2048;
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
        float v=a[j]*r*gamma[base+i];
        out[base+i]=v;
        q4_store_q8(packed,8192,base+i,v);
    }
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
K q4_mix_packed_rows(const float* __restrict__ normalized,const float* __restrict__ gate,
                     float* __restrict__ mixed,signed char* __restrict__ packed){
    int i=B*256+T;
    float v=q4_mix_value(normalized,gate);
    mixed[Y*2048+i]=v;
    q4_store_q8_row(packed,2048,Y,i,v);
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
// Vectorized 4-pool-per-warp single-token QSA scorer for long context (50K-120K).
// Reuses query[4][128] in 16 registers across 4 consecutive pools with exact W+32*j
// lane order (0 differing bits vs qsa_score).
K q4_qsa_score4(const float* pos,const float* __restrict__ q,const float* __restrict__ k,
                float* __restrict__ scores,int stride){
    int n=((int)*pos+1)/4;
    int col0=(B*8+T/32)*4;
    if(n<=512 || col0>=n)return;
    float qv[4][4];
    #pragma unroll
    for(int h=0;h<4;h++){
        #pragma unroll
        for(int j=0;j<4;j++)qv[h][j]=__ldg(q+h*128+W+32*j);
    }
    int valid=min(4,n-col0);
    float dots[4][4]={};
    #pragma unroll
    for(int j=0;j<4;j++){
        int off=W+32*j;
        float kv[4];
        #pragma unroll
        for(int c=0;c<4;c++)kv[c]=(c<valid)?__ldg(k+(size_t)(col0+c)*128+off):0.f;
        #pragma unroll
        for(int c=0;c<4;c++)
            #pragma unroll
            for(int h=0;h<4;h++)dots[c][h]+=kv[c]*qv[h][j];
    }
    #pragma unroll
    for(int c=0;c<4;c++){
        if(c<valid){
            float sc=0;
            #pragma unroll
            for(int h=0;h<4;h++)sc+=fmaxf(0.f,sum(dots[c][h]));
            if(!W)scores[col0+c]=sc*rsqrtf(128.f);
        }
    }
}
// Prefill only. Each warp reuses 4 pooled keys for up to 4 queries.
// Keep the original per-lane FMA sequence, warp sum and head order.
K qsa_score_tile(const float* pos,const float* q,const float* k,float* scores,int stride,int count){
    int col=(B*8+T/32)*4, row=Y*4;
    int first=(int)*pos;
    int last=(first+min(row+4,count))/4;
    if(last<=512 || col>=last)return;
    float key[4][4];
    #pragma unroll
    for(int c=0;c<4;c++){
        #pragma unroll
        for(int j=0;j<4;j++)
            key[c][j]=col+c<last?k[(col+c)*128+W+32*j]:0.f;
    }
    #pragma unroll 1
    for(int r=row;r<min(row+4,count);r++){
        int visible=(first+r+1)/4;
        if(visible<=512 || col>=visible)continue;
        float value[4]={};
        #pragma unroll
        for(int h=0;h<4;h++){
            float dots[4]={};
            #pragma unroll
            for(int j=0;j<4;j++){
                float x=q[r*512+h*128+W+32*j];
                #pragma unroll
                for(int c=0;c<4;c++)dots[c]+=key[c][j]*x;
            }
            #pragma unroll
            for(int c=0;c<4;c++)value[c]+=fmaxf(0.f,sum(dots[c]));
        }
        #pragma unroll
        for(int c=0;c<4;c++)
            if(!W && col+c<visible)scores[r*stride+col+c]=value[c]*rsqrtf(128.f);
    }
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
// A warp produces an 8-token by 8-output tile. Each input is reused
// for eight outputs and each BF16 weight for eight tokens. PLE has
// exactly 8192 or 2048 output rows, both divisible by 32.
K q4_bf16_rows(const u16* __restrict__ weights,const float* __restrict__ x,
              float* y,int count){
    constexpr int A=8,R=8;
    int row=(B*4+T/32)*R,first=Y*A;
    float a[A][R]={};
    #pragma unroll 1
    for(int i=W;i<2048;i+=32){
        float v[R];
        #pragma unroll
        for(int r=0;r<R;r++)v[r]=__uint_as_float(((unsigned)weights[(row+r)*2048+i])<<16);
        #pragma unroll
        for(int j=0;j<A;j++){
            float xi=x[min(first+j,count-1)*2048+i];
            #pragma unroll
            for(int r=0;r<R;r++)a[j][r]+=v[r]*xi;
        }
    }
    #pragma unroll
    for(int j=0;j<A;j++){
        #pragma unroll
        for(int r=0;r<R;r++){
            float v=sum(a[j][r]);
            if(!W && first+j<count)y[(first+j)*gridDim.x*4*R+row+r]=v;
        }
    }
}
K q4_head(const u8* weights,const float* x,float* y){
    int row=B*4+T/32;
    float v=matrow<14>(weights,x,2048,row);
    if(!W)y[row]=v;
}
K q4_expand(const float* input,float* streams,float* pos){
    int i=B*256+T;
    streams[i]=input[i%2048];
    if(!i){pos[0]=input[2048];pos[1]=input[2049];}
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


// Four rows by A tokens (A=4 or A=8) per eight lanes. All Qwen4 projection sizes
// are multiples of four rows. Reuse weights across tokens and activations across rows,
// preserving mv8's exact lane assignments and reduction order (0 differing bits).
template<int A>
D void q4_mm8_impl(const int4* __restrict__ w,const int4* __restrict__ x,
                   float* out,int n,int m,int count){
    constexpr int R=4;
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
K q4_mm8(const int4* __restrict__ w,const int4* __restrict__ x,
         float* out,int n,int m,int count){
    q4_mm8_impl<8>(w,x,out,n,m,count);
}
K q4_mm8_t7(const int4* __restrict__ w,const int4* __restrict__ x,
            float* out,int n,int m,int count){
    q4_mm8_impl<7>(w,x,out,n,m,count);
}
K q4_mm8_t6(const int4* __restrict__ w,const int4* __restrict__ x,
            float* out,int n,int m,int count){
    q4_mm8_impl<6>(w,x,out,n,m,count);
}
K q4_mm8_t5(const int4* __restrict__ w,const int4* __restrict__ x,
            float* out,int n,int m,int count){
    q4_mm8_impl<5>(w,x,out,n,m,count);
}
K q4_mm8_t4(const int4* __restrict__ w,const int4* __restrict__ x,
            float* out,int n,int m,int count){
    q4_mm8_impl<4>(w,x,out,n,m,count);
}
K q4_mm8_t3(const int4* __restrict__ w,const int4* __restrict__ x,
            float* out,int n,int m,int count){
    q4_mm8_impl<3>(w,x,out,n,m,count);
}
K q4_mm8_t2(const int4* __restrict__ w,const int4* __restrict__ x,
            float* out,int n,int m,int count){
    q4_mm8_impl<2>(w,x,out,n,m,count);
}

// 1-row-per-8-lanes (16 rows/block, ~24 regs/thread) Q8 GEMM for small-K verify (n=2..4).
// Keeps 100% SM occupancy on sm_61 with __ldg + unroll-2 while reading weights once across A tokens.
// Preserves mv8/q4_mm8 exact lane assignments and reduction order (0 differing bits).
template<int A>
D void q4_mm8_narrow_impl(const int4* __restrict__ w,const int4* __restrict__ x,
                          float* out,int n,int m,int count){
    int row=(B*blockDim.x+T)/8,l=T%8,first=Y*A;
    if(row>=m)return;
    const u16* d=(const u16*)(w+(size_t)n*m/16);
    float v[A]={};
    #pragma unroll 2
    for(int i=l;i<n/32;i+=8){
        int p=row*(n/32)+i;
        int4 a=__ldg(w+p*2),b=__ldg(w+p*2+1);
        float scale=fp(__ldg(d+p));
        #pragma unroll
        for(int j=0;j<A;j++){
            const int4* t=x+min(first+j,count-1)*(n*5/64);
            int4 c=__ldg(t+i*2),e=__ldg(t+i*2+1);
            float z=__ldg((const float2*)(t+n/16)+i).x;
            int s=dp(a.x,c.x,0);s=dp(a.y,c.y,s);s=dp(a.z,c.z,s);s=dp(a.w,c.w,s);
            s=dp(b.x,e.x,s);s=dp(b.y,e.y,s);s=dp(b.z,e.z,s);s=dp(b.w,e.w,s);
            v[j]+=s*scale*z;
        }
    }
    #pragma unroll
    for(int j=0;j<A;j++){
        #pragma unroll
        for(int i=4;i;i/=2)v[j]+=__shfl_xor_sync(FULL,v[j],i,8);
        if(!l && first+j<count)out[(first+j)*m+row]=v[j];
    }
}
K q4_mm8_s7(const int4* __restrict__ w,const int4* __restrict__ x,
            float* out,int n,int m,int count){
    q4_mm8_narrow_impl<7>(w,x,out,n,m,count);
}
K q4_mm8_s6(const int4* __restrict__ w,const int4* __restrict__ x,
            float* out,int n,int m,int count){
    q4_mm8_narrow_impl<6>(w,x,out,n,m,count);
}
K q4_mm8_s5(const int4* __restrict__ w,const int4* __restrict__ x,
            float* out,int n,int m,int count){
    q4_mm8_narrow_impl<5>(w,x,out,n,m,count);
}
K q4_mm8_s4(const int4* __restrict__ w,const int4* __restrict__ x,
            float* out,int n,int m,int count){
    q4_mm8_narrow_impl<4>(w,x,out,n,m,count);
}
K q4_mm8_s3(const int4* __restrict__ w,const int4* __restrict__ x,
            float* out,int n,int m,int count){
    q4_mm8_narrow_impl<3>(w,x,out,n,m,count);
}
K q4_mm8_s2(const int4* __restrict__ w,const int4* __restrict__ x,
            float* out,int n,int m,int count){
    q4_mm8_narrow_impl<2>(w,x,out,n,m,count);
}

// 32x64 4-group split-K DP4A GEMM (256 threads = 4 groups x 64 threads, R=4 x C=8).
// Halves GDDR5 weight reads vs 32x32 by doing 2 contiguous passes ({0..3}, {4..7}).
// 44.5 KiB smem -> 2 blocks/SM = 512 threads/SM, 0 differing bits vs mv8.
K q4_mm8_w4(const int4* __restrict__ w,const int4* __restrict__ x,
            float* __restrict__ out,int n,int m,int count){
    constexpr int M=32,A=64,R=4,C=8;
    __shared__ int weights[4][8*M+8];
    __shared__ int acts[4][8*A+8];
    __shared__ float ws[4][M+4];
    __shared__ float xs[4][A+4];
    __shared__ float sh_s[4][M*A];
    const int nb=n/32;
    const size_t x_stride=(size_t)n*5/64;
    const u16* d=(const u16*)(w+(size_t)n*m/16);
    const int row_base=B*M, tok_base=Y*A;
    const int kg=T>>6;          // 0..3 (K-group)
    const int lt=T&63;          // 0..63 (thread inside K-group)
    const int row=lt&7;         // 0..7 (8 row groups x R=4 = 32 rows)
    const int col=lt>>3;        // 0..7 (8 col groups x C=8 = 64 toks)
    #pragma unroll
    for(int pass=0;pass<2;pass++){
        float acc[C][R]={};
        #pragma unroll 1
        for(int k=pass*4;k<nb;k+=8){
            if(T<M*4){
                int r=T>>2, g=T&3, ki=k+g;
                int gr=row_base+r;
                int4 l=(gr<m)?__ldg(w+((size_t)gr*nb+ki)*2):make_int4(0,0,0,0);
                int4 h=(gr<m)?__ldg(w+((size_t)gr*nb+ki)*2+1):make_int4(0,0,0,0);
                ws[g][r]=(gr<m)?fp(__ldg(d+(size_t)gr*nb+ki)):0.f;
                weights[g][0*M+r]=l.x; weights[g][1*M+r]=l.y; weights[g][2*M+r]=l.z; weights[g][3*M+r]=l.w;
                weights[g][4*M+r]=h.x; weights[g][5*M+r]=h.y; weights[g][6*M+r]=h.z; weights[g][7*M+r]=h.w;
            }
            {
                int r=T>>2, g=T&3, ki=k+g;
                int gt=min(tok_base+r,count-1);
                const int4* xt=x+(size_t)gt*x_stride;
                int4 u=__ldg(xt+ki*2), v=__ldg(xt+ki*2+1);
                xs[g][r]=__ldg((const float2*)(xt+n/16)+ki).x;
                acts[g][0*A+r]=u.x; acts[g][1*A+r]=u.y; acts[g][2*A+r]=u.z; acts[g][3*A+r]=u.w;
                acts[g][4*A+r]=v.x; acts[g][5*A+r]=v.y; acts[g][6*A+r]=v.z; acts[g][7*A+r]=v.w;
            }
            __syncthreads();
            int dv[C][R]={};
            #pragma unroll
            for(int s=0;s<8;s++){
                int wb[R], xb[C];
                #pragma unroll
                for(int i=0;i<R;i++)wb[i]=weights[kg][s*M+row+i*8];
                #pragma unroll
                for(int j=0;j<C;j++)xb[j]=acts[kg][s*A+col+j*8];
                #pragma unroll
                for(int j=0;j<C;j++)
                    #pragma unroll
                    for(int i=0;i<R;i++)
                        dv[j][i]=dp(wb[i],xb[j],dv[j][i]);
            }
            float wsc[R], xsc[C];
            #pragma unroll
            for(int i=0;i<R;i++)wsc[i]=ws[kg][row+i*8];
            #pragma unroll
            for(int j=0;j<C;j++)xsc[j]=xs[kg][col+j*8];
            #pragma unroll
            for(int j=0;j<C;j++)
                #pragma unroll
                for(int i=0;i<R;i++)
                    acc[j][i]+=dv[j][i]*wsc[i]*xsc[j];
            __syncthreads();
        }
        if(pass==0){
            #pragma unroll
            for(int j=0;j<C;j++)
                #pragma unroll
                for(int i=0;i<R;i++)
                    sh_s[kg][(col+j*8)*M+(row+i*8)]=acc[j][i];
        }else{
            #pragma unroll
            for(int j=0;j<C;j++)
                #pragma unroll
                for(int i=0;i<R;i++){
                    int idx=(col+j*8)*M+(row+i*8);
                    sh_s[kg][idx]=__fadd_rn(sh_s[kg][idx],acc[j][i]);
                }
        }
        __syncthreads();
    }
    #pragma unroll
    for(int idx=T;idx<M*A;idx+=256){
        int ca=idx/M, ra=idx%M;
        int tok=tok_base+ca, r=row_base+ra;
        if(tok<count && r<m){
            float a0=__fadd_rn(sh_s[0][idx],sh_s[2][idx]);
            float a1=__fadd_rn(sh_s[1][idx],sh_s[3][idx]);
            out[(size_t)tok*m+r]=__fadd_rn(a0,a1);
        }
    }
}

// Specialized 64x64 exact Q8 GEMM for n == 256 (nb == 8, hc_up): 2 passes of 4 lanes,
// only 2 __syncthreads() total, explicit __fadd_rn butterfly -> 0 differing bits vs mv8.
K q4_mm8_exact64_k256(const int4* __restrict__ w,const int4* __restrict__ x,
                      float* __restrict__ out,int m,int count){
    __shared__ int sh_w[4][8*65];
    __shared__ int sh_x[4][8*65];
    __shared__ float ws[4][64];
    __shared__ float xs[4][64];
    const u16* d=(const u16*)(w+(size_t)256*m/16);
    const int row_base=B*64;
    const int tok_base=Y*64;
    const int row_g=T&15;
    const int col_g=T>>4;
    constexpr int PASS[2][4]={{0,4,2,6},{1,5,3,7}};
    float sA[4][4];
    #pragma unroll
    for(int p=0;p<2;p++){
        #pragma unroll
        for(int idx=T;idx<64*4*2;idx+=256){
            int r=idx>>3, g=(idx>>1)&3, lh=idx&1;
            int ki=PASS[p][g];
            int gr=row_base+r;
            int gt=min(tok_base+r,count-1);
            int4 wv=(gr<m)?__ldg(w+((size_t)gr*8+ki)*2+lh):make_int4(0,0,0,0);
            const int4* xt=x+(size_t)gt*20;
            int4 xv=__ldg(xt+ki*2+lh);
            int off=lh*4*65+r;
            sh_w[g][off]=wv.x; sh_w[g][off+65]=wv.y; sh_w[g][off+130]=wv.z; sh_w[g][off+195]=wv.w;
            sh_x[g][off]=xv.x; sh_x[g][off+65]=xv.y; sh_x[g][off+130]=xv.z; sh_x[g][off+195]=xv.w;
            if(!lh){
                ws[g][r]=(gr<m)?fp(__ldg(d+(size_t)gr*8+ki)):0.f;
                xs[g][r]=__ldg((const float2*)(xt+16)+ki).x;
            }
        }
        __syncthreads();
        float v0[4][4], v1[4][4], v2[4][4], v3[4][4];
        #pragma unroll
        for(int g=0;g<4;g++){
            int dv[4][4]={};
            #pragma unroll
            for(int l=0;l<8;l++){
                int wb[4], xb[4];
                #pragma unroll
                for(int i=0;i<4;i++)wb[i]=sh_w[g][l*65+row_g+i*16];
                #pragma unroll
                for(int j=0;j<4;j++)xb[j]=sh_x[g][l*65+col_g+j*16];
                #pragma unroll
                for(int j=0;j<4;j++)
                    #pragma unroll
                    for(int i=0;i<4;i++)
                        dv[j][i]=dp(wb[i],xb[j],dv[j][i]);
            }
            float wsc[4], xsc[4];
            #pragma unroll
            for(int i=0;i<4;i++)wsc[i]=ws[g][row_g+i*16];
            #pragma unroll
            for(int j=0;j<4;j++)xsc[j]=xs[g][col_g+j*16];
            #pragma unroll
            for(int j=0;j<4;j++)
                #pragma unroll
                for(int i=0;i<4;i++){
                    float val=__fmul_rn(__fmul_rn(float(dv[j][i]),wsc[i]),xsc[j]);
                    if(g==0)v0[j][i]=val;
                    else if(g==1)v1[j][i]=val;
                    else if(g==2)v2[j][i]=val;
                    else v3[j][i]=val;
                }
        }
        if(p==0){
            #pragma unroll
            for(int j=0;j<4;j++)for(int i=0;i<4;i++)
                sA[j][i]=__fadd_rn(__fadd_rn(v0[j][i],v1[j][i]),__fadd_rn(v2[j][i],v3[j][i]));
            __syncthreads();
        }else{
            #pragma unroll
            for(int j=0;j<4;j++){
                int tok=tok_base+col_g+j*16;
                if(tok<count){
                    #pragma unroll
                    for(int i=0;i<4;i++){
                        int r=row_base+row_g+i*16;
                        if(r<m)out[(size_t)tok*m+r]=__fadd_rn(sA[j][i],__fadd_rn(__fadd_rn(v0[j][i],v1[j][i]),__fadd_rn(v2[j][i],v3[j][i])));
                    }
                }
            }
        }
    }
}

// 8-token tiled FP32 router projection (2048 -> 256). Reuses each float4 weight
// across 8 tokens (8x less GDDR5 traffic than mvf) with identical 32-lane FP32 sum order.
K q4_mvf_t8(const float4* __restrict__ w,const float4* __restrict__ x,float* __restrict__ y,int count){
    const int r=B*4+T/32;
    const int first=Y*8;
    const int m=gridDim.x*4;
    float v[8]={};
    #pragma unroll 2
    for(int i=W;i<512;i+=32){
        float4 a=__ldg(w+r*512+i);
        #pragma unroll
        for(int k=0;k<8;k++){
            int tok=min(first+k,count-1);
            float4 b=__ldg(x+(size_t)tok*512+i);
            v[k]+=a.x*b.x+a.y*b.y+a.z*b.z+a.w*b.w;
        }
    }
    #pragma unroll
    for(int k=0;k<8;k++){
        float s=sum(v[k]);
        if(!W && first+k<count)y[(size_t)(first+k)*m+r]=s;
    }
}

// Fast batched DeltaNet recurrence: caches a[h], dt[h] in registers and computes
// (g, b) once per block in shared memory instead of redundantly in all 8 warps.
// Bit-identical with scan_delta.
K q4_scan_delta(float* __restrict__ state,const float* __restrict__ qkv,
                const float* __restrict__ a,const float* __restrict__ dt,
                const float* __restrict__ alpha,const float* __restrict__ beta,
                float* __restrict__ out,int count){
    const int h=B/16, m=h%16, r=(B%16)*8+T/32;
    float4* p=(float4*)(state+(h*128+r)*128);
    float4 v=p[W];
    const float ah=__ldg(a+h);
    const float dth=__ldg(dt+h);
    __shared__ float sh_g[32];
    __shared__ float sh_b[32];
    for(int base=0;base<count;base+=32){
        int lim=min(32,count-base);
        if(T<lim){
            int i=base+T;
            sh_g[T]=__expf(ah*softplus(__ldg(alpha+i*32+h)+dth));
            sh_b[T]=sig(__ldg(beta+i*32+h));
        }
        __syncthreads();
        for(int t=0;t<lim;t++){
            int i=base+t;
            const float* qrow=qkv+(size_t)i*8192;
            float g=sh_g[t];
            float b=sh_b[t];
            float4 q=__ldg((const float4*)(qrow+m*128)+W);
            float4 k=__ldg((const float4*)(qrow+2048+m*128)+W);
            v.x*=g;v.y*=g;v.z*=g;v.w*=g;
            float d=sum(k.x*v.x+k.y*v.y+k.z*v.z+k.w*v.w);
            float u=b*(__ldg(qrow+4096+h*128+r)-d);
            v.x+=k.x*u;v.y+=k.y*u;v.z+=k.z*u;v.w+=k.w*u;
            float z=sum(q.x*v.x+q.y*v.y+q.z*v.z+q.w*v.w);
            if(!W)out[(size_t)i*4096+h*128+r]=z;
        }
        __syncthreads();
    }
    p[W]=v;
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
template<bool Parallel>
D void choose_sparse(const float* pos,const unsigned* scores,int stride,int* selected){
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
        if(Parallel){
            // One lane owns eight descending bins. Prefix sums find the
            // owning lane, whose local rank preserves the lower-ID tie rule.
            if(T<32){
                int bins[8],nlocal=0;
                #pragma unroll
                for(int j=0;j<8;j++){
                    bins[j]=hist[255-W*8-j];
                    nlocal+=bins[j];
                }
                int total=nlocal,goal=rank;
                #pragma unroll
                for(int j=1;j<32;j*=2){
                    int v=__shfl_up_sync(FULL,total,j);
                    if(W>=j)total+=v;
                }
                int r=goal-(total-nlocal);
                if(r>0 && goal<=total){
                    #pragma unroll
                    for(int j=0;j<8;j++){
                        if(r<=bins[j]){
                            prefix=key|((unsigned)(255-W*8-j)<<shift);
                            rank=r;
                            break;
                        }
                        r-=bins[j];
                    }
                }
            }
        }else if(!T){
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
    if(Parallel){
        // One warp reads a contiguous word instead of striding by 32.
        for(int i=T/32;i<words;i+=16){
            int j=i*32+W;
            unsigned x=j<n?scores[j]:0;
            unsigned a=__ballot_sync(FULL,j<n && x>threshold);
            unsigned e=__ballot_sync(FULL,j<n && x==threshold);
            if(!W){above[i]=a;equal[i]=e;}
        }
    }else for(int i=T;i<words;i+=512){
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

K qsa_choose(const float* pos,const unsigned* scores,int stride,int* selected){
    choose_sparse<false>(pos,scores,stride,selected);
}
K qsa_choose_parallel(const float* pos,const unsigned* scores,int stride,int* selected){
    choose_sparse<true>(pos,scores,stride,selected);
}

// Vectorized FP32 Q4_K (Kind=12, 144B) and Q5_K (Kind=13, 176B) routed experts.
// Each warp processes one output row with coalesced 128B u32 weight loads and
// float4 activation loads. Exact same FP32 weights/activations across single and grouped paths.
template<int Kind>
D float q4_ex_row(const u8* __restrict__ weights,const float* __restrict__ x,int cols,int row){
    constexpr int Bytes=Kind==12?144:176;
    const u8* p=weights+(size_t)row*(cols/256)*Bytes;
    const int g=W>>3,l=W&7;
    const int j0=2*g,j1=j0+1;
    const int sshift=(g&1)*16;
    float v=0;
    #pragma unroll 2
    for(int b=0;b<cols/256;b++,p+=Bytes){
        uint4 hdr=__ldg((const uint4*)p);
        float d=fp(hdr.x&0xffffu),z=fp(hdr.x>>16);
        int sc0,sc1,mn0,mn1;
        if(g<2){
            sc0=(hdr.y>>sshift)&63;
            sc1=(hdr.y>>(sshift+8))&63;
            mn0=(hdr.z>>sshift)&63;
            mn1=(hdr.z>>(sshift+8))&63;
        }else{
            sc0=((hdr.w>>sshift)&15)|(((hdr.y>>(sshift+6))&3)<<4);
            sc1=((hdr.w>>(sshift+8))&15)|(((hdr.y>>(sshift+14))&3)<<4);
            mn0=((hdr.w>>(sshift+4))&15)|(((hdr.z>>(sshift+6))&3)<<4);
            mn1=((hdr.w>>(sshift+12))&15)|(((hdr.z>>(sshift+14))&3)<<4);
        }
        unsigned q=__ldg((const unsigned*)(p+Bytes-128)+W);
        unsigned h=Kind==13?__ldg((const unsigned*)(p+16)+l):0u;
        const float4* xf=(const float4*)(x+b*256);
        float4 x0=__ldg(xf+j0*8+l);
        float4 x1=__ldg(xf+j1*8+l);
        int q0=(q&15),q1=((q>>8)&15),q2=((q>>16)&15),q3=((q>>24)&15);
        int r0=((q>>4)&15),r1=((q>>12)&15),r2=((q>>20)&15),r3=((q>>28)&15);
        if(Kind==13){
            q0|=((h>>j0)&1)<<4;
            q1|=((h>>(8+j0))&1)<<4;
            q2|=((h>>(16+j0))&1)<<4;
            q3|=((h>>(24+j0))&1)<<4;
            r0|=((h>>j1)&1)<<4;
            r1|=((h>>(8+j1))&1)<<4;
            r2|=((h>>(16+j1))&1)<<4;
            r3|=((h>>(24+j1))&1)<<4;
        }
        float s0=x0.x*q0+x0.y*q1+x0.z*q2+x0.w*q3;
        float u0=x0.x+x0.y+x0.z+x0.w;
        float s1=x1.x*r0+x1.y*r1+x1.z*r2+x1.w*r3;
        float u1=x1.x+x1.y+x1.z+x1.w;
        v+=(d*sc0)*s0-(z*mn0)*u0;
        v+=(d*sc1)*s1-(z*mn1)*u1;
    }
    return sum(v);
}
template<int Kind>
D void q4_ex_single(const u8* __restrict__ w,const float* __restrict__ x,const float* __restrict__ ids,float* __restrict__ out,int cols){
    int rows=1048576/cols;
    int r=B*4+T/32,id=(int)ids[(Y/8)*16+Y%8];
    float v=q4_ex_row<Kind>(w,x+(cols==512?Y*512:(Y/8)*2048),cols,id*rows+r);
    if(!W)out[Y*rows+r]=v;
}
K q4_ex12(const u8* __restrict__ w,const float* __restrict__ x,const float* __restrict__ ids,float* __restrict__ out,int cols){
    q4_ex_single<12>(w,x,ids,out,cols);
}
K q4_ex13(const u8* __restrict__ w,const float* __restrict__ x,const float* __restrict__ ids,float* __restrict__ out,int cols){
    q4_ex_single<13>(w,x,ids,out,cols);
}

// 8-lanes-per-row vectorized FP32 Q4_K/Q5_K (4 rows/warp, 16 rows/128-thread block, int4 qs loads).
template<int Kind>
D float q4_ex_row8(const u8* __restrict__ weights,const float* __restrict__ x,int cols,int row,int l){
    constexpr int Bytes=Kind==12?144:176;
    const u8* p=weights+(size_t)row*(cols/256)*Bytes;
    const int g=l>>1,half=l&1;
    const int j0=2*g,j1=j0+1;
    const int sshift=(g&1)*16;
    float v=0;
    #pragma unroll 2
    for(int b=0;b<cols/256;b++,p+=Bytes){
        uint4 hdr=__ldg((const uint4*)p);
        float d=fp(hdr.x&0xffffu),z=fp(hdr.x>>16);
        int sc0,sc1,mn0,mn1;
        if(g<2){
            sc0=(hdr.y>>sshift)&63;
            sc1=(hdr.y>>(sshift+8))&63;
            mn0=(hdr.z>>sshift)&63;
            mn1=(hdr.z>>(sshift+8))&63;
        }else{
            sc0=((hdr.w>>sshift)&15)|(((hdr.y>>(sshift+6))&3)<<4);
            sc1=((hdr.w>>(sshift+8))&15)|(((hdr.y>>(sshift+14))&3)<<4);
            mn0=((hdr.w>>(sshift+4))&15)|(((hdr.z>>(sshift+6))&3)<<4);
            mn1=((hdr.w>>(sshift+12))&15)|(((hdr.z>>(sshift+14))&3)<<4);
        }
        uint4 q=__ldg((const uint4*)(p+Bytes-128)+l);
        uint4 h=Kind==13?__ldg((const uint4*)(p+16)+half):make_uint4(0,0,0,0);
        const float4* xf=(const float4*)(x+b*256);
        unsigned qa[4]={q.x,q.y,q.z,q.w};
        unsigned ha[4]={h.x,h.y,h.z,h.w};
        float s0=0,u0=0,s1=0,u1=0;
        #pragma unroll
        for(int c=0;c<4;c++){
            float4 x0=__ldg(xf+j0*8+half*4+c);
            float4 x1=__ldg(xf+j1*8+half*4+c);
            unsigned qw=qa[c],hw=ha[c];
            int q0=qw&15,q1=(qw>>8)&15,q2=(qw>>16)&15,q3=(qw>>24)&15;
            int r0=(qw>>4)&15,r1=(qw>>12)&15,r2=(qw>>20)&15,r3=(qw>>28)&15;
            if(Kind==13){
                q0|=((hw>>j0)&1)<<4; q1|=((hw>>(8+j0))&1)<<4;
                q2|=((hw>>(16+j0))&1)<<4; q3|=((hw>>(24+j0))&1)<<4;
                r0|=((hw>>j1)&1)<<4; r1|=((hw>>(8+j1))&1)<<4;
                r2|=((hw>>(16+j1))&1)<<4; r3|=((hw>>(24+j1))&1)<<4;
            }
            s0+=x0.x*q0+x0.y*q1+x0.z*q2+x0.w*q3;
            u0+=x0.x+x0.y+x0.z+x0.w;
            s1+=x1.x*r0+x1.y*r1+x1.z*r2+x1.w*r3;
            u1+=x1.x+x1.y+x1.z+x1.w;
        }
        v+=(d*sc0)*s0-(z*mn0)*u0;
        v+=(d*sc1)*s1-(z*mn1)*u1;
    }
    #pragma unroll
    for(int i=4;i;i/=2)v+=__shfl_xor_sync(FULL,v,i,8);
    return v;
}
template<int Kind>
D void q4_ex_single8(const u8* __restrict__ w,const float* __restrict__ x,const float* __restrict__ ids,float* __restrict__ out,int cols){
    int rows=1048576/cols;
    int r=B*16+T/8,l=T&7,id=(int)ids[(Y/8)*16+Y%8];
    float v=q4_ex_row8<Kind>(w,x+(cols==512?Y*512:(Y/8)*2048),cols,id*rows+r,l);
    if(!l)out[Y*rows+r]=v;
}
K q4_ex12_v2(const u8* __restrict__ w,const float* __restrict__ x,const float* __restrict__ ids,float* __restrict__ out,int cols){
    q4_ex_single8<12>(w,x,ids,out,cols);
}
K q4_ex13_v2(const u8* __restrict__ w,const float* __restrict__ x,const float* __restrict__ ids,float* __restrict__ out,int cols){
    q4_ex_single8<13>(w,x,ids,out,cols);
}
// Dense single-token Q5_K matvec for blk.40 NextN/MTP projections (16 rows/block, 8 lanes/row).
K q4_mv13(const u8* __restrict__ w,const float* __restrict__ x,float* __restrict__ y,int cols,int rows){
    int r=B*16+T/8,l=T&7;
    if(r>=rows)return;
    float v=q4_ex_row8<13>(w,x,cols,r,l);
    if(!l)y[r]=v;
}
// Fused 4-stream Q5_K eh_proj for blk.40 NextN/MTP: reads the 5.75 MiB eh_proj weight
// once across all 4 streams, computes the shared e_norm half once, and eliminates eh_cat copies.
K q4_mv13_eh4(const u8* __restrict__ weights,const float* __restrict__ e_norm,
              const float* __restrict__ h_norm,float* __restrict__ out,int swap_eh){
    const int r=B*16+T/8,l=T&7;
    if(r>=2048)return;
    const u8* p=weights+(size_t)r*16*176;
    const int g=l>>1,half=l&1;
    const int j0=2*g,j1=j0+1;
    const int sshift=(g&1)*16;
    float v[4]={};
    #pragma unroll 1
    for(int b=0;b<16;b++,p+=176){
        uint4 hdr=__ldg((const uint4*)p);
        float d=fp(hdr.x&0xffffu),z=fp(hdr.x>>16);
        int sc0,sc1,mn0,mn1;
        if(g<2){
            sc0=(hdr.y>>sshift)&63;
            sc1=(hdr.y>>(sshift+8))&63;
            mn0=(hdr.z>>sshift)&63;
            mn1=(hdr.z>>(sshift+8))&63;
        }else{
            sc0=((hdr.w>>sshift)&15)|(((hdr.y>>(sshift+6))&3)<<4);
            sc1=((hdr.w>>(sshift+8))&15)|(((hdr.y>>(sshift+14))&3)<<4);
            mn0=((hdr.w>>(sshift+4))&15)|(((hdr.z>>(sshift+6))&3)<<4);
            mn1=((hdr.w>>(sshift+12))&15)|(((hdr.z>>(sshift+14))&3)<<4);
        }
        uint4 q=__ldg((const uint4*)(p+48)+l);
        uint4 h=__ldg((const uint4*)(p+16)+half);
        unsigned qa[4]={q.x,q.y,q.z,q.w};
        unsigned ha[4]={h.x,h.y,h.z,h.w};
        float ds0=d*sc0,zm0=z*mn0,ds1=d*sc1,zm1=z*mn1;
        bool is_e=(!swap_eh)?(b<8):(b>=8);
        int blk=b&7;
        if(is_e){
            const float4* xf=(const float4*)(e_norm+blk*256);
            float s0=0,u0=0,s1=0,u1=0;
            #pragma unroll
            for(int c=0;c<4;c++){
                float4 x0=__ldg(xf+j0*8+half*4+c);
                float4 x1=__ldg(xf+j1*8+half*4+c);
                unsigned qw=qa[c],hw=ha[c];
                int q0=(qw&15)|(((hw>>j0)&1)<<4);
                int q1=((qw>>8)&15)|(((hw>>(8+j0))&1)<<4);
                int q2=((qw>>16)&15)|(((hw>>(16+j0))&1)<<4);
                int q3=((qw>>24)&15)|(((hw>>(24+j0))&1)<<4);
                int r0=((qw>>4)&15)|(((hw>>j1)&1)<<4);
                int r1=((qw>>12)&15)|(((hw>>(8+j1))&1)<<4);
                int r2=((qw>>20)&15)|(((hw>>(16+j1))&1)<<4);
                int r3=((qw>>28)&15)|(((hw>>(24+j1))&1)<<4);
                s0+=x0.x*q0+x0.y*q1+x0.z*q2+x0.w*q3;
                u0+=x0.x+x0.y+x0.z+x0.w;
                s1+=x1.x*r0+x1.y*r1+x1.z*r2+x1.w*r3;
                u1+=x1.x+x1.y+x1.z+x1.w;
            }
            float term=ds0*s0-zm0*u0+ds1*s1-zm1*u1;
            #pragma unroll
            for(int s=0;s<4;s++)v[s]+=term;
        }else{
            #pragma unroll
            for(int s=0;s<4;s++){
                const float4* xf=(const float4*)(h_norm+s*2048+blk*256);
                float s0=0,u0=0,s1=0,u1=0;
                #pragma unroll
                for(int c=0;c<4;c++){
                    float4 x0=__ldg(xf+j0*8+half*4+c);
                    float4 x1=__ldg(xf+j1*8+half*4+c);
                    unsigned qw=qa[c],hw=ha[c];
                    int q0=(qw&15)|(((hw>>j0)&1)<<4);
                    int q1=((qw>>8)&15)|(((hw>>(8+j0))&1)<<4);
                    int q2=((qw>>16)&15)|(((hw>>(16+j0))&1)<<4);
                    int q3=((qw>>24)&15)|(((hw>>(24+j0))&1)<<4);
                    int r0=((qw>>4)&15)|(((hw>>j1)&1)<<4);
                    int r1=((qw>>12)&15)|(((hw>>(8+j1))&1)<<4);
                    int r2=((qw>>20)&15)|(((hw>>(16+j1))&1)<<4);
                    int r3=((qw>>28)&15)|(((hw>>(24+j1))&1)<<4);
                    s0+=x0.x*q0+x0.y*q1+x0.z*q2+x0.w*q3;
                    u0+=x0.x+x0.y+x0.z+x0.w;
                    s1+=x1.x*r0+x1.y*r1+x1.z*r2+x1.w*r3;
                    u1+=x1.x+x1.y+x1.z+x1.w;
                }
                v[s]+=ds0*s0-zm0*u0;
                v[s]+=ds1*s1-zm1*u1;
            }
        }
    }
    #pragma unroll
    for(int s=0;s<4;s++){
        float acc=v[s];
        #pragma unroll
        for(int i=4;i;i/=2)acc+=__shfl_xor_sync(FULL,acc,i,8);
        if(!l)out[s*2048+r]=acc;
    }
}

// 8-lane int4 grouped prefill kernel matching q4_ex12_v2/q4_ex13_v2 bit-for-bit per token.
// Grid: (rows/16, max_tiles), block: 128 threads (16 rows per block, up to 8 tokens per tile).
template<int Kind>
D void q4_ex_grouped8(const u8* __restrict__ weights,const float* __restrict__ x,float* __restrict__ out,
                      int cols,int count,const int* __restrict__ queues,const int* __restrict__ counts,const int* __restrict__ tiles){
    if(Y>=*tiles)return;
    int tile=tiles[Y+1];
    int e=tile&255,start=tile>>8;
    int valid=min(8,counts[e]-start);
    int rows=1048576/cols;
    int r=B*16+T/8,l=T&7;
    __shared__ int slots[8];
    if(T<8) slots[T]=T<valid?queues[e*count+start+T]:0;
    __syncthreads();
    if(r>=rows)return;
    constexpr int Bytes=Kind==12?144:176;
    const u8* p=weights+(size_t)(e*rows+r)*(cols/256)*Bytes;
    const int g=l>>1,half=l&1;
    const int j0=2*g,j1=j0+1;
    const int sshift=(g&1)*16;
    float v[8]={};
    #pragma unroll 1
    for(int b=0;b<cols/256;b++,p+=Bytes){
        uint4 hdr=__ldg((const uint4*)p);
        float d=fp(hdr.x&0xffffu),z=fp(hdr.x>>16);
        int sc0,sc1,mn0,mn1;
        if(g<2){
            sc0=(hdr.y>>sshift)&63;
            sc1=(hdr.y>>(sshift+8))&63;
            mn0=(hdr.z>>sshift)&63;
            mn1=(hdr.z>>(sshift+8))&63;
        }else{
            sc0=((hdr.w>>sshift)&15)|(((hdr.y>>(sshift+6))&3)<<4);
            sc1=((hdr.w>>(sshift+8))&15)|(((hdr.y>>(sshift+14))&3)<<4);
            mn0=((hdr.w>>(sshift+4))&15)|(((hdr.z>>(sshift+6))&3)<<4);
            mn1=((hdr.w>>(sshift+12))&15)|(((hdr.z>>(sshift+14))&3)<<4);
        }
        uint4 q=__ldg((const uint4*)(p+Bytes-128)+l);
        uint4 h=Kind==13?__ldg((const uint4*)(p+16)+half):make_uint4(0,0,0,0);
        unsigned qa[4]={q.x,q.y,q.z,q.w};
        unsigned ha[4]={h.x,h.y,h.z,h.w};
        float ds0=d*sc0,zm0=z*mn0,ds1=d*sc1,zm1=z*mn1;
        #pragma unroll
        for(int k=0;k<8;k++){
            if(k<valid){
                int sl=slots[k];
                const float4* xf=(const float4*)(x+(cols==512?sl*512:(sl/8)*2048)+b*256);
                float s0=0,u0=0,s1=0,u1=0;
                #pragma unroll
                for(int c=0;c<4;c++){
                    float4 x0=__ldg(xf+j0*8+half*4+c);
                    float4 x1=__ldg(xf+j1*8+half*4+c);
                    unsigned qw=qa[c],hw=ha[c];
                    int q0=qw&15,q1=(qw>>8)&15,q2=(qw>>16)&15,q3=(qw>>24)&15;
                    int r0=(qw>>4)&15,r1=(qw>>12)&15,r2=(qw>>20)&15,r3=(qw>>28)&15;
                    if(Kind==13){
                        q0|=((hw>>j0)&1)<<4; q1|=((hw>>(8+j0))&1)<<4;
                        q2|=((hw>>(16+j0))&1)<<4; q3|=((hw>>(24+j0))&1)<<4;
                        r0|=((hw>>j1)&1)<<4; r1|=((hw>>(8+j1))&1)<<4;
                        r2|=((hw>>(16+j1))&1)<<4; r3|=((hw>>(24+j1))&1)<<4;
                    }
                    s0+=x0.x*q0+x0.y*q1+x0.z*q2+x0.w*q3;
                    u0+=x0.x+x0.y+x0.z+x0.w;
                    s1+=x1.x*r0+x1.y*r1+x1.z*r2+x1.w*r3;
                    u1+=x1.x+x1.y+x1.z+x1.w;
                }
                v[k]+=ds0*s0-zm0*u0;
                v[k]+=ds1*s1-zm1*u1;
            }
        }
    }
    #pragma unroll
    for(int k=0;k<8;k++){
        if(k<valid){
            float acc=v[k];
            #pragma unroll
            for(int i=4;i;i/=2)acc+=__shfl_xor_sync(FULL,acc,i,8);
            if(!l)out[slots[k]*rows+r]=acc;
        }
    }
}
K q4_ex12_v2_grp(const u8* __restrict__ w,const float* __restrict__ x,float* __restrict__ out,
                 int cols,int count,const int* __restrict__ q,const int* __restrict__ c,const int* __restrict__ t){
    q4_ex_grouped8<12>(w,x,out,cols,count,q,c,t);
}
K q4_ex13_v2_grp(const u8* __restrict__ w,const float* __restrict__ x,float* __restrict__ out,
                 int cols,int count,const int* __restrict__ q,const int* __restrict__ c,const int* __restrict__ t){
    q4_ex_grouped8<13>(w,x,out,cols,count,q,c,t);
}

// Grouped prefill expert kernel: shares each loaded Q4_K/Q5_K weight block across up to
// 8 tokens routed to the same expert, matching q4_ex12/q4_ex13 bit-for-bit per token.
K q4_make_tiles8(const int* counts,int* tiles){
    int n=counts[T];
    int base=atomicAdd(tiles,(n+7)/8);
    for(int i=0;i<n;i+=8)tiles[1+base+i/8]=(i<<8)|T;
}
K q4_make_tiles32(const int* counts,int* tiles){
    int n=counts[T];
    int base=atomicAdd(tiles,(n+31)/32);
    for(int i=0;i<n;i+=32)tiles[1+base+i/32]=(i<<8)|T;
}
template<int Kind>
D void q4_ex_grouped(const u8* __restrict__ weights,const float* __restrict__ x,float* __restrict__ out,
                     int cols,int count,const int* __restrict__ queues,const int* __restrict__ counts,const int* __restrict__ tiles){
    if(Y>=*tiles)return;
    int tile=tiles[Y+1];
    int e=tile&255,start=tile>>8;
    int valid=min(8,counts[e]-start);
    int rows=1048576/cols;
    int r=B*4+T/32;
    if(r>=rows)return;
    int slots[8];
    #pragma unroll
    for(int k=0;k<8;k++) slots[k]=k<valid?queues[e*count+start+k]:queues[e*count+start];
    constexpr int Bytes=Kind==12?144:176;
    const u8* p=weights+(size_t)(e*rows+r)*(cols/256)*Bytes;
    const int g=W>>3,l=W&7;
    const int j0=2*g,j1=j0+1;
    const int sshift=(g&1)*16;
    float v[8]={};
    #pragma unroll 1
    for(int b=0;b<cols/256;b++,p+=Bytes){
        uint4 hdr=__ldg((const uint4*)p);
        float d=fp(hdr.x&0xffffu),z=fp(hdr.x>>16);
        int sc0,sc1,mn0,mn1;
        if(g<2){
            sc0=(hdr.y>>sshift)&63;
            sc1=(hdr.y>>(sshift+8))&63;
            mn0=(hdr.z>>sshift)&63;
            mn1=(hdr.z>>(sshift+8))&63;
        }else{
            sc0=((hdr.w>>sshift)&15)|(((hdr.y>>(sshift+6))&3)<<4);
            sc1=((hdr.w>>(sshift+8))&15)|(((hdr.y>>(sshift+14))&3)<<4);
            mn0=((hdr.w>>(sshift+4))&15)|(((hdr.z>>(sshift+6))&3)<<4);
            mn1=((hdr.w>>(sshift+12))&15)|(((hdr.z>>(sshift+14))&3)<<4);
        }
        unsigned q=__ldg((const unsigned*)(p+Bytes-128)+W);
        unsigned h=Kind==13?__ldg((const unsigned*)(p+16)+l):0u;
        int q0=(q&15),q1=((q>>8)&15),q2=((q>>16)&15),q3=((q>>24)&15);
        int r0=((q>>4)&15),r1=((q>>12)&15),r2=((q>>20)&15),r3=((q>>28)&15);
        if(Kind==13){
            q0|=((h>>j0)&1)<<4;
            q1|=((h>>(8+j0))&1)<<4;
            q2|=((h>>(16+j0))&1)<<4;
            q3|=((h>>(24+j0))&1)<<4;
            r0|=((h>>j1)&1)<<4;
            r1|=((h>>(8+j1))&1)<<4;
            r2|=((h>>(16+j1))&1)<<4;
            r3|=((h>>(24+j1))&1)<<4;
        }
        float ds0=d*sc0,zm0=z*mn0,ds1=d*sc1,zm1=z*mn1;
        #pragma unroll
        for(int k=0;k<8;k++){
            if(k<valid){
                int sl=slots[k];
                const float4* xf=(const float4*)(x+(cols==512?sl*512:(sl/8)*2048)+b*256);
                float4 x0=__ldg(xf+j0*8+l);
                float4 x1=__ldg(xf+j1*8+l);
                float s0=x0.x*q0+x0.y*q1+x0.z*q2+x0.w*q3;
                float u0=x0.x+x0.y+x0.z+x0.w;
                float s1=x1.x*r0+x1.y*r1+x1.z*r2+x1.w*r3;
                float u1=x1.x+x1.y+x1.z+x1.w;
                v[k]+=ds0*s0-zm0*u0;
                v[k]+=ds1*s1-zm1*u1;
            }
        }
    }
    #pragma unroll
    for(int k=0;k<8;k++){
        if(k<valid){
            float acc=sum(v[k]);
            if(!W)out[slots[k]*rows+r]=acc;
        }
    }
}
K q4_ex12_grp(const u8* __restrict__ w,const float* __restrict__ x,float* __restrict__ out,
              int cols,int count,const int* __restrict__ q,const int* __restrict__ c,const int* __restrict__ t){
    q4_ex_grouped<12>(w,x,out,cols,count,q,c,t);
}
K q4_ex13_grp(const u8* __restrict__ w,const float* __restrict__ x,float* __restrict__ out,
              int cols,int count,const int* __restrict__ q,const int* __restrict__ c,const int* __restrict__ t){
    q4_ex_grouped<13>(w,x,out,cols,count,q,c,t);
}

// Tile-local six-bit Q6_K vocabulary layout: 1024 blocks (215,040B) per tile keeps
// all four planes inside a single 2MB GPU page while preserving 210B/block and exact logits.
constexpr int HEAD_TILE=1024;
K q4_pack_six_tiled(const u8* __restrict__ src,u8* __restrict__ dst,int blocks,int offset,int count){
    int b=B*8+T/32;
    if(b>=count)return;
    const u8* p=src+b*210;
    int r=b+offset;
    int tile=r/HEAD_TILE,loc=r%HEAD_TILE;
    int tlen=min(HEAD_TILE,blocks-tile*HEAD_TILE);
    u8* base=dst+(size_t)tile*HEAD_TILE*210;
    unsigned long long fields=0;
    #pragma unroll
    for(int j=0;j<8;j++){
        int m=j/4,k=j%4;
        int lo=(p[m*64+(k%2)*32+W]>>(4*(k/2)))&15;
        int hi=(p[128+m*32+W]>>(2*k))&3;
        fields|=(unsigned long long)((lo+16*hi)^32)<<(6*j);
    }
    ((unsigned*)base)[loc*32+W]=(unsigned)fields;
    ((u16*)(base+tlen*128))[loc*32+W]=(u16)(fields>>32);
    if(W<16)base[tlen*192+16*loc+(W%2)*8+W/2]=p[192+W];
    if(W<2)base[tlen*208+2*loc+W]=p[208+W];
}
D int bfe_s6(unsigned bits,int pos){
    int out;
    asm("bfe.s32 %0,%1,%2,6;":"=r"(out):"r"(bits),"r"(pos));
    return out;
}
D int bfe_s8(int word,int pos){
    int out;
    asm("bfe.s32 %0,%1,%2,8;":"=r"(out):"r"(word),"r"(pos));
    return out;
}
// Shared-memory activation cache (256-float slice per block -> 1..4 KiB smem = 6 blocks/SM!)
// + tile-local planes + hardware BFE.S32. Exact bit parity with q4_head (0 differing bits).
template<int N>
D void q4_tiled_heads(const u8* __restrict__ tiled,const float* __restrict__ x,float* __restrict__ out,int blocks,int count){
    __shared__ float xs[N*256];
    int first=Y*N;
    int row=B*8+T/32;
    int r0=row*8;
    int tile=r0/HEAD_TILE;
    int loc0=r0%HEAD_TILE;
    int tlen=min(HEAD_TILE,blocks-tile*HEAD_TILE);
    const u8* base=tiled+(size_t)tile*HEAD_TILE*210;
    const unsigned* p_lo=(const unsigned*)base;
    const u16* p_hi=(const u16*)(base+tlen*128);
    const int2* p_sc=(const int2*)(base+tlen*192);
    const u16* p_d=(const u16*)(base+tlen*208);
    float v[N]={};
    #pragma unroll 1
    for(int b=0;b<8;b++){
        #pragma unroll
        for(int t=0;t<N;t++){
            xs[t*256+T]=(first+t<count)?__ldg(x+(first+t)*2048+b*256+T):0.f;
        }
        __syncthreads();
        int loc=loc0+b;
        unsigned a=__ldg(p_lo+loc*32+W);
        unsigned hi=__ldg(p_hi+loc*32+W);
        unsigned tail=(hi<<2)|(a>>30);
        int2 sc=__ldg(p_sc+2*loc+W/16);
        float d=fp(__ldg(p_d+loc));
        #pragma unroll
        for(int j=0;j<8;j++){
            unsigned bits=j<5?a:tail;
            int q=bfe_s6(bits,6*(j%5));
            int s=bfe_s8(j<4?sc.x:sc.y,(j%4)*8);
            float weight=(d*s)*q;
            #pragma unroll
            for(int t=0;t<N;t++)v[t]+=xs[t*256+j*32+W]*weight;
        }
        __syncthreads();
    }
    #pragma unroll
    for(int t=0;t<N;t++){
        v[t]=sum(v[t]);
        if(!W && first+t<count)out[(first+t)*248320+row]=v[t];
    }
}

K q4_six_head_v2(const u8* tiled,const float* x,float* out,int blocks){
    q4_tiled_heads<1>(tiled,x,out,blocks,1);
}
K q4_copy_head2(const u8* tiled,const float* x,float* out,int blocks,int count){
    q4_tiled_heads<2>(tiled,x,out,blocks,count);
}
K q4_copy_head3(const u8* tiled,const float* x,float* out,int blocks,int count){
    q4_tiled_heads<3>(tiled,x,out,blocks,count);
}
K q4_copy_head4(const u8* tiled,const float* x,float* out,int blocks,int count){
    q4_tiled_heads<4>(tiled,x,out,blocks,count);
}
K q4_copy_head5(const u8* tiled,const float* x,float* out,int blocks,int count){
    q4_tiled_heads<5>(tiled,x,out,blocks,count);
}
K q4_copy_head6(const u8* tiled,const float* x,float* out,int blocks,int count){
    q4_tiled_heads<6>(tiled,x,out,blocks,count);
}
K q4_copy_head7(const u8* tiled,const float* x,float* out,int blocks,int count){
    q4_tiled_heads<7>(tiled,x,out,blocks,count);
}
// Fused blk.40 MTP head + per-block (max, argmax_id, exp_sum) reduction.
// Eliminates writing 1 MiB of FP32 logits and reading 2 MiB back on 1 SM;
// writes only 31,040 * 3 floats (363 KiB) and parallelizes all 248K expf across 14 SMs.
K q4_six_head_mtp(const u8* __restrict__ tiled,const float* __restrict__ x,float* __restrict__ partial,int blocks){
    __shared__ float xs[256];
    __shared__ float sh_val[8];
    int row=B*8+T/32;
    int r0=row*8;
    int tile=r0/HEAD_TILE;
    int loc0=r0%HEAD_TILE;
    int tlen=min(HEAD_TILE,blocks-tile*HEAD_TILE);
    const u8* base=tiled+(size_t)tile*HEAD_TILE*210;
    const unsigned* p_lo=(const unsigned*)base;
    const u16* p_hi=(const u16*)(base+tlen*128);
    const int2* p_sc=(const int2*)(base+tlen*192);
    const u16* p_d=(const u16*)(base+tlen*208);
    float v=0.f;
    #pragma unroll 1
    for(int b=0;b<8;b++){
        xs[T]=__ldg(x+b*256+T);
        __syncthreads();
        int loc=loc0+b;
        unsigned a=__ldg(p_lo+loc*32+W);
        unsigned hi=__ldg(p_hi+loc*32+W);
        unsigned tail=(hi<<2)|(a>>30);
        int2 sc=__ldg(p_sc+2*loc+W/16);
        float d=fp(__ldg(p_d+loc));
        #pragma unroll
        for(int j=0;j<8;j++){
            unsigned bits=j<5?a:tail;
            int q=bfe_s6(bits,6*(j%5));
            int s=bfe_s8(j<4?sc.x:sc.y,(j%4)*8);
            v+=xs[j*32+W]*((d*s)*q);
        }
        __syncthreads();
    }
    v=sum(v);
    if(!W)sh_val[T>>5]=v;
    __syncthreads();
    if(!T){
        float bmax=sh_val[0];
        int best=0;
        #pragma unroll
        for(int j=1;j<8;j++){
            if(sh_val[j]>bmax){bmax=sh_val[j];best=j;}
        }
        float bsum=0.f;
        #pragma unroll
        for(int j=0;j<8;j++)bsum+=__expf(sh_val[j]-bmax);
        partial[B*3+0]=bmax;
        partial[B*3+1]=(float)(B*8+best);
        partial[B*3+2]=bsum;
    }
}
// Merge 31,040 per-block (bmax, bid, bsum) triples into exact (argmax_id, top1_prob).
K q4_mtp_merge(const float* __restrict__ partial,float* __restrict__ result,int nblocks){
    __shared__ float sh_id[32];
    __shared__ float sh_max[32];
    __shared__ float gmax;
    float mv=-1e30f,mid=0.f;
    for(int i=T;i<nblocks;i+=1024){
        float bm=__ldg(partial+i*3);
        if(bm>mv){mv=bm;mid=__ldg(partial+i*3+1);}
    }
    float top=mx(mv);
    int l=__ffs(__ballot_sync(FULL,mv==top))-1;
    float wid=__shfl_sync(FULL,mid,l);
    if(!W){sh_max[T/32]=top;sh_id[T/32]=wid;}
    __syncthreads();
    if(!T){
        int a=0;
        for(int j=1;j<32;j++)if(sh_max[j]>sh_max[a])a=j;
        result[0]=sh_id[a];
        gmax=sh_max[a];
    }
    __syncthreads();
    float gm=gmax,z=0.f;
    for(int i=T;i<nblocks;i+=1024){
        float bm=__ldg(partial+i*3);
        float bs=__ldg(partial+i*3+2);
        z+=bs*__expf(bm-gm);
    }
    z=sum(z);
    if(!W)sh_max[T/32]=z;
    __syncthreads();
    if(!T){
        float total=0.f;
        for(int j=0;j<32;j++)total+=sh_max[j];
        result[1]=total>0.f?(1.f/total):0.f;
    }
}
// Argmax + exact top-1 softmax probability for confidence-gated MTP early exit.
K q4_argmax_prob(const float* __restrict__ x,float* __restrict__ result,int n){
    __shared__ int ix[32];
    __shared__ float peak[32];
    __shared__ float max_v;
    float v=-1e30f;int id=0;
    for(int i=T;i<n;i+=1024){
        float xi=__ldg(x+i);
        if(xi>v){v=xi;id=i;}
    }
    float top=mx(v);int l=__ffs(__ballot_sync(FULL,v==top))-1;
    int k=__shfl_sync(FULL,id,l);
    if(!W){ix[T/32]=k;peak[T/32]=top;}
    __syncthreads();
    if(!T){
        int a=0;for(int j=1;j<32;j++)if(peak[j]>peak[a])a=j;
        result[0]=ix[a];
        max_v=peak[a];
    }
    __syncthreads();
    float mv=max_v, z=0.f;
    for(int i=T;i<n;i+=1024)z+=__expf(__ldg(x+i)-mv);
    z=sum(z);
    if(!W)peak[T/32]=z;
    __syncthreads();
    if(!T){
        float total=0.f;
        for(int j=0;j<32;j++)total+=peak[j];
        result[1]=total>0.f?(1.f/total):0.f;
    }
}

// Read each KV tile once per group of eight query heads. Y encodes
// [token, KV head] and output retains the original [token, query head].
// Keep the single-token specialization for the captured decode graph.
template<bool Sparse,bool Batched=false>
D void q4_grouped_attn(const int* __restrict__ selected,const float* pos,const float* __restrict__ q,
                       const u16* __restrict__ cache,float* __restrict__ tmp){
    constexpr int N=256,NT=64;
    int token=Batched?Y/2:0,head=Batched?Y%2:Y;
    int visible=(int)*pos+token+1;
    bool indexed=Sparse && visible/4>512;
    int total=indexed?2048+visible%4:visible;
    int base=B*64;
    if(base>=total)return;
    int len=min(64,total-base);
    __shared__ float logits[8][64];
    float x[8][8];
    #pragma unroll
    for(int h=0;h<8;h++){
        #pragma unroll
        for(int m=0;m<8;m++)x[h][m]=__ldg(q+(Y*8+h)*N+m*32+W);
    }
    #pragma unroll 1
    for(int j=T/32;j<64;j+=NT/32){
        float scores[8]={};
        if(j<len){
            int row=attn_row(selected,token,base+j,visible,indexed);
            int p=(row*4+head)*N;
            #pragma unroll
            for(int m=0;m<8;m++){
                float k=fp(__ldg(cache+p+m*32+W));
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
    float acc[8][4]={};
    #pragma unroll 8
    for(int j=0;j<len;j++){
        int row=attn_row(selected,token,base+j,visible,indexed);
        const u16* v=cache+(row*4+2+head)*N;
        #pragma unroll
        for(int i=0;i<4;i++){
            float a=fp(__ldg(v+T+i*NT));
            #pragma unroll
            for(int h=0;h<8;h++)acc[h][i]+=logits[h][j]*a;
        }
    }
    #pragma unroll
    for(int h=0;h<8;h++){
        float* p=tmp+((Y*8+h)*gridDim.x+B)*(N+2);
        #pragma unroll
        for(int i=0;i<4;i++)p[T+i*NT]=acc[h][i];
    }
}
K q4_qsa_grouped(const float* pos,const float* q,const u16* kv,float* partial,const int* ids){
    q4_grouped_attn<true>(ids,pos,q,kv,partial);
}
K q4_attn_grouped(const float* pos,const float* q,const u16* kv,float* partial){
    q4_grouped_attn<false>(nullptr,pos,q,kv,partial);
}
K q4_qsa_batch(const float* pos,const float* q,const u16* kv,float* partial,const int* ids){
    q4_grouped_attn<true,true>(ids,pos,q,kv,partial);
}
K q4_attn_batch(const float* pos,const float* q,const u16* kv,float* partial){
    q4_grouped_attn<false,true>(nullptr,pos,q,kv,partial);
}

// ============================================================================
// Global Full-Expert GPU Hot Cache kernels (bit-exact DP4A parity with CPU).
// Slot layout (1,900,544 B = 1.8125 MiB):
//   [0 .. 589,824):        gate (Q4_K 589,824 B or IQ4_XS 557,056 B)
//   [589,824 .. 1,179,648): up   (Q4_K 589,824 B or IQ4_XS 557,056 B)
//   [1,179,648 .. 1,900,544): down (Q5_K 720,896 B)
// ============================================================================
constexpr size_t HOT_UP_OFF = 589824;
constexpr size_t HOT_DOWN_OFF = 1179648;
D int dp_u(int u,int s,int a){asm("dp4a.u32.s32 %0,%1,%2,%0;":"+r"(a):"r"(u),"r"(s));return a;}

// Bit-exact Q4_K gate+up for cached experts (1024 contiguous rows = 512 gate + 512 up).
// Grid: (256, 8), block: 128 threads (4 rows per block). Skips misses immediately.
K q4_hot_gu12(const u8* const* __restrict__ table,const float* __restrict__ ids,
              const int4* __restrict__ q,float* __restrict__ eg,float* __restrict__ eu){
    const u8* w=table[(int)ids[Y]];
    if(!w)return;
    const int row=B*4+T/32;
    const int j=W&7;
    float total=0;
    #pragma unroll
    for(int k=0;k<8;k+=4){
        int b=k+(W>>3);
        const u8* p=w+(size_t)(row*8+b)*144;
        uint4 hdr=__ldg((const uint4*)p);
        int sc,mn;
        if(j<4){
            sc=(hdr.y>>(j*8))&63;
            mn=(hdr.z>>(j*8))&63;
        }else{
            int s=(j-4)*8;
            sc=((hdr.w>>s)&15)|(((hdr.y>>(s+6))&3)<<4);
            mn=((hdr.w>>(s+4))&15)|(((hdr.z>>(s+6))&3)<<4);
        }
        const int4* lo=(const int4*)(p+16+32*(j>>1));
        int d=0;
        int sh=(j&1)*4;
        #pragma unroll
        for(int z=0;z<2;z++){
            int4 l=__ldg(lo+z),x=__ldg(q+(b*8+j)*2+z);
            d=dp_u((l.x>>sh)&0x0f0f0f0f,x.x,d);
            d=dp_u((l.y>>sh)&0x0f0f0f0f,x.y,d);
            d=dp_u((l.z>>sh)&0x0f0f0f0f,x.z,d);
            d=dp_u((l.w>>sh)&0x0f0f0f0f,x.w,d);
        }
        d*=sc;
        int bias=__ldg((const int*)(q+128)+b*8+j)*mn;
        #pragma unroll
        for(int t=4;t;t>>=1){
            d+=__shfl_xor_sync(FULL,d,t,8);
            bias+=__shfl_xor_sync(FULL,bias,t,8);
        }
        float v=__fsub_rn(__fmul_rn(float(d),fp(hdr.x&0xffffu)),
                          __fmul_rn(float(bias),fp(hdr.x>>16)));
        v=__fmul_rn(v,__ldg((const float*)(q+144)+b));
        #pragma unroll
        for(int t=0;t<4;t++)total=__fadd_rn(total,__shfl_sync(FULL,v,t*8));
    }
    if(!W){
        if(row<512)eg[Y*512+row]=total;
        else eu[Y*512+(row-512)]=total;
    }
}

// Bit-exact IQ4_XS gate+up for cached experts in layers 0..8 (136 B/block).
// Uses 4-register PRMT (__byte_perm) LUT lookup with zero shared-memory bank conflicts.
// Grid: (256, 8), block: 128 threads (rows 0..512 gate at +0, rows 512..1024 up at +HOT_UP_OFF).
D int iq4_lut4(unsigned u){
    constexpr unsigned L0=0xbfad9881u,L1=0xf6eaddcfu,L2=0x26190d01u,L3=0x71594535u;
    unsigned t=(u&0x00070007u)|((u>>4)&0x00700070u);
    unsigned sel=t|(t>>8);
    unsigned a0=__byte_perm(L0,L1,sel);
    unsigned a1=__byte_perm(L2,L3,sel);
    unsigned m=((u&0x08080808u)>>3)*0xffu;
    return (int)((a0&~m)|(a1&m));
}
K q4_hot_gu23(const u8* const* __restrict__ table,const float* __restrict__ ids,
              const int4* __restrict__ q,float* __restrict__ eg,float* __restrict__ eu){
    const u8* w=table[(int)ids[Y]];
    if(!w)return;
    const int row=B*4+T/32;
    const u8* mat=row<512?w:(w+HOT_UP_OFF);
    const int rloc=row<512?row:(row-512);
    const int j=W&7;
    float total=0;
    #pragma unroll
    for(int k=0;k<8;k+=4){
        int b=k+(W>>3);
        const u8* p=mat+(size_t)(rloc*8+b)*136;
        uint2 hdr=__ldg((const uint2*)p);
        int hi=(int)(hdr.x>>16);
        int low=(int)((hdr.y>>(4*j))&15);
        int sc=(low|(((hi>>(2*j))&3)<<4))-32;
        const uint2* qs=(const uint2*)(p+8+j*16);
        uint2 p0=__ldg(qs),p1=__ldg(qs+1);
        int4 xl=__ldg(q+(b*8+j)*2),xh=__ldg(q+(b*8+j)*2+1);
        int d=0;
        d=dp(iq4_lut4(p0.x),xl.x,d);
        d=dp(iq4_lut4(p0.x>>4),xh.x,d);
        d=dp(iq4_lut4(p0.y),xl.y,d);
        d=dp(iq4_lut4(p0.y>>4),xh.y,d);
        d=dp(iq4_lut4(p1.x),xl.z,d);
        d=dp(iq4_lut4(p1.x>>4),xh.z,d);
        d=dp(iq4_lut4(p1.y),xl.w,d);
        d=dp(iq4_lut4(p1.y>>4),xh.w,d);
        d*=sc;
        #pragma unroll
        for(int t=4;t;t>>=1)d+=__shfl_xor_sync(FULL,d,t,8);
        float v=__fmul_rn(__fmul_rn(float(d),fp(hdr.x&0xffffu)),__ldg((const float*)(q+144)+b));
        #pragma unroll
        for(int t=0;t<4;t++)total=__fadd_rn(total,__shfl_sync(FULL,v,t*8));
    }
    if(!W){
        if(row<512)eg[Y*512+row]=total;
        else eu[Y*512+(row-512)]=total;
    }
}

// SiLU(gate)*up + exact CPU quant_block packing for cached experts.
// Grid: (2, 8), block: 256 threads (2 blocks of 256 floats per expert).
// Each expert's packed hidden state is 640 bytes (512 i8 + 16 i32 sums + 2 f32 scales + pad).
constexpr int HOT_H_STRIDE = 640;
K q4_hot_silu_quant(const u8* const* __restrict__ table,const float* __restrict__ ids,
                    const float* __restrict__ eg,const float* __restrict__ eu,signed char* __restrict__ out){
    if(!table[(int)ids[Y]])return;
    __shared__ float peaks[8];
    int i=B*256+T;
    float g=eg[Y*512+i],u=eu[Y*512+i];
    // Exact IEEE exp(-g) via FP64 (immune to --use_fast_math __expf degradation).
    float ex=(float)exp(-(double)g);
    float v=__fmul_rn(__fdiv_rn(g,__fadd_rn(1.f,ex)),u);
    float m=mx(fabsf(v));
    if(!W)peaks[T/32]=m;
    __syncthreads();
    float a=mx(W<8?peaks[W]:0.f);
    int q=a>0?__float2int_rn(__fmul_rn(v,__fdiv_rn(127.f,a))):0;
    signed char* dst=out+Y*HOT_H_STRIDE;
    dst[i]=q;
    float s=sum(float(q));
    if(!W)((int*)(dst+512))[i/32]=(int)s;
    if(!T)((float*)(dst+576))[B]=__fdiv_rn(a,127.f);
}

// Bit-exact Q5_K down projection for cached experts (512 -> 2048, 2 blocks of 256 per row).
// Grid: (256, 8), block: 128 threads (8 rows per block, 16 lanes per row = 2 blocks x 8 sub-blocks).
K q4_hot_down13(const u8* const* __restrict__ table,const float* __restrict__ ids,
                const signed char* __restrict__ h_all,float* __restrict__ ex){
    const u8* w=table[(int)ids[Y]];
    if(!w)return;
    const u8* down=w+HOT_DOWN_OFF;
    const int row=B*8+T/16;
    const int lane16=T&15;
    const int b=lane16>>3; // 0 or 1
    const int j=lane16&7;  // 0..7 sub-block
    const u8* p=down+(size_t)(row*2+b)*176;
    uint4 hdr=__ldg((const uint4*)p);
    int sc,mn;
    if(j<4){
        sc=(hdr.y>>(j*8))&63;
        mn=(hdr.z>>(j*8))&63;
    }else{
        int s=(j-4)*8;
        sc=((hdr.w>>s)&15)|(((hdr.y>>(s+6))&3)<<4);
        mn=((hdr.w>>(s+4))&15)|(((hdr.z>>(s+6))&3)<<4);
    }
    const int4* lo=(const int4*)(p+48+32*(j>>1));
    const int4* hi=(const int4*)(p+16);
    const int4* q=(const int4*)(h_all+Y*HOT_H_STRIDE);
    int sh=(j&1)*4;
    int d=0;
    #pragma unroll
    for(int z=0;z<2;z++){
        int4 l=__ldg(lo+z),hb=__ldg(hi+z),x=__ldg(q+(b*8+j)*2+z);
        int qx=((l.x>>sh)&0x0f0f0f0f)|(((hb.x>>j)&0x01010101)<<4);
        int qy=((l.y>>sh)&0x0f0f0f0f)|(((hb.y>>j)&0x01010101)<<4);
        int qz=((l.z>>sh)&0x0f0f0f0f)|(((hb.z>>j)&0x01010101)<<4);
        int qw=((l.w>>sh)&0x0f0f0f0f)|(((hb.w>>j)&0x01010101)<<4);
        d=dp_u(qx,x.x,d);
        d=dp_u(qy,x.y,d);
        d=dp_u(qz,x.z,d);
        d=dp_u(qw,x.w,d);
    }
    d*=sc;
    const int* sums=(const int*)(h_all+Y*HOT_H_STRIDE+512);
    const float* scales=(const float*)(h_all+Y*HOT_H_STRIDE+576);
    int bias=__ldg(sums+b*8+j)*mn;
    #pragma unroll
    for(int t=4;t;t>>=1){
        d+=__shfl_xor_sync(FULL,d,t,8);
        bias+=__shfl_xor_sync(FULL,bias,t,8);
    }
    float v=__fsub_rn(__fmul_rn(float(d),fp(hdr.x&0xffffu)),
                      __fmul_rn(float(bias),fp(hdr.x>>16)));
    v=__fmul_rn(v,__ldg(scales+b));
    float v1=__shfl_xor_sync(FULL,v,8,16);
    if(!lane16)ex[Y*2048+row]=__fadd_rn(v,v1);
}

// Bit-exact hybrid FFN finish: sums GPU cached hit experts (ex) and CPU miss
// experts (cpu_ex, pre-scaled by router weight) in exact rank order 0..8.
K q4_finish_ffn_hot(float* __restrict__ streams,const float* __restrict__ cpu_ex,const float* __restrict__ ex,
                    const float* __restrict__ ids,const u8* const* __restrict__ table,
                    const float* __restrict__ shared,const float* __restrict__ score,const float* __restrict__ inject){
    int i=B*256+T;
    float v=0;
    #pragma unroll
    for(int h=0;h<8;h++){
        float term=table[(int)ids[h]]?__fmul_rn(ex[2048*h+i],ids[h+8]):cpu_ex[2048*h+i];
        v=__fadd_rn(v,term);
    }
    v+=shared[i]*sig(*score);
    #pragma unroll
    for(int j=0;j<4;j++)streams[j*2048+i]+=v*inject[j];
}

// ============================================================================
// Batched Prefill Hot-Cache DP4A Kernels (bit-exact with CPU batch_exact).
// ============================================================================
constexpr int HOT_Q_STRIDE = 2560; // 160 int4s per token (>= 2336 B)

// Exact counterpart to hot_quant across `n` prefill tokens. Grid: (8, n), block: 256.
K q4_hot_quant_rows(const float* __restrict__ x,signed char* __restrict__ out){
    __shared__ float peaks[8];
    int i=B*256+T;
    float v=x[(size_t)Y*2048+i],m=mx(fabsf(v));
    if(!W)peaks[T/32]=m;
    __syncthreads();
    float a=mx(W<8?peaks[W]:0.f);
    int q=a>0?__float2int_rn(__fmul_rn(v,__fdiv_rn(127.f,a))):0;
    signed char* dst=out+(size_t)Y*HOT_Q_STRIDE;
    dst[i]=q;
    float s=sum(float(q));
    if(!W)((int*)(dst+2048))[i/32]=(int)s;
    if(!T)((float*)(dst+2304))[B]=__fdiv_rn(a,127.f);
}

// Enqueue ONLY cached (hit) expert slots for batched prefill. Grid: ceil(8*n/256), block: 256.
K q4_enqueue_hot(const float* __restrict__ ids,const u8* const* __restrict__ table,
                 int* __restrict__ queues,int* __restrict__ counts,int n){
    int slot=B*256+T;
    if(slot>=8*n)return;
    int e=(int)ids[(slot/8)*16+(slot%8)];
    if(!table[e])return;
    int k=atomicAdd(counts+e,1);
    queues[e*n+k]=slot;
}

// Grouped 8-token Q4_K gate+up for cached prefill experts. Grid: (256, max_tiles), block: 128.
K q4_hot_gu12_grp(const u8* const* __restrict__ table,const int4* __restrict__ q_rows,
                  float* __restrict__ eg,float* __restrict__ eu,int n,
                  const int* __restrict__ queues,const int* __restrict__ counts,const int* __restrict__ tiles){
    __shared__ int sh_tok[8];
    __shared__ int sh_slot[8];
    __shared__ int sh_valid;
    __shared__ const u8* sh_w;
    if(!T){
        if(Y>=tiles[0]){sh_valid=0;}
        else{
            int tile=tiles[1+Y];
            int e=tile&255,s=tile>>8;
            sh_w=table[e];
            int v=min(8,counts[e]-s);
            sh_valid=sh_w?v:0;
            for(int m=0;m<sh_valid;m++){
                int sl=queues[e*n+s+m];
                sh_slot[m]=sl;
                sh_tok[m]=sl>>3;
            }
        }
    }
    __syncthreads();
    int valid=sh_valid;
    if(!valid)return;
    const u8* w=sh_w;
    const int row=B*4+T/32;
    const int j=W&7;
    const int sh=(j&1)*4;
    float total[8]={};
    #pragma unroll
    for(int k=0;k<8;k+=4){
        int b=k+(W>>3);
        const u8* p=w+(size_t)(row*8+b)*144;
        uint4 hdr=__ldg((const uint4*)p);
        int sc,mn;
        if(j<4){
            sc=(hdr.y>>(j*8))&63;
            mn=(hdr.z>>(j*8))&63;
        }else{
            int s=(j-4)*8;
            sc=((hdr.w>>s)&15)|(((hdr.y>>(s+6))&3)<<4);
            mn=((hdr.w>>(s+4))&15)|(((hdr.z>>(s+6))&3)<<4);
        }
        const int4* lo=(const int4*)(p+16+32*(j>>1));
        int4 l0=__ldg(lo),l1=__ldg(lo+1);
        int q0x=(l0.x>>sh)&0x0f0f0f0f,q0y=(l0.y>>sh)&0x0f0f0f0f,q0z=(l0.z>>sh)&0x0f0f0f0f,q0w=(l0.w>>sh)&0x0f0f0f0f;
        int q1x=(l1.x>>sh)&0x0f0f0f0f,q1y=(l1.y>>sh)&0x0f0f0f0f,q1z=(l1.z>>sh)&0x0f0f0f0f,q1w=(l1.w>>sh)&0x0f0f0f0f;
        float dh=fp(hdr.x&0xffffu),mh=fp(hdr.x>>16);
        #pragma unroll 1
        for(int m=0;m<valid;m++){
            const int4* q=q_rows+(size_t)sh_tok[m]*160;
            int4 x0=__ldg(q+(b*8+j)*2),x1=__ldg(q+(b*8+j)*2+1);
            int d=0;
            d=dp_u(q0x,x0.x,d);d=dp_u(q0y,x0.y,d);d=dp_u(q0z,x0.z,d);d=dp_u(q0w,x0.w,d);
            d=dp_u(q1x,x1.x,d);d=dp_u(q1y,x1.y,d);d=dp_u(q1z,x1.z,d);d=dp_u(q1w,x1.w,d);
            d*=sc;
            int bias=__ldg((const int*)(q+128)+b*8+j)*mn;
            #pragma unroll
            for(int t=4;t;t>>=1){
                d+=__shfl_xor_sync(FULL,d,t,8);
                bias+=__shfl_xor_sync(FULL,bias,t,8);
            }
            float v=__fsub_rn(__fmul_rn(float(d),dh),__fmul_rn(float(bias),mh));
            v=__fmul_rn(v,__ldg((const float*)(q+144)+b));
            #pragma unroll
            for(int t=0;t<4;t++)total[m]=__fadd_rn(total[m],__shfl_sync(FULL,v,t*8));
        }
    }
    if(!W){
        for(int m=0;m<valid;m++){
            int sl=sh_slot[m];
            if(row<512)eg[(size_t)sl*512+row]=total[m];
            else eu[(size_t)sl*512+(row-512)]=total[m];
        }
    }
}

// Grouped 8-token IQ4_XS gate+up for cached prefill experts (layers 0..8). Grid: (256, max_tiles), block: 128.
K q4_hot_gu23_grp(const u8* const* __restrict__ table,const int4* __restrict__ q_rows,
                  float* __restrict__ eg,float* __restrict__ eu,int n,
                  const int* __restrict__ queues,const int* __restrict__ counts,const int* __restrict__ tiles){
    __shared__ int sh_tok[8];
    __shared__ int sh_slot[8];
    __shared__ int sh_valid;
    __shared__ const u8* sh_w;
    if(!T){
        if(Y>=tiles[0]){sh_valid=0;}
        else{
            int tile=tiles[1+Y];
            int e=tile&255,s=tile>>8;
            sh_w=table[e];
            int v=min(8,counts[e]-s);
            sh_valid=sh_w?v:0;
            for(int m=0;m<sh_valid;m++){
                int sl=queues[e*n+s+m];
                sh_slot[m]=sl;
                sh_tok[m]=sl>>3;
            }
        }
    }
    __syncthreads();
    int valid=sh_valid;
    if(!valid)return;
    const int row=B*4+T/32;
    const u8* mat=row<512?sh_w:(sh_w+HOT_UP_OFF);
    const int rloc=row<512?row:(row-512);
    const int j=W&7;
    float total[8]={};
    #pragma unroll
    for(int k=0;k<8;k+=4){
        int b=k+(W>>3);
        const u8* p=mat+(size_t)(rloc*8+b)*136;
        uint2 hdr=__ldg((const uint2*)p);
        int hi=(int)(hdr.x>>16);
        int low=(int)((hdr.y>>(4*j))&15);
        int sc=(low|(((hi>>(2*j))&3)<<4))-32;
        const uint2* qs=(const uint2*)(p+8+j*16);
        uint2 p0=__ldg(qs),p1=__ldg(qs+1);
        int wl0=iq4_lut4(p0.x),wh0=iq4_lut4(p0.x>>4);
        int wl1=iq4_lut4(p0.y),wh1=iq4_lut4(p0.y>>4);
        int wl2=iq4_lut4(p1.x),wh2=iq4_lut4(p1.x>>4);
        int wl3=iq4_lut4(p1.y),wh3=iq4_lut4(p1.y>>4);
        float dh=fp(hdr.x&0xffffu);
        #pragma unroll 1
        for(int m=0;m<valid;m++){
            const int4* q=q_rows+(size_t)sh_tok[m]*160;
            int4 xl=__ldg(q+(b*8+j)*2),xh=__ldg(q+(b*8+j)*2+1);
            int d=0;
            d=dp(wl0,xl.x,d);d=dp(wh0,xh.x,d);
            d=dp(wl1,xl.y,d);d=dp(wh1,xh.y,d);
            d=dp(wl2,xl.z,d);d=dp(wh2,xh.z,d);
            d=dp(wl3,xl.w,d);d=dp(wh3,xh.w,d);
            d*=sc;
            #pragma unroll
            for(int t=4;t;t>>=1)d+=__shfl_xor_sync(FULL,d,t,8);
            float v=__fmul_rn(__fmul_rn(float(d),dh),__ldg((const float*)(q+144)+b));
            #pragma unroll
            for(int t=0;t<4;t++)total[m]=__fadd_rn(total[m],__shfl_sync(FULL,v,t*8));
        }
    }
    if(!W){
        for(int m=0;m<valid;m++){
            int sl=sh_slot[m];
            if(row<512)eg[(size_t)sl*512+row]=total[m];
            else eu[(size_t)sl*512+(row-512)]=total[m];
        }
    }
}

// Grouped 32-token Q4_K gate+up for cached prefill experts (up to 4x fewer GDDR5 reads).
// Grid: (256, max_tiles), block: 128. Preserves exact bit-for-bit accumulation order.
K q4_hot_gu12_grp32(const u8* const* __restrict__ table,const int4* __restrict__ q_rows,
                    float* __restrict__ eg,float* __restrict__ eu,int n,
                    const int* __restrict__ queues,const int* __restrict__ counts,const int* __restrict__ tiles){
    __shared__ int sh_tok[32];
    __shared__ int sh_slot[32];
    __shared__ int sh_valid;
    __shared__ const u8* sh_w;
    __shared__ float sh_acc[4][32];
    if(!T){
        if(Y>=tiles[0]){sh_valid=0;}
        else{
            int tile=tiles[1+Y];
            int e=tile&255,s=tile>>8;
            sh_w=table[e];
            int v=min(32,counts[e]-s);
            sh_valid=sh_w?v:0;
            for(int m=0;m<sh_valid;m++){
                int sl=queues[e*n+s+m];
                sh_slot[m]=sl;
                sh_tok[m]=sl>>3;
            }
        }
    }
    __syncthreads();
    int valid=sh_valid;
    if(!valid)return;
    const u8* w=sh_w;
    const int warp=T>>5;
    const int row=B*4+warp;
    const int j=W&7;
    const int sh=(j&1)*4;
    #pragma unroll
    for(int k=0;k<8;k+=4){
        int b=k+(W>>3);
        const u8* p=w+(size_t)(row*8+b)*144;
        uint4 hdr=__ldg((const uint4*)p);
        int sc,mn;
        if(j<4){
            sc=(hdr.y>>(j*8))&63;
            mn=(hdr.z>>(j*8))&63;
        }else{
            int s=(j-4)*8;
            sc=((hdr.w>>s)&15)|(((hdr.y>>(s+6))&3)<<4);
            mn=((hdr.w>>(s+4))&15)|(((hdr.z>>(s+6))&3)<<4);
        }
        const int4* lo=(const int4*)(p+16+32*(j>>1));
        int4 l0=__ldg(lo),l1=__ldg(lo+1);
        int q0x=(l0.x>>sh)&0x0f0f0f0f,q0y=(l0.y>>sh)&0x0f0f0f0f,q0z=(l0.z>>sh)&0x0f0f0f0f,q0w=(l0.w>>sh)&0x0f0f0f0f;
        int q1x=(l1.x>>sh)&0x0f0f0f0f,q1y=(l1.y>>sh)&0x0f0f0f0f,q1z=(l1.z>>sh)&0x0f0f0f0f,q1w=(l1.w>>sh)&0x0f0f0f0f;
        float dh=fp(hdr.x&0xffffu),mh=fp(hdr.x>>16);
        int m=0;
        for(;m+3<valid;m+=4){
            const int4* q0=q_rows+(size_t)sh_tok[m]*160;
            const int4* q1=q_rows+(size_t)sh_tok[m+1]*160;
            const int4* q2=q_rows+(size_t)sh_tok[m+2]*160;
            const int4* q3=q_rows+(size_t)sh_tok[m+3]*160;
            int off=(b*8+j)*2;
            int4 x0a=__ldg(q0+off),x0b=__ldg(q0+off+1);
            int4 x1a=__ldg(q1+off),x1b=__ldg(q1+off+1);
            int4 x2a=__ldg(q2+off),x2b=__ldg(q2+off+1);
            int4 x3a=__ldg(q3+off),x3b=__ldg(q3+off+1);
            int d0=0,d1=0,d2=0,d3=0;
            d0=dp_u(q0x,x0a.x,d0);d0=dp_u(q0y,x0a.y,d0);d0=dp_u(q0z,x0a.z,d0);d0=dp_u(q0w,x0a.w,d0);
            d0=dp_u(q1x,x0b.x,d0);d0=dp_u(q1y,x0b.y,d0);d0=dp_u(q1z,x0b.z,d0);d0=dp_u(q1w,x0b.w,d0);
            d1=dp_u(q0x,x1a.x,d1);d1=dp_u(q0y,x1a.y,d1);d1=dp_u(q0z,x1a.z,d1);d1=dp_u(q0w,x1a.w,d1);
            d1=dp_u(q1x,x1b.x,d1);d1=dp_u(q1y,x1b.y,d1);d1=dp_u(q1z,x1b.z,d1);d1=dp_u(q1w,x1b.w,d1);
            d2=dp_u(q0x,x2a.x,d2);d2=dp_u(q0y,x2a.y,d2);d2=dp_u(q0z,x2a.z,d2);d2=dp_u(q0w,x2a.w,d2);
            d2=dp_u(q1x,x2b.x,d2);d2=dp_u(q1y,x2b.y,d2);d2=dp_u(q1z,x2b.z,d2);d2=dp_u(q1w,x2b.w,d2);
            d3=dp_u(q0x,x3a.x,d3);d3=dp_u(q0y,x3a.y,d3);d3=dp_u(q0z,x3a.z,d3);d3=dp_u(q0w,x3a.w,d3);
            d3=dp_u(q1x,x3b.x,d3);d3=dp_u(q1y,x3b.y,d3);d3=dp_u(q1z,x3b.z,d3);d3=dp_u(q1w,x3b.w,d3);
            d0*=sc;d1*=sc;d2*=sc;d3*=sc;
            int b0=__ldg((const int*)(q0+128)+b*8+j)*mn;
            int b1=__ldg((const int*)(q1+128)+b*8+j)*mn;
            int b2=__ldg((const int*)(q2+128)+b*8+j)*mn;
            int b3=__ldg((const int*)(q3+128)+b*8+j)*mn;
            #pragma unroll
            for(int t=4;t;t>>=1){
                d0+=__shfl_xor_sync(FULL,d0,t,8);b0+=__shfl_xor_sync(FULL,b0,t,8);
                d1+=__shfl_xor_sync(FULL,d1,t,8);b1+=__shfl_xor_sync(FULL,b1,t,8);
                d2+=__shfl_xor_sync(FULL,d2,t,8);b2+=__shfl_xor_sync(FULL,b2,t,8);
                d3+=__shfl_xor_sync(FULL,d3,t,8);b3+=__shfl_xor_sync(FULL,b3,t,8);
            }
            float v0=__fmul_rn(__fsub_rn(__fmul_rn(float(d0),dh),__fmul_rn(float(b0),mh)),__ldg((const float*)(q0+144)+b));
            float v1=__fmul_rn(__fsub_rn(__fmul_rn(float(d1),dh),__fmul_rn(float(b1),mh)),__ldg((const float*)(q1+144)+b));
            float v2=__fmul_rn(__fsub_rn(__fmul_rn(float(d2),dh),__fmul_rn(float(b2),mh)),__ldg((const float*)(q2+144)+b));
            float v3=__fmul_rn(__fsub_rn(__fmul_rn(float(d3),dh),__fmul_rn(float(b3),mh)),__ldg((const float*)(q3+144)+b));
            float tot0=(k==0||W)?0.f:sh_acc[warp][m];
            float tot1=(k==0||W)?0.f:sh_acc[warp][m+1];
            float tot2=(k==0||W)?0.f:sh_acc[warp][m+2];
            float tot3=(k==0||W)?0.f:sh_acc[warp][m+3];
            #pragma unroll
            for(int t=0;t<4;t++){
                tot0=__fadd_rn(tot0,__shfl_sync(FULL,v0,t*8));
                tot1=__fadd_rn(tot1,__shfl_sync(FULL,v1,t*8));
                tot2=__fadd_rn(tot2,__shfl_sync(FULL,v2,t*8));
                tot3=__fadd_rn(tot3,__shfl_sync(FULL,v3,t*8));
            }
            if(!W){
                if(k==0){
                    sh_acc[warp][m]=tot0;sh_acc[warp][m+1]=tot1;
                    sh_acc[warp][m+2]=tot2;sh_acc[warp][m+3]=tot3;
                }else{
                    float* dst=row<512?eg:eu;
                    int rdst=row<512?row:(row-512);
                    dst[(size_t)sh_slot[m]*512+rdst]=tot0;
                    dst[(size_t)sh_slot[m+1]*512+rdst]=tot1;
                    dst[(size_t)sh_slot[m+2]*512+rdst]=tot2;
                    dst[(size_t)sh_slot[m+3]*512+rdst]=tot3;
                }
            }
        }
        for(;m<valid;m++){
            const int4* q=q_rows+(size_t)sh_tok[m]*160;
            int4 x0=__ldg(q+(b*8+j)*2),x1=__ldg(q+(b*8+j)*2+1);
            int d=0;
            d=dp_u(q0x,x0.x,d);d=dp_u(q0y,x0.y,d);d=dp_u(q0z,x0.z,d);d=dp_u(q0w,x0.w,d);
            d=dp_u(q1x,x1.x,d);d=dp_u(q1y,x1.y,d);d=dp_u(q1z,x1.z,d);d=dp_u(q1w,x1.w,d);
            d*=sc;
            int bias=__ldg((const int*)(q+128)+b*8+j)*mn;
            #pragma unroll
            for(int t=4;t;t>>=1){
                d+=__shfl_xor_sync(FULL,d,t,8);
                bias+=__shfl_xor_sync(FULL,bias,t,8);
            }
            float v=__fsub_rn(__fmul_rn(float(d),dh),__fmul_rn(float(bias),mh));
            v=__fmul_rn(v,__ldg((const float*)(q+144)+b));
            float tot=(k==0||W)?0.f:sh_acc[warp][m];
            #pragma unroll
            for(int t=0;t<4;t++)tot=__fadd_rn(tot,__shfl_sync(FULL,v,t*8));
            if(!W){
                if(k==0)sh_acc[warp][m]=tot;
                else{
                    int sl=sh_slot[m];
                    if(row<512)eg[(size_t)sl*512+row]=tot;
                    else eu[(size_t)sl*512+(row-512)]=tot;
                }
            }
        }
    }
}

// Grouped 32-token IQ4_XS gate+up for cached prefill experts (layers 0..8).
K q4_hot_gu23_grp32(const u8* const* __restrict__ table,const int4* __restrict__ q_rows,
                    float* __restrict__ eg,float* __restrict__ eu,int n,
                    const int* __restrict__ queues,const int* __restrict__ counts,const int* __restrict__ tiles){
    __shared__ int sh_tok[32];
    __shared__ int sh_slot[32];
    __shared__ int sh_valid;
    __shared__ const u8* sh_w;
    __shared__ float sh_acc[4][32];
    if(!T){
        if(Y>=tiles[0]){sh_valid=0;}
        else{
            int tile=tiles[1+Y];
            int e=tile&255,s=tile>>8;
            sh_w=table[e];
            int v=min(32,counts[e]-s);
            sh_valid=sh_w?v:0;
            for(int m=0;m<sh_valid;m++){
                int sl=queues[e*n+s+m];
                sh_slot[m]=sl;
                sh_tok[m]=sl>>3;
            }
        }
    }
    __syncthreads();
    int valid=sh_valid;
    if(!valid)return;
    const int warp=T>>5;
    const int row=B*4+warp;
    const u8* mat=row<512?sh_w:(sh_w+HOT_UP_OFF);
    const int rloc=row<512?row:(row-512);
    const int j=W&7;
    #pragma unroll
    for(int k=0;k<8;k+=4){
        int b=k+(W>>3);
        const u8* p=mat+(size_t)(rloc*8+b)*136;
        uint2 hdr=__ldg((const uint2*)p);
        int hi=(int)(hdr.x>>16);
        int low=(int)((hdr.y>>(4*j))&15);
        int sc=(low|(((hi>>(2*j))&3)<<4))-32;
        const uint2* qs=(const uint2*)(p+8+j*16);
        uint2 p0=__ldg(qs),p1=__ldg(qs+1);
        int wl0=iq4_lut4(p0.x),wh0=iq4_lut4(p0.x>>4);
        int wl1=iq4_lut4(p0.y),wh1=iq4_lut4(p0.y>>4);
        int wl2=iq4_lut4(p1.x),wh2=iq4_lut4(p1.x>>4);
        int wl3=iq4_lut4(p1.y),wh3=iq4_lut4(p1.y>>4);
        float dh=fp(hdr.x&0xffffu);
        int m=0;
        for(;m+3<valid;m+=4){
            const int4* q0=q_rows+(size_t)sh_tok[m]*160;
            const int4* q1=q_rows+(size_t)sh_tok[m+1]*160;
            const int4* q2=q_rows+(size_t)sh_tok[m+2]*160;
            const int4* q3=q_rows+(size_t)sh_tok[m+3]*160;
            int off=(b*8+j)*2;
            int4 x0l=__ldg(q0+off),x0h=__ldg(q0+off+1);
            int4 x1l=__ldg(q1+off),x1h=__ldg(q1+off+1);
            int4 x2l=__ldg(q2+off),x2h=__ldg(q2+off+1);
            int4 x3l=__ldg(q3+off),x3h=__ldg(q3+off+1);
            int d0=0,d1=0,d2=0,d3=0;
            d0=dp(wl0,x0l.x,d0);d0=dp(wh0,x0h.x,d0);d0=dp(wl1,x0l.y,d0);d0=dp(wh1,x0h.y,d0);
            d0=dp(wl2,x0l.z,d0);d0=dp(wh2,x0h.z,d0);d0=dp(wl3,x0l.w,d0);d0=dp(wh3,x0h.w,d0);
            d1=dp(wl0,x1l.x,d1);d1=dp(wh0,x1h.x,d1);d1=dp(wl1,x1l.y,d1);d1=dp(wh1,x1h.y,d1);
            d1=dp(wl2,x1l.z,d1);d1=dp(wh2,x1h.z,d1);d1=dp(wl3,x1l.w,d1);d1=dp(wh3,x1h.w,d1);
            d2=dp(wl0,x2l.x,d2);d2=dp(wh0,x2h.x,d2);d2=dp(wl1,x2l.y,d2);d2=dp(wh1,x2h.y,d2);
            d2=dp(wl2,x2l.z,d2);d2=dp(wh2,x2h.z,d2);d2=dp(wl3,x2l.w,d2);d2=dp(wh3,x2h.w,d2);
            d3=dp(wl0,x3l.x,d3);d3=dp(wh0,x3h.x,d3);d3=dp(wl1,x3l.y,d3);d3=dp(wh1,x3h.y,d3);
            d3=dp(wl2,x3l.z,d3);d3=dp(wh2,x3h.z,d3);d3=dp(wl3,x3l.w,d3);d3=dp(wh3,x3h.w,d3);
            d0*=sc;d1*=sc;d2*=sc;d3*=sc;
            #pragma unroll
            for(int t=4;t;t>>=1){
                d0+=__shfl_xor_sync(FULL,d0,t,8);
                d1+=__shfl_xor_sync(FULL,d1,t,8);
                d2+=__shfl_xor_sync(FULL,d2,t,8);
                d3+=__shfl_xor_sync(FULL,d3,t,8);
            }
            float v0=__fmul_rn(__fmul_rn(float(d0),dh),__ldg((const float*)(q0+144)+b));
            float v1=__fmul_rn(__fmul_rn(float(d1),dh),__ldg((const float*)(q1+144)+b));
            float v2=__fmul_rn(__fmul_rn(float(d2),dh),__ldg((const float*)(q2+144)+b));
            float v3=__fmul_rn(__fmul_rn(float(d3),dh),__ldg((const float*)(q3+144)+b));
            float tot0=(k==0||W)?0.f:sh_acc[warp][m];
            float tot1=(k==0||W)?0.f:sh_acc[warp][m+1];
            float tot2=(k==0||W)?0.f:sh_acc[warp][m+2];
            float tot3=(k==0||W)?0.f:sh_acc[warp][m+3];
            #pragma unroll
            for(int t=0;t<4;t++){
                tot0=__fadd_rn(tot0,__shfl_sync(FULL,v0,t*8));
                tot1=__fadd_rn(tot1,__shfl_sync(FULL,v1,t*8));
                tot2=__fadd_rn(tot2,__shfl_sync(FULL,v2,t*8));
                tot3=__fadd_rn(tot3,__shfl_sync(FULL,v3,t*8));
            }
            if(!W){
                if(k==0){
                    sh_acc[warp][m]=tot0;sh_acc[warp][m+1]=tot1;
                    sh_acc[warp][m+2]=tot2;sh_acc[warp][m+3]=tot3;
                }else{
                    float* dst=row<512?eg:eu;
                    int rdst=row<512?row:(row-512);
                    dst[(size_t)sh_slot[m]*512+rdst]=tot0;
                    dst[(size_t)sh_slot[m+1]*512+rdst]=tot1;
                    dst[(size_t)sh_slot[m+2]*512+rdst]=tot2;
                    dst[(size_t)sh_slot[m+3]*512+rdst]=tot3;
                }
            }
        }
        for(;m<valid;m++){
            const int4* q=q_rows+(size_t)sh_tok[m]*160;
            int4 xl=__ldg(q+(b*8+j)*2),xh=__ldg(q+(b*8+j)*2+1);
            int d=0;
            d=dp(wl0,xl.x,d);d=dp(wh0,xh.x,d);
            d=dp(wl1,xl.y,d);d=dp(wh1,xh.y,d);
            d=dp(wl2,xl.z,d);d=dp(wh2,xh.z,d);
            d=dp(wl3,xl.w,d);d=dp(wh3,xh.w,d);
            d*=sc;
            #pragma unroll
            for(int t=4;t;t>>=1)d+=__shfl_xor_sync(FULL,d,t,8);
            float v=__fmul_rn(__fmul_rn(float(d),dh),__ldg((const float*)(q+144)+b));
            float tot=(k==0||W)?0.f:sh_acc[warp][m];
            #pragma unroll
            for(int t=0;t<4;t++)tot=__fadd_rn(tot,__shfl_sync(FULL,v,t*8));
            if(!W){
                if(k==0)sh_acc[warp][m]=tot;
                else{
                    int sl=sh_slot[m];
                    if(row<512)eg[(size_t)sl*512+row]=tot;
                    else eu[(size_t)sl*512+(row-512)]=tot;
                }
            }
        }
    }
}

// Batched SiLU(gate)*up + exact CPU quant_block for cached prefill slots. Grid: (2, 8*n), block: 256.
K q4_hot_silu_quant_rows(const u8* const* __restrict__ table,const float* __restrict__ ids,
                         const float* __restrict__ eg,const float* __restrict__ eu,signed char* __restrict__ out){
    int e=(int)ids[(Y/8)*16+(Y%8)];
    if(!table[e])return;
    __shared__ float peaks[8];
    int i=B*256+T;
    float g=eg[(size_t)Y*512+i],u=eu[(size_t)Y*512+i];
    float ex=(float)exp(-(double)g);
    float v=__fmul_rn(__fdiv_rn(g,__fadd_rn(1.f,ex)),u);
    float m=mx(fabsf(v));
    if(!W)peaks[T/32]=m;
    __syncthreads();
    float a=mx(W<8?peaks[W]:0.f);
    int q=a>0?__float2int_rn(__fmul_rn(v,__fdiv_rn(127.f,a))):0;
    signed char* dst=out+(size_t)Y*HOT_H_STRIDE;
    dst[i]=q;
    float s=sum(float(q));
    if(!W)((int*)(dst+512))[i/32]=(int)s;
    if(!T)((float*)(dst+576))[B]=__fdiv_rn(a,127.f);
}

// Grouped 8-token Q5_K down projection for cached prefill experts. Grid: (256, max_tiles), block: 128.
K q4_hot_down13_grp(const u8* const* __restrict__ table,const signed char* __restrict__ h_all,
                    float* __restrict__ ex,int n,
                    const int* __restrict__ queues,const int* __restrict__ counts,const int* __restrict__ tiles){
    __shared__ int sh_slot[8];
    __shared__ int sh_valid;
    __shared__ const u8* sh_down;
    if(!T){
        if(Y>=tiles[0]){sh_valid=0;}
        else{
            int tile=tiles[1+Y];
            int e=tile&255,s=tile>>8;
            const u8* w=table[e];
            sh_down=w?(w+HOT_DOWN_OFF):nullptr;
            int v=min(8,counts[e]-s);
            sh_valid=w?v:0;
            for(int m=0;m<sh_valid;m++)sh_slot[m]=queues[e*n+s+m];
        }
    }
    __syncthreads();
    int valid=sh_valid;
    if(!valid)return;
    const u8* down=sh_down;
    const int row=B*8+T/16;
    const int lane16=T&15;
    const int b=lane16>>3;
    const int j=lane16&7;
    const u8* p=down+(size_t)(row*2+b)*176;
    uint4 hdr=__ldg((const uint4*)p);
    int sc,mn;
    if(j<4){
        sc=(hdr.y>>(j*8))&63;
        mn=(hdr.z>>(j*8))&63;
    }else{
        int s=(j-4)*8;
        sc=((hdr.w>>s)&15)|(((hdr.y>>(s+6))&3)<<4);
        mn=((hdr.w>>(s+4))&15)|(((hdr.z>>(s+6))&3)<<4);
    }
    const int4* lo=(const int4*)(p+48+32*(j>>1));
    const int4* hi=(const int4*)(p+16);
    int sh=(j&1)*4;
    int4 l0=__ldg(lo),h0=__ldg(hi),l1=__ldg(lo+1),h1=__ldg(hi+1);
    int q0x=((l0.x>>sh)&0x0f0f0f0f)|(((h0.x>>j)&0x01010101)<<4);
    int q0y=((l0.y>>sh)&0x0f0f0f0f)|(((h0.y>>j)&0x01010101)<<4);
    int q0z=((l0.z>>sh)&0x0f0f0f0f)|(((h0.z>>j)&0x01010101)<<4);
    int q0w=((l0.w>>sh)&0x0f0f0f0f)|(((h0.w>>j)&0x01010101)<<4);
    int q1x=((l1.x>>sh)&0x0f0f0f0f)|(((h1.x>>j)&0x01010101)<<4);
    int q1y=((l1.y>>sh)&0x0f0f0f0f)|(((h1.y>>j)&0x01010101)<<4);
    int q1z=((l1.z>>sh)&0x0f0f0f0f)|(((h1.z>>j)&0x01010101)<<4);
    int q1w=((l1.w>>sh)&0x0f0f0f0f)|(((h1.w>>j)&0x01010101)<<4);
    float dh=fp(hdr.x&0xffffu),mh=fp(hdr.x>>16);
    int m=0;
    for(;m+3<valid;m+=4){
        int sl0=sh_slot[m],sl1=sh_slot[m+1],sl2=sh_slot[m+2],sl3=sh_slot[m+3];
        const signed char* h0s=h_all+(size_t)sl0*HOT_H_STRIDE;
        const signed char* h1s=h_all+(size_t)sl1*HOT_H_STRIDE;
        const signed char* h2s=h_all+(size_t)sl2*HOT_H_STRIDE;
        const signed char* h3s=h_all+(size_t)sl3*HOT_H_STRIDE;
        int off=(b*8+j)*2;
        int4 x0a=__ldg((const int4*)h0s+off),x0b=__ldg((const int4*)h0s+off+1);
        int4 x1a=__ldg((const int4*)h1s+off),x1b=__ldg((const int4*)h1s+off+1);
        int4 x2a=__ldg((const int4*)h2s+off),x2b=__ldg((const int4*)h2s+off+1);
        int4 x3a=__ldg((const int4*)h3s+off),x3b=__ldg((const int4*)h3s+off+1);
        int d0=0,d1=0,d2=0,d3=0;
        d0=dp_u(q0x,x0a.x,d0);d0=dp_u(q0y,x0a.y,d0);d0=dp_u(q0z,x0a.z,d0);d0=dp_u(q0w,x0a.w,d0);
        d0=dp_u(q1x,x0b.x,d0);d0=dp_u(q1y,x0b.y,d0);d0=dp_u(q1z,x0b.z,d0);d0=dp_u(q1w,x0b.w,d0);
        d1=dp_u(q0x,x1a.x,d1);d1=dp_u(q0y,x1a.y,d1);d1=dp_u(q0z,x1a.z,d1);d1=dp_u(q0w,x1a.w,d1);
        d1=dp_u(q1x,x1b.x,d1);d1=dp_u(q1y,x1b.y,d1);d1=dp_u(q1z,x1b.z,d1);d1=dp_u(q1w,x1b.w,d1);
        d2=dp_u(q0x,x2a.x,d2);d2=dp_u(q0y,x2a.y,d2);d2=dp_u(q0z,x2a.z,d2);d2=dp_u(q0w,x2a.w,d2);
        d2=dp_u(q1x,x2b.x,d2);d2=dp_u(q1y,x2b.y,d2);d2=dp_u(q1z,x2b.z,d2);d2=dp_u(q1w,x2b.w,d2);
        d3=dp_u(q0x,x3a.x,d3);d3=dp_u(q0y,x3a.y,d3);d3=dp_u(q0z,x3a.z,d3);d3=dp_u(q0w,x3a.w,d3);
        d3=dp_u(q1x,x3b.x,d3);d3=dp_u(q1y,x3b.y,d3);d3=dp_u(q1z,x3b.z,d3);d3=dp_u(q1w,x3b.w,d3);
        d0*=sc;d1*=sc;d2*=sc;d3*=sc;
        int b0=__ldg((const int*)(h0s+512)+b*8+j)*mn;
        int b1=__ldg((const int*)(h1s+512)+b*8+j)*mn;
        int b2=__ldg((const int*)(h2s+512)+b*8+j)*mn;
        int b3=__ldg((const int*)(h3s+512)+b*8+j)*mn;
        #pragma unroll
        for(int t=4;t;t>>=1){
            d0+=__shfl_xor_sync(FULL,d0,t,8);b0+=__shfl_xor_sync(FULL,b0,t,8);
            d1+=__shfl_xor_sync(FULL,d1,t,8);b1+=__shfl_xor_sync(FULL,b1,t,8);
            d2+=__shfl_xor_sync(FULL,d2,t,8);b2+=__shfl_xor_sync(FULL,b2,t,8);
            d3+=__shfl_xor_sync(FULL,d3,t,8);b3+=__shfl_xor_sync(FULL,b3,t,8);
        }
        float v0=__fmul_rn(__fsub_rn(__fmul_rn(float(d0),dh),__fmul_rn(float(b0),mh)),__ldg((const float*)(h0s+576)+b));
        float v1=__fmul_rn(__fsub_rn(__fmul_rn(float(d1),dh),__fmul_rn(float(b1),mh)),__ldg((const float*)(h1s+576)+b));
        float v2=__fmul_rn(__fsub_rn(__fmul_rn(float(d2),dh),__fmul_rn(float(b2),mh)),__ldg((const float*)(h2s+576)+b));
        float v3=__fmul_rn(__fsub_rn(__fmul_rn(float(d3),dh),__fmul_rn(float(b3),mh)),__ldg((const float*)(h3s+576)+b));
        float u0=__shfl_xor_sync(FULL,v0,8,16);
        float u1=__shfl_xor_sync(FULL,v1,8,16);
        float u2=__shfl_xor_sync(FULL,v2,8,16);
        float u3=__shfl_xor_sync(FULL,v3,8,16);
        if(!lane16){
            ex[(size_t)sl0*2048+row]=__fadd_rn(v0,u0);
            ex[(size_t)sl1*2048+row]=__fadd_rn(v1,u1);
            ex[(size_t)sl2*2048+row]=__fadd_rn(v2,u2);
            ex[(size_t)sl3*2048+row]=__fadd_rn(v3,u3);
        }
    }
    for(;m<valid;m++){
        int sl=sh_slot[m];
        const signed char* hs=h_all+(size_t)sl*HOT_H_STRIDE;
        const int4* q=(const int4*)hs;
        int4 x0=__ldg(q+(b*8+j)*2),x1=__ldg(q+(b*8+j)*2+1);
        int d=0;
        d=dp_u(q0x,x0.x,d);d=dp_u(q0y,x0.y,d);d=dp_u(q0z,x0.z,d);d=dp_u(q0w,x0.w,d);
        d=dp_u(q1x,x1.x,d);d=dp_u(q1y,x1.y,d);d=dp_u(q1z,x1.z,d);d=dp_u(q1w,x1.w,d);
        d*=sc;
        int bias=__ldg((const int*)(hs+512)+b*8+j)*mn;
        #pragma unroll
        for(int t=4;t;t>>=1){
            d+=__shfl_xor_sync(FULL,d,t,8);
            bias+=__shfl_xor_sync(FULL,bias,t,8);
        }
        float v=__fsub_rn(__fmul_rn(float(d),dh),__fmul_rn(float(bias),mh));
        v=__fmul_rn(v,__ldg((const float*)(hs+576)+b));
        float v1=__shfl_xor_sync(FULL,v,8,16);
        if(!lane16)ex[(size_t)sl*2048+row]=__fadd_rn(v,v1);
    }
}

// Grouped 32-token Q5_K down projection for cached prefill experts (up to 4x fewer GDDR5 reads).
K q4_hot_down13_grp32(const u8* const* __restrict__ table,const signed char* __restrict__ h_all,
                      float* __restrict__ ex,int n,
                      const int* __restrict__ queues,const int* __restrict__ counts,const int* __restrict__ tiles){
    __shared__ int sh_slot[32];
    __shared__ int sh_valid;
    __shared__ const u8* sh_down;
    if(!T){
        if(Y>=tiles[0]){sh_valid=0;}
        else{
            int tile=tiles[1+Y];
            int e=tile&255,s=tile>>8;
            const u8* w=table[e];
            sh_down=w?(w+HOT_DOWN_OFF):nullptr;
            int v=min(32,counts[e]-s);
            sh_valid=w?v:0;
            for(int m=0;m<sh_valid;m++)sh_slot[m]=queues[e*n+s+m];
        }
    }
    __syncthreads();
    int valid=sh_valid;
    if(!valid)return;
    const u8* down=sh_down;
    const int row=B*8+T/16;
    const int lane16=T&15;
    const int b=lane16>>3;
    const int j=lane16&7;
    const u8* p=down+(size_t)(row*2+b)*176;
    uint4 hdr=__ldg((const uint4*)p);
    int sc,mn;
    if(j<4){
        sc=(hdr.y>>(j*8))&63;
        mn=(hdr.z>>(j*8))&63;
    }else{
        int s=(j-4)*8;
        sc=((hdr.w>>s)&15)|(((hdr.y>>(s+6))&3)<<4);
        mn=((hdr.w>>(s+4))&15)|(((hdr.z>>(s+6))&3)<<4);
    }
    const int4* lo=(const int4*)(p+48+32*(j>>1));
    const int4* hi=(const int4*)(p+16);
    int sh=(j&1)*4;
    int4 l0=__ldg(lo),h0=__ldg(hi),l1=__ldg(lo+1),h1=__ldg(hi+1);
    int q0x=((l0.x>>sh)&0x0f0f0f0f)|(((h0.x>>j)&0x01010101)<<4);
    int q0y=((l0.y>>sh)&0x0f0f0f0f)|(((h0.y>>j)&0x01010101)<<4);
    int q0z=((l0.z>>sh)&0x0f0f0f0f)|(((h0.z>>j)&0x01010101)<<4);
    int q0w=((l0.w>>sh)&0x0f0f0f0f)|(((h0.w>>j)&0x01010101)<<4);
    int q1x=((l1.x>>sh)&0x0f0f0f0f)|(((h1.x>>j)&0x01010101)<<4);
    int q1y=((l1.y>>sh)&0x0f0f0f0f)|(((h1.y>>j)&0x01010101)<<4);
    int q1z=((l1.z>>sh)&0x0f0f0f0f)|(((h1.z>>j)&0x01010101)<<4);
    int q1w=((l1.w>>sh)&0x0f0f0f0f)|(((h1.w>>j)&0x01010101)<<4);
    float dh=fp(hdr.x&0xffffu),mh=fp(hdr.x>>16);
    int m=0;
    for(;m+3<valid;m+=4){
        int sl0=sh_slot[m],sl1=sh_slot[m+1],sl2=sh_slot[m+2],sl3=sh_slot[m+3];
        const signed char* h0s=h_all+(size_t)sl0*HOT_H_STRIDE;
        const signed char* h1s=h_all+(size_t)sl1*HOT_H_STRIDE;
        const signed char* h2s=h_all+(size_t)sl2*HOT_H_STRIDE;
        const signed char* h3s=h_all+(size_t)sl3*HOT_H_STRIDE;
        int off=(b*8+j)*2;
        int4 x0a=__ldg((const int4*)h0s+off),x0b=__ldg((const int4*)h0s+off+1);
        int4 x1a=__ldg((const int4*)h1s+off),x1b=__ldg((const int4*)h1s+off+1);
        int4 x2a=__ldg((const int4*)h2s+off),x2b=__ldg((const int4*)h2s+off+1);
        int4 x3a=__ldg((const int4*)h3s+off),x3b=__ldg((const int4*)h3s+off+1);
        int d0=0,d1=0,d2=0,d3=0;
        d0=dp_u(q0x,x0a.x,d0);d0=dp_u(q0y,x0a.y,d0);d0=dp_u(q0z,x0a.z,d0);d0=dp_u(q0w,x0a.w,d0);
        d0=dp_u(q1x,x0b.x,d0);d0=dp_u(q1y,x0b.y,d0);d0=dp_u(q1z,x0b.z,d0);d0=dp_u(q1w,x0b.w,d0);
        d1=dp_u(q0x,x1a.x,d1);d1=dp_u(q0y,x1a.y,d1);d1=dp_u(q0z,x1a.z,d1);d1=dp_u(q0w,x1a.w,d1);
        d1=dp_u(q1x,x1b.x,d1);d1=dp_u(q1y,x1b.y,d1);d1=dp_u(q1z,x1b.z,d1);d1=dp_u(q1w,x1b.w,d1);
        d2=dp_u(q0x,x2a.x,d2);d2=dp_u(q0y,x2a.y,d2);d2=dp_u(q0z,x2a.z,d2);d2=dp_u(q0w,x2a.w,d2);
        d2=dp_u(q1x,x2b.x,d2);d2=dp_u(q1y,x2b.y,d2);d2=dp_u(q1z,x2b.z,d2);d2=dp_u(q1w,x2b.w,d2);
        d3=dp_u(q0x,x3a.x,d3);d3=dp_u(q0y,x3a.y,d3);d3=dp_u(q0z,x3a.z,d3);d3=dp_u(q0w,x3a.w,d3);
        d3=dp_u(q1x,x3b.x,d3);d3=dp_u(q1y,x3b.y,d3);d3=dp_u(q1z,x3b.z,d3);d3=dp_u(q1w,x3b.w,d3);
        d0*=sc;d1*=sc;d2*=sc;d3*=sc;
        int b0=__ldg((const int*)(h0s+512)+b*8+j)*mn;
        int b1=__ldg((const int*)(h1s+512)+b*8+j)*mn;
        int b2=__ldg((const int*)(h2s+512)+b*8+j)*mn;
        int b3=__ldg((const int*)(h3s+512)+b*8+j)*mn;
        #pragma unroll
        for(int t=4;t;t>>=1){
            d0+=__shfl_xor_sync(FULL,d0,t,8);b0+=__shfl_xor_sync(FULL,b0,t,8);
            d1+=__shfl_xor_sync(FULL,d1,t,8);b1+=__shfl_xor_sync(FULL,b1,t,8);
            d2+=__shfl_xor_sync(FULL,d2,t,8);b2+=__shfl_xor_sync(FULL,b2,t,8);
            d3+=__shfl_xor_sync(FULL,d3,t,8);b3+=__shfl_xor_sync(FULL,b3,t,8);
        }
        float v0=__fmul_rn(__fsub_rn(__fmul_rn(float(d0),dh),__fmul_rn(float(b0),mh)),__ldg((const float*)(h0s+576)+b));
        float v1=__fmul_rn(__fsub_rn(__fmul_rn(float(d1),dh),__fmul_rn(float(b1),mh)),__ldg((const float*)(h1s+576)+b));
        float v2=__fmul_rn(__fsub_rn(__fmul_rn(float(d2),dh),__fmul_rn(float(b2),mh)),__ldg((const float*)(h2s+576)+b));
        float v3=__fmul_rn(__fsub_rn(__fmul_rn(float(d3),dh),__fmul_rn(float(b3),mh)),__ldg((const float*)(h3s+576)+b));
        float u0=__shfl_xor_sync(FULL,v0,8,16);
        float u1=__shfl_xor_sync(FULL,v1,8,16);
        float u2=__shfl_xor_sync(FULL,v2,8,16);
        float u3=__shfl_xor_sync(FULL,v3,8,16);
        if(!lane16){
            ex[(size_t)sl0*2048+row]=__fadd_rn(v0,u0);
            ex[(size_t)sl1*2048+row]=__fadd_rn(v1,u1);
            ex[(size_t)sl2*2048+row]=__fadd_rn(v2,u2);
            ex[(size_t)sl3*2048+row]=__fadd_rn(v3,u3);
        }
    }
    for(;m<valid;m++){
        int sl=sh_slot[m];
        const signed char* hs=h_all+(size_t)sl*HOT_H_STRIDE;
        const int4* q=(const int4*)hs;
        int4 x0=__ldg(q+(b*8+j)*2),x1=__ldg(q+(b*8+j)*2+1);
        int d=0;
        d=dp_u(q0x,x0.x,d);d=dp_u(q0y,x0.y,d);d=dp_u(q0z,x0.z,d);d=dp_u(q0w,x0.w,d);
        d=dp_u(q1x,x1.x,d);d=dp_u(q1y,x1.y,d);d=dp_u(q1z,x1.z,d);d=dp_u(q1w,x1.w,d);
        d*=sc;
        int bias=__ldg((const int*)(hs+512)+b*8+j)*mn;
        #pragma unroll
        for(int t=4;t;t>>=1){
            d+=__shfl_xor_sync(FULL,d,t,8);
            bias+=__shfl_xor_sync(FULL,bias,t,8);
        }
        float v=__fsub_rn(__fmul_rn(float(d),dh),__fmul_rn(float(bias),mh));
        v=__fmul_rn(v,__ldg((const float*)(hs+576)+b));
        float v1=__shfl_xor_sync(FULL,v,8,16);
        if(!lane16)ex[(size_t)sl*2048+row]=__fadd_rn(v,v1);
    }
}

// Bit-exact fused rank-order merge + shared_add + hc_add for batched verify (eliminates sum round-trip).
K q4_finish_ffn_hot_rows(float* __restrict__ streams,const float* __restrict__ cpu_miss,
                         const float* __restrict__ ex,const float* __restrict__ ids,
                         const int* __restrict__ slot_map,const float* __restrict__ shared,
                         const float* __restrict__ score,const float* __restrict__ inject){
    int i=B*256+T;
    const float* row_ids=ids+(size_t)Y*16;
    const int* row_map=slot_map+(size_t)Y*8;
    const float* row_ex=ex+(size_t)Y*16384;
    float v=0;
    #pragma unroll
    for(int h=0;h<8;h++){
        int m=row_map[h];
        float raw=m<0?row_ex[2048*h+i]:cpu_miss[(size_t)m*2048+i];
        v=__fadd_rn(v,__fmul_rn(raw,row_ids[h+8]));
    }
    v+=shared[(size_t)Y*2048+i]*sig(score[Y]);
    #pragma unroll
    for(int j=0;j<4;j++)streams[(size_t)Y*8192+j*2048+i]+=v*inject[Y*4+j];
}

// Bit-exact rank-order merge for batched prefill combining GPU cached hits (ex) and
// densely packed CPU misses (cpu_miss, indexed via slot_map). Grid: (8, n), block: 256.
K q4_merge_hot_prefill(float* __restrict__ sum,const float* __restrict__ cpu_miss,
                       const float* __restrict__ ex,const float* __restrict__ ids,
                       const int* __restrict__ slot_map){
    int i=B*256+T;
    const float* row_ids=ids+(size_t)Y*16;
    const int* row_map=slot_map+(size_t)Y*8;
    const float* row_ex=ex+(size_t)Y*16384;
    float v=0;
    #pragma unroll
    for(int h=0;h<8;h++){
        int m=row_map[h];
        float raw=m<0?row_ex[2048*h+i]:cpu_miss[(size_t)m*2048+i];
        v=__fadd_rn(v,__fmul_rn(raw,row_ids[h+8]));
    }
    sum[(size_t)Y*2048+i]=v;
}

// Qwen4 3D interleaved M-RoPE (sections = [11, 11, 10, 0] across 32 rotary pairs).
// Matches llama.cpp GGML_ROPE_TYPE_IMROPE: when pt == ph == pw (every text token),
// every pair selects the identical scalar position (0 differing bits vs text-only).
D int q4_imrope_pos(int pair,int pt,int ph,int pw){
    if(pair%3==1 && pair<33)return ph;
    if(pair%3==2 && pair<30)return pw;
    return pt;
}
K q4_heads_decode(const float* pos,const float* qw,const float* kw,
                  const float* qg,const float* k,const float* v,float* q,u16* cache){
    int slot=(int)pos[0]+Y,t=(int)pos[1]+Y,h=B<16?B:B-16;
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
    else{int i=slot*1024+h*256+T;cache[i]=hf(a);cache[i+512]=hf(v[h*256+T]);}
}
K q4_heads_mrope(const float* pos,const int* pos3,const float* qw,const float* kw,
                 const float* qg,const float* k,const float* v,float* q,u16* cache){
    int slot=(int)pos[0]+Y,h=B<16?B:B-16;
    qg+=Y*8192;k+=Y*512;v+=Y*512;q+=Y*4096;
    float a=(B<16?qg[h*512+T]:k[h*256+T]);
    a*=rsqrtf(red(a*a)/256.f+1e-6f)*(B<16?qw[T]:kw[T]);
    __shared__ float tile[64];
    if(T<64)tile[T]=a;
    __syncthreads();
    if(T<64){
        int p=q4_imrope_pos(T%32,pos3[Y*3],pos3[Y*3+1],pos3[Y*3+2]);
        float s,c;__sincosf(p*__powf(1e7f,-(T%32)/32.f),&s,&c);
        a=a*c+(T<32?-s:s)*tile[T^32];
    }
    if(B<16)q[h*256+T]=a;
    else{int i=slot*1024+h*256+T;cache[i]=hf(a);cache[i+512]=hf(v[h*256+T]);}
}
D float qsa_norm_mrope(float x,const float* gamma,int pt,int ph,int pw){
    x*=rsqrtf(red(x*x)/128.f+1e-6f)*gamma[T];
    __shared__ float pair[64];
    if(T<64)pair[T]=x;
    __syncthreads();
    if(T<64){
        int p=q4_imrope_pos(T%32,pt,ph,pw);
        float s,c;__sincosf(p*__powf(1e7f,-(T%32)/32.f),&s,&c);
        x=x*c+(T<32?-s:s)*pair[T^32];
    }
    return x;
}
K qsa_query_mrope(const int* pos3,float* q,const float* gamma){
    int p=(Y*4+B)*128+T;
    q[p]=qsa_norm_mrope(q[p],gamma,pos3[Y*3],pos3[Y*3+1],pos3[Y*3+2]);
}
K qsa_pool_mrope(const float* pos,const int* pos3,const int* tail_pos3,
                 const float* raw,const float* tail,const float* gamma,float* pooled){
    int off=(int)pos[0],last=off+Y;
    if(last%4!=3)return;
    float v=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int t=Y-3+j;
        v+=(t<0?tail[(3+t)*128+T]:raw[t*128+T]);
    }
    int f=Y-3;
    const int* p3=(f<0)?(tail_pos3+(3+f)*3):(pos3+f*3);
    pooled[(last/4)*128+T]=qsa_norm_mrope(v*0.25f,gamma,p3[0],p3[1],p3[2]);
}
K qsa_pool_decode(const float* pos,const float* raw,const float* tail,const float* gamma,float* pooled){
    int off=(int)pos[0],last=off+Y;
    if(last%4!=3)return;
    float v=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int t=Y-3+j;
        v+=(t<0?tail[(3+t)*128+T]:raw[t*128+T]);
    }
    pooled[(last/4)*128+T]=qsa_norm(v*0.25f,gamma,(int)pos[1]+Y-3);
}

// ============================================================================
// Verify-specialized Hot-Cache DP4A Kernels (n = 2..5, bit-exact with _grp).
// Eliminates local-memory spill of float total[8] in q4_hot_gu*_grp and
// fully unrolls valid = 1, 2, 3, 4 with parallel warp-0 queue loads + ILP.
// Preserves exact FP32 __fadd_rn / __fsub_rn / __fmul_rn accumulation order.
// ============================================================================
template<int M>
D void q4_hot_gu12_unroll(const u8* __restrict__ w,const int4* __restrict__ q_rows,
                          float* __restrict__ eg,float* __restrict__ eu,
                          const int* __restrict__ sh_tok,const int* __restrict__ sh_slot,int row){
    const int j=W&7;
    const int sh=(j&1)*4;
    float total[M];
    #pragma unroll
    for(int m=0;m<M;m++)total[m]=0.f;
    #pragma unroll
    for(int k=0;k<8;k+=4){
        int b=k+(W>>3);
        const u8* p=w+(size_t)(row*8+b)*144;
        uint4 hdr=__ldg((const uint4*)p);
        int sc,mn;
        if(j<4){
            sc=(hdr.y>>(j*8))&63;
            mn=(hdr.z>>(j*8))&63;
        }else{
            int s=(j-4)*8;
            sc=((hdr.w>>s)&15)|(((hdr.y>>(s+6))&3)<<4);
            mn=((hdr.w>>(s+4))&15)|(((hdr.z>>(s+6))&3)<<4);
        }
        const int4* lo=(const int4*)(p+16+32*(j>>1));
        int4 l0=__ldg(lo),l1=__ldg(lo+1);
        int q0x=(l0.x>>sh)&0x0f0f0f0f,q0y=(l0.y>>sh)&0x0f0f0f0f,q0z=(l0.z>>sh)&0x0f0f0f0f,q0w=(l0.w>>sh)&0x0f0f0f0f;
        int q1x=(l1.x>>sh)&0x0f0f0f0f,q1y=(l1.y>>sh)&0x0f0f0f0f,q1z=(l1.z>>sh)&0x0f0f0f0f,q1w=(l1.w>>sh)&0x0f0f0f0f;
        float dh=fp(hdr.x&0xffffu),mh=fp(hdr.x>>16);
        int off=(b*8+j)*2;
        int d[M],bias[M];
        #pragma unroll
        for(int m=0;m<M;m++){
            const int4* q=q_rows+(size_t)sh_tok[m]*160;
            int4 x0=__ldg(q+off),x1=__ldg(q+off+1);
            int dm=0;
            dm=dp_u(q0x,x0.x,dm);dm=dp_u(q0y,x0.y,dm);dm=dp_u(q0z,x0.z,dm);dm=dp_u(q0w,x0.w,dm);
            dm=dp_u(q1x,x1.x,dm);dm=dp_u(q1y,x1.y,dm);dm=dp_u(q1z,x1.z,dm);dm=dp_u(q1w,x1.w,dm);
            d[m]=dm*sc;
            bias[m]=__ldg((const int*)(q+128)+b*8+j)*mn;
        }
        #pragma unroll
        for(int t=4;t;t>>=1){
            #pragma unroll
            for(int m=0;m<M;m++){
                d[m]+=__shfl_xor_sync(FULL,d[m],t,8);
                bias[m]+=__shfl_xor_sync(FULL,bias[m],t,8);
            }
        }
        #pragma unroll
        for(int m=0;m<M;m++){
            const int4* q=q_rows+(size_t)sh_tok[m]*160;
            float v=__fmul_rn(__fsub_rn(__fmul_rn(float(d[m]),dh),__fmul_rn(float(bias[m]),mh)),__ldg((const float*)(q+144)+b));
            #pragma unroll
            for(int t=0;t<4;t++)total[m]=__fadd_rn(total[m],__shfl_sync(FULL,v,t*8));
        }
    }
    if(!W){
        float* dst=row<512?eg:eu;
        int rdst=row<512?row:(row-512);
        #pragma unroll
        for(int m=0;m<M;m++)dst[(size_t)sh_slot[m]*512+rdst]=total[m];
    }
}

K q4_hot_gu12_v4(const u8* const* __restrict__ table,const int4* __restrict__ q_rows,
                 float* __restrict__ eg,float* __restrict__ eu,int n,
                 const int* __restrict__ queues,const int* __restrict__ counts,const int* __restrict__ tiles){
    __shared__ int sh_tok[8];
    __shared__ int sh_slot[8];
    __shared__ int sh_valid;
    __shared__ const u8* sh_w;
    __shared__ float sh_acc[4][8];
    if(T<32){
        int v=0,e=0,s=0;
        if(!T){
            if(Y>=tiles[0]){sh_valid=0;}
            else{
                int tile=tiles[1+Y];
                e=tile&255;s=tile>>8;
                const u8* wp=table[e];
                sh_w=wp;
                v=wp?min(8,counts[e]-s):0;
                sh_valid=v;
            }
        }
        e=__shfl_sync(FULL,e,0);
        s=__shfl_sync(FULL,s,0);
        v=__shfl_sync(FULL,v,0);
        if(T<v){
            int sl=queues[e*n+s+T];
            sh_slot[T]=sl;
            sh_tok[T]=sl>>3;
        }
    }
    __syncthreads();
    int valid=sh_valid;
    if(!valid)return;
    const u8* w=sh_w;
    const int warp=T>>5;
    const int row=B*4+warp;
    switch(valid){
        case 1: q4_hot_gu12_unroll<1>(w,q_rows,eg,eu,sh_tok,sh_slot,row); return;
        case 2: q4_hot_gu12_unroll<2>(w,q_rows,eg,eu,sh_tok,sh_slot,row); return;
        case 3: q4_hot_gu12_unroll<3>(w,q_rows,eg,eu,sh_tok,sh_slot,row); return;
        case 4: q4_hot_gu12_unroll<4>(w,q_rows,eg,eu,sh_tok,sh_slot,row); return;
        default: break;
    }
    const int j=W&7;
    const int sh=(j&1)*4;
    #pragma unroll
    for(int k=0;k<8;k+=4){
        int b=k+(W>>3);
        const u8* p=w+(size_t)(row*8+b)*144;
        uint4 hdr=__ldg((const uint4*)p);
        int sc,mn;
        if(j<4){
            sc=(hdr.y>>(j*8))&63;
            mn=(hdr.z>>(j*8))&63;
        }else{
            int s=(j-4)*8;
            sc=((hdr.w>>s)&15)|(((hdr.y>>(s+6))&3)<<4);
            mn=((hdr.w>>(s+4))&15)|(((hdr.z>>(s+6))&3)<<4);
        }
        const int4* lo=(const int4*)(p+16+32*(j>>1));
        int4 l0=__ldg(lo),l1=__ldg(lo+1);
        int q0x=(l0.x>>sh)&0x0f0f0f0f,q0y=(l0.y>>sh)&0x0f0f0f0f,q0z=(l0.z>>sh)&0x0f0f0f0f,q0w=(l0.w>>sh)&0x0f0f0f0f;
        int q1x=(l1.x>>sh)&0x0f0f0f0f,q1y=(l1.y>>sh)&0x0f0f0f0f,q1z=(l1.z>>sh)&0x0f0f0f0f,q1w=(l1.w>>sh)&0x0f0f0f0f;
        float dh=fp(hdr.x&0xffffu),mh=fp(hdr.x>>16);
        int off=(b*8+j)*2;
        for(int m=0;m<valid;m++){
            const int4* q=q_rows+(size_t)sh_tok[m]*160;
            int4 x0=__ldg(q+off),x1=__ldg(q+off+1);
            int d=0;
            d=dp_u(q0x,x0.x,d);d=dp_u(q0y,x0.y,d);d=dp_u(q0z,x0.z,d);d=dp_u(q0w,x0.w,d);
            d=dp_u(q1x,x1.x,d);d=dp_u(q1y,x1.y,d);d=dp_u(q1z,x1.z,d);d=dp_u(q1w,x1.w,d);
            d*=sc;
            int bias=__ldg((const int*)(q+128)+b*8+j)*mn;
            #pragma unroll
            for(int t=4;t;t>>=1){
                d+=__shfl_xor_sync(FULL,d,t,8);
                bias+=__shfl_xor_sync(FULL,bias,t,8);
            }
            float v=__fmul_rn(__fsub_rn(__fmul_rn(float(d),dh),__fmul_rn(float(bias),mh)),__ldg((const float*)(q+144)+b));
            float tot=(k==0||W)?0.f:sh_acc[warp][m];
            #pragma unroll
            for(int t=0;t<4;t++)tot=__fadd_rn(tot,__shfl_sync(FULL,v,t*8));
            if(!W){
                if(k==0)sh_acc[warp][m]=tot;
                else{
                    int sl=sh_slot[m];
                    if(row<512)eg[(size_t)sl*512+row]=tot;
                    else eu[(size_t)sl*512+(row-512)]=tot;
                }
            }
        }
    }
}

template<int M>
D void q4_hot_gu23_unroll(const u8* __restrict__ mat,const int4* __restrict__ q_rows,
                          float* __restrict__ eg,float* __restrict__ eu,
                          const int* __restrict__ sh_tok,const int* __restrict__ sh_slot,int row,int rloc){
    const int j=W&7;
    float total[M];
    #pragma unroll
    for(int m=0;m<M;m++)total[m]=0.f;
    #pragma unroll
    for(int k=0;k<8;k+=4){
        int b=k+(W>>3);
        const u8* p=mat+(size_t)(rloc*8+b)*136;
        uint2 hdr=__ldg((const uint2*)p);
        int hi=(int)(hdr.x>>16);
        int low=(int)((hdr.y>>(4*j))&15);
        int sc=(low|(((hi>>(2*j))&3)<<4))-32;
        const uint2* wp=(const uint2*)(p+8+j*16);
        uint2 p0=__ldg(wp),p1=__ldg(wp+1);
        int wl0=iq4_lut4(p0.x),wh0=iq4_lut4(p0.x>>4);
        int wl1=iq4_lut4(p0.y),wh1=iq4_lut4(p0.y>>4);
        int wl2=iq4_lut4(p1.x),wh2=iq4_lut4(p1.x>>4);
        int wl3=iq4_lut4(p1.y),wh3=iq4_lut4(p1.y>>4);
        float dh=fp(hdr.x&0xffffu);
        int off=(b*8+j)*2;
        int d[M];
        #pragma unroll
        for(int m=0;m<M;m++){
            const int4* q=q_rows+(size_t)sh_tok[m]*160;
            int4 xl=__ldg(q+off),xh=__ldg(q+off+1);
            int dm=0;
            dm=dp(wl0,xl.x,dm);dm=dp(wh0,xh.x,dm);
            dm=dp(wl1,xl.y,dm);dm=dp(wh1,xh.y,dm);
            dm=dp(wl2,xl.z,dm);dm=dp(wh2,xh.z,dm);
            dm=dp(wl3,xl.w,dm);dm=dp(wh3,xh.w,dm);
            d[m]=dm*sc;
        }
        #pragma unroll
        for(int t=4;t;t>>=1){
            #pragma unroll
            for(int m=0;m<M;m++)d[m]+=__shfl_xor_sync(FULL,d[m],t,8);
        }
        #pragma unroll
        for(int m=0;m<M;m++){
            const int4* q=q_rows+(size_t)sh_tok[m]*160;
            float v=__fmul_rn(__fmul_rn(float(d[m]),dh),__ldg((const float*)(q+144)+b));
            #pragma unroll
            for(int t=0;t<4;t++)total[m]=__fadd_rn(total[m],__shfl_sync(FULL,v,t*8));
        }
    }
    if(!W){
        float* dst=row<512?eg:eu;
        int rdst=row<512?row:(row-512);
        #pragma unroll
        for(int m=0;m<M;m++)dst[(size_t)sh_slot[m]*512+rdst]=total[m];
    }
}

K q4_hot_gu23_v4(const u8* const* __restrict__ table,const int4* __restrict__ q_rows,
                 float* __restrict__ eg,float* __restrict__ eu,int n,
                 const int* __restrict__ queues,const int* __restrict__ counts,const int* __restrict__ tiles){
    __shared__ int sh_tok[8];
    __shared__ int sh_slot[8];
    __shared__ int sh_valid;
    __shared__ const u8* sh_w;
    __shared__ float sh_acc[4][8];
    if(T<32){
        int v=0,e=0,s=0;
        if(!T){
            if(Y>=tiles[0]){sh_valid=0;}
            else{
                int tile=tiles[1+Y];
                e=tile&255;s=tile>>8;
                const u8* wp=table[e];
                sh_w=wp;
                v=wp?min(8,counts[e]-s):0;
                sh_valid=v;
            }
        }
        e=__shfl_sync(FULL,e,0);
        s=__shfl_sync(FULL,s,0);
        v=__shfl_sync(FULL,v,0);
        if(T<v){
            int sl=queues[e*n+s+T];
            sh_slot[T]=sl;
            sh_tok[T]=sl>>3;
        }
    }
    __syncthreads();
    int valid=sh_valid;
    if(!valid)return;
    const int warp=T>>5;
    const int row=B*4+warp;
    const u8* mat=row<512?sh_w:(sh_w+HOT_UP_OFF);
    const int rloc=row<512?row:(row-512);
    switch(valid){
        case 1: q4_hot_gu23_unroll<1>(mat,q_rows,eg,eu,sh_tok,sh_slot,row,rloc); return;
        case 2: q4_hot_gu23_unroll<2>(mat,q_rows,eg,eu,sh_tok,sh_slot,row,rloc); return;
        case 3: q4_hot_gu23_unroll<3>(mat,q_rows,eg,eu,sh_tok,sh_slot,row,rloc); return;
        case 4: q4_hot_gu23_unroll<4>(mat,q_rows,eg,eu,sh_tok,sh_slot,row,rloc); return;
        default: break;
    }
    const int j=W&7;
    #pragma unroll
    for(int k=0;k<8;k+=4){
        int b=k+(W>>3);
        const u8* p=mat+(size_t)(rloc*8+b)*136;
        uint2 hdr=__ldg((const uint2*)p);
        int hi=(int)(hdr.x>>16);
        int low=(int)((hdr.y>>(4*j))&15);
        int sc=(low|(((hi>>(2*j))&3)<<4))-32;
        const uint2* wp=(const uint2*)(p+8+j*16);
        uint2 p0=__ldg(wp),p1=__ldg(wp+1);
        int wl0=iq4_lut4(p0.x),wh0=iq4_lut4(p0.x>>4);
        int wl1=iq4_lut4(p0.y),wh1=iq4_lut4(p0.y>>4);
        int wl2=iq4_lut4(p1.x),wh2=iq4_lut4(p1.x>>4);
        int wl3=iq4_lut4(p1.y),wh3=iq4_lut4(p1.y>>4);
        float dh=fp(hdr.x&0xffffu);
        int off=(b*8+j)*2;
        for(int m=0;m<valid;m++){
            const int4* q=q_rows+(size_t)sh_tok[m]*160;
            int4 xl=__ldg(q+off),xh=__ldg(q+off+1);
            int d=0;
            d=dp(wl0,xl.x,d);d=dp(wh0,xh.x,d);
            d=dp(wl1,xl.y,d);d=dp(wh1,xh.y,d);
            d=dp(wl2,xl.z,d);d=dp(wh2,xh.z,d);
            d=dp(wl3,xl.w,d);d=dp(wh3,xh.w,d);
            d*=sc;
            #pragma unroll
            for(int t=4;t;t>>=1)d+=__shfl_xor_sync(FULL,d,t,8);
            float v=__fmul_rn(__fmul_rn(float(d),dh),__ldg((const float*)(q+144)+b));
            float tot=(k==0||W)?0.f:sh_acc[warp][m];
            #pragma unroll
            for(int t=0;t<4;t++)tot=__fadd_rn(tot,__shfl_sync(FULL,v,t*8));
            if(!W){
                if(k==0)sh_acc[warp][m]=tot;
                else{
                    int sl=sh_slot[m];
                    if(row<512)eg[(size_t)sl*512+row]=tot;
                    else eu[(size_t)sl*512+(row-512)]=tot;
                }
            }
        }
    }
}

template<int M>
D void q4_hot_down13_unroll(const signed char* __restrict__ h_all,float* __restrict__ ex,
                            const int* __restrict__ sh_slot,int m0,int row,int lane16,int b,int j,
                            int q0x,int q0y,int q0z,int q0w,int q1x,int q1y,int q1z,int q1w,
                            int sc,int mn,float dh,float mh){
    int off=(b*8+j)*2;
    int d[M],bias[M];
    #pragma unroll
    for(int m=0;m<M;m++){
        const signed char* hs=h_all+(size_t)sh_slot[m0+m]*HOT_H_STRIDE;
        int4 x0=__ldg((const int4*)hs+off),x1=__ldg((const int4*)hs+off+1);
        int dm=0;
        dm=dp_u(q0x,x0.x,dm);dm=dp_u(q0y,x0.y,dm);dm=dp_u(q0z,x0.z,dm);dm=dp_u(q0w,x0.w,dm);
        dm=dp_u(q1x,x1.x,dm);dm=dp_u(q1y,x1.y,dm);dm=dp_u(q1z,x1.z,dm);dm=dp_u(q1w,x1.w,dm);
        d[m]=dm*sc;
        bias[m]=__ldg((const int*)(hs+512)+b*8+j)*mn;
    }
    #pragma unroll
    for(int t=4;t;t>>=1){
        #pragma unroll
        for(int m=0;m<M;m++){
            d[m]+=__shfl_xor_sync(FULL,d[m],t,8);
            bias[m]+=__shfl_xor_sync(FULL,bias[m],t,8);
        }
    }
    float v[M],u[M];
    #pragma unroll
    for(int m=0;m<M;m++){
        const signed char* hs=h_all+(size_t)sh_slot[m0+m]*HOT_H_STRIDE;
        v[m]=__fmul_rn(__fsub_rn(__fmul_rn(float(d[m]),dh),__fmul_rn(float(bias[m]),mh)),__ldg((const float*)(hs+576)+b));
        u[m]=__shfl_xor_sync(FULL,v[m],8,16);
    }
    if(!lane16){
        #pragma unroll
        for(int m=0;m<M;m++)ex[(size_t)sh_slot[m0+m]*2048+row]=__fadd_rn(v[m],u[m]);
    }
}

K q4_hot_down13_v4(const u8* const* __restrict__ table,const signed char* __restrict__ h_all,
                   float* __restrict__ ex,int n,
                   const int* __restrict__ queues,const int* __restrict__ counts,const int* __restrict__ tiles){
    __shared__ int sh_slot[8];
    __shared__ int sh_valid;
    __shared__ const u8* sh_down;
    if(T<32){
        int v=0,e=0,s=0;
        if(!T){
            if(Y>=tiles[0]){sh_valid=0;}
            else{
                int tile=tiles[1+Y];
                e=tile&255;s=tile>>8;
                const u8* wp=table[e];
                sh_down=wp?(wp+HOT_DOWN_OFF):nullptr;
                v=wp?min(8,counts[e]-s):0;
                sh_valid=v;
            }
        }
        e=__shfl_sync(FULL,e,0);
        s=__shfl_sync(FULL,s,0);
        v=__shfl_sync(FULL,v,0);
        if(T<v)sh_slot[T]=queues[e*n+s+T];
    }
    __syncthreads();
    int valid=sh_valid;
    if(!valid)return;
    const u8* down=sh_down;
    const int row=B*8+T/16;
    const int lane16=T&15;
    const int b=lane16>>3;
    const int j=lane16&7;
    const u8* p=down+(size_t)(row*2+b)*176;
    uint4 hdr=__ldg((const uint4*)p);
    int sc,mn;
    if(j<4){
        sc=(hdr.y>>(j*8))&63;
        mn=(hdr.z>>(j*8))&63;
    }else{
        int s=(j-4)*8;
        sc=((hdr.w>>s)&15)|(((hdr.y>>(s+6))&3)<<4);
        mn=((hdr.w>>(s+4))&15)|(((hdr.z>>(s+6))&3)<<4);
    }
    const int4* lo=(const int4*)(p+48+32*(j>>1));
    const int4* hi=(const int4*)(p+16);
    int sh=(j&1)*4;
    int4 l0=__ldg(lo),h0=__ldg(hi),l1=__ldg(lo+1),h1=__ldg(hi+1);
    int q0x=((l0.x>>sh)&0x0f0f0f0f)|(((h0.x>>j)&0x01010101)<<4);
    int q0y=((l0.y>>sh)&0x0f0f0f0f)|(((h0.y>>j)&0x01010101)<<4);
    int q0z=((l0.z>>sh)&0x0f0f0f0f)|(((h0.z>>j)&0x01010101)<<4);
    int q0w=((l0.w>>sh)&0x0f0f0f0f)|(((h0.w>>j)&0x01010101)<<4);
    int q1x=((l1.x>>sh)&0x0f0f0f0f)|(((h1.x>>j)&0x01010101)<<4);
    int q1y=((l1.y>>sh)&0x0f0f0f0f)|(((h1.y>>j)&0x01010101)<<4);
    int q1z=((l1.z>>sh)&0x0f0f0f0f)|(((h1.z>>j)&0x01010101)<<4);
    int q1w=((l1.w>>sh)&0x0f0f0f0f)|(((h1.w>>j)&0x01010101)<<4);
    float dh=fp(hdr.x&0xffffu),mh=fp(hdr.x>>16);
    int m=0;
    if(valid>=4){
        q4_hot_down13_unroll<4>(h_all,ex,sh_slot,0,row,lane16,b,j,q0x,q0y,q0z,q0w,q1x,q1y,q1z,q1w,sc,mn,dh,mh);
        m=4;
    }
    switch(valid-m){
        case 1: q4_hot_down13_unroll<1>(h_all,ex,sh_slot,m,row,lane16,b,j,q0x,q0y,q0z,q0w,q1x,q1y,q1z,q1w,sc,mn,dh,mh); break;
        case 2: q4_hot_down13_unroll<2>(h_all,ex,sh_slot,m,row,lane16,b,j,q0x,q0y,q0z,q0w,q1x,q1y,q1z,q1w,sc,mn,dh,mh); break;
        case 3: q4_hot_down13_unroll<3>(h_all,ex,sh_slot,m,row,lane16,b,j,q0x,q0y,q0z,q0w,q1x,q1y,q1z,q1w,sc,mn,dh,mh); break;
        case 4: q4_hot_down13_unroll<4>(h_all,ex,sh_slot,m,row,lane16,b,j,q0x,q0y,q0z,q0w,q1x,q1y,q1z,q1w,sc,mn,dh,mh); break;
        default: break;
    }
}
