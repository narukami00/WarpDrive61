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

// After the combined 8192->260 projection, leave four injection weights
// ready for the residual add. The final head uses only 256 projection rows.
K q4_hc_low(const float* projected,float* low,float* inject){
    int base=Y*(inject?260:256);
    low[Y*256+T]=silu(projected[base+T]*0.25f);
    if(inject && T<4) inject[4*Y+T]=2.f*sig(projected[base+256+T]*0.25f);
}

K q4_hc_mix(const float* normalized,const float* gate,float* mixed){
    int i=B*256+T; // grid.x = 8
    float s=0;
    #pragma unroll
    for(int j=0;j<4;j++){
        int k=Y*8192+j*2048+i;
        s+=normalized[k]*sig(gate[k]);
    }
    mixed[Y*2048+i]=s*0.25f;
}
K q4_hc_add(float* residual,const float* out,const float* inject){
    int i=B*256+T; // grid.x = 8
    float v=out[Y*2048+i];
    #pragma unroll
    for(int j=0;j<4;j++) residual[Y*8192+j*2048+i]+=v*inject[Y*4+j];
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
K q4_index_score(const float* query,const float* pooled,float* scores,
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

// One warp per BF16 projection row. PLE is only applied at layer 1.
K q4_bf16(const u16* weights,const float* x,float* y){
    int row=B*4+T/32;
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
