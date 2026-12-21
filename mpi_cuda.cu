#include "common.h"
#include "mpi_domain.h"
#include "cuda_update_region.h"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>
#ifndef WAVE_CUDA_ARCH
#define WAVE_CUDA_ARCH "unknown"
#endif
namespace {
void cuda_check(cudaError_t code, const char* operation) {
    if (code != cudaSuccess) throw std::runtime_error(std::string(operation)+": "+cudaGetErrorString(code));
}
#define CUDA(call) cuda_check((call), #call)
const int THREADS = 256;
int blocks(std::size_t n) { return static_cast<int>(std::min<std::size_t>((n+THREADS-1)/THREADS, 4096)); }
struct Shape {
    int n[3];
    std::size_t s[3], active;
    double c[3];
};
Shape shape(const MpiBlock& b, const Grid& g) {
    Shape v;
    v.active = 1;
    for (int a=0; a<3; ++a) { v.n[a]=b.count[a]; v.s[a]=b.stride[a]; v.active*=b.count[a]; }
    v.c[0]=g.cx; v.c[1]=g.cy; v.c[2]=g.cz;
    return v;
}
__device__ std::size_t point(std::size_t t, Shape v, int& i, int& j, int& k) {
    k=t%v.n[2]+1; t/=v.n[2]; j=t%v.n[1]+1; i=t/v.n[1]+1;
    return i*v.s[0]+j*v.s[1]+k;
}
__device__ double lap(const double* u, std::size_t q, Shape v) {
    return v.c[0]*(u[q-v.s[0]]-2*u[q]+u[q+v.s[0]])
         + v.c[1]*(u[q-v.s[1]]-2*u[q]+u[q+v.s[1]])
         + v.c[2]*(u[q-1]-2*u[q]+u[q+1]);
}
__global__ void initial(double* cur, Shape v, const double* x, const double* y, const double* z) {
    for (std::size_t t=blockIdx.x*blockDim.x+threadIdx.x; t<v.active; t+=gridDim.x*blockDim.x) {
        int i,j,k; const std::size_t q=point(t,v,i,j,k); cur[q]=(x[i]*y[j])*z[k];
    }
}
template<bool Interior>
__global__ void update(const double* prev, const double* cur, double* next,
                       Shape v, UpdateRegion region, bool first) {
    const std::size_t count=Interior?region.interior:region.boundary;
    for (std::size_t t=blockIdx.x*blockDim.x+threadIdx.x; t<count; t+=gridDim.x*blockDim.x) {
        int i,j,k; update_coordinates<Interior>(t,region,i,j,k);
        const std::size_t q=i*v.s[0]+j*v.s[1]+k;
        next[q]=(first?1.0:2.0)*cur[q]-(first?0.0:1.0)*prev[q]+(first?0.5:1.0)*lap(cur,q,v);
    }
}
// mode: 0 pack owned face; 1 unpack remote face; 2 local periodic face; 3 zero z face.
__global__ void face_kernel(double* u, double* buffer, Shape v, int face, int mode) {
    const int axis=face/2, side=face%2, a=(axis+1)%3, c=(axis+2)%3;
    const std::size_t count=static_cast<std::size_t>(v.n[a])*v.n[c];
    for (std::size_t t=blockIdx.x*blockDim.x+threadIdx.x; t<count; t+=gridDim.x*blockDim.x) {
        const std::size_t q=(t/v.n[c]+1)*v.s[a]+(t%v.n[c]+1)*v.s[c];
        const std::size_t dst=(side?v.n[axis]+1:0)*v.s[axis]+q;
        if (mode==0) buffer[t]=u[(side?v.n[axis]:1)*v.s[axis]+q];
        else if (mode==1) u[dst]=buffer[t];
        else if (mode==2) u[dst]=u[(side?1:v.n[axis])*v.s[axis]+q];
        else u[dst]=0;
    }
}
struct Partial { double error, change, residual, sum; };
__device__ Partial combine(Partial a, Partial b) {
    a.error=fmax(a.error,b.error); a.change=fmax(a.change,b.change);
    a.residual=fmax(a.residual,b.residual); a.sum+=b.sum; return a;
}
__global__ void diagnostic(const double* prev, const double* cur, const double* next,
                           Shape v, const double* x, const double* y, const double* z,
                           double time_factor, double inv_dt2, int step, Partial* result) {
    const unsigned tid=blockIdx.x*blockDim.x+threadIdx.x;
    Partial acc={0,0,0,0};
    for (std::size_t t=tid; t<v.active; t+=gridDim.x*blockDim.x) {
        int i,j,k; const std::size_t q=point(t,v,i,j,k);
        const double value=step?next[q]:cur[q];
        const double delta=step?value-cur[q]:0;
        Partial p={fabs(value-((x[i]*y[j])*time_factor)*z[k]),fabs(delta),
            step>1?fabs((next[q]-2*cur[q]+prev[q]-lap(cur,q,v))*inv_dt2):0,delta*delta};
        if (!isfinite(value) || !isfinite(p.error) || !isfinite(p.sum) || !isfinite(p.residual))
            p.error=CUDART_INF;
        acc=combine(acc,p);
    }
    result[tid]=acc;
}
// Each thread reduces a disjoint range in registers. Kernel boundaries synchronize passes.
__global__ void reduce_partials(const Partial* input, Partial* output, std::size_t n) {
    const std::size_t tid=blockIdx.x*blockDim.x+threadIdx.x;
    const std::size_t begin=tid*256;
    if (begin>=n) return;
    Partial acc={0,0,0,0};
    for (std::size_t i=begin; i<n && i<begin+256; ++i) acc=combine(acc,input[i]);
    output[tid]=acc;
}
enum Phase { PACK, D2H, H2D, UNPACK, LOCAL, INNER, EDGE, DIAG, DIAG_COPY, INIT, INIT_COPY, EXPORT_KERNEL, EXPORT_COPY, PHASES };
const char* phase_names[]={"pack","d2h","h2d","unpack","local_halo","interior","edge","diagnostic_kernel","diagnostic_d2h","initial_kernel","initial_h2d","export_kernel","export_d2h"};
struct Profile {
    cudaEvent_t begin[PHASES], end[PHASES];
    double seconds[PHASES]; bool used[PHASES];
    double mpi_post=0, send_wait=0, mpi_wait=0, step_wall=0, diagnostic_wall=0, mpi_reduce=0, export_wall=0;
    Profile() { for(int i=0;i<PHASES;++i) { seconds[i]=0; used[i]=false; CUDA(cudaEventCreate(&begin[i])); CUDA(cudaEventCreate(&end[i])); } }
    void start(Phase p,cudaStream_t s) { used[p]=true; CUDA(cudaEventRecord(begin[p],s)); }
    void stop(Phase p,cudaStream_t s) { CUDA(cudaEventRecord(end[p],s)); }
    void collect() { // Called only after streams finish; no phase barriers.
        for(int p=0;p<PHASES;++p) if(used[p]) {
            float ms; CUDA(cudaEventElapsedTime(&ms,begin[p],end[p])); seconds[p]+=ms*.001; used[p]=false;
        }
    }
    void close() { for(int i=0;i<PHASES;++i) { CUDA(cudaEventDestroy(begin[i])); CUDA(cudaEventDestroy(end[i])); } }
};
struct Device {
    Shape v;
    UpdateRegion region;
    double *prev, *cur, *next, *tables[3];
    double *send, *receive, *host_send, *host_receive;
    Partial *partial[2], *host_partial;
    std::size_t offset[6], count[6], face_total, partial_count;
    bool remote[6];
};

Device allocate_device(const MpiBlock& b, const Grid& g, cudaStream_t compute) {
    if (b.size > std::numeric_limits<std::size_t>::max() / sizeof(double))
        throw std::overflow_error("GPU field bytes overflow");

    Device d = {};
    d.v = shape(b, g);
    d.region = make_update_region(b.count[0], b.count[1], b.count[2]);
    for (int face = 0; face < 6; ++face) {
        const int axis = face / 2;
        d.count[face] = static_cast<std::size_t>(b.count[(axis+1)%3]) * b.count[(axis+2)%3];
        d.remote[face] = b.dims[axis] > 1 && b.neighbors[axis][face%2] != MPI_PROC_NULL;
        d.offset[face] = d.face_total;
        if (d.remote[face]) {
            if (d.count[face] > INT_MAX) throw std::overflow_error("MPI face count overflow");
            d.face_total += d.count[face];
        }
    }

    const std::size_t field_bytes = b.size * sizeof(double);
    CUDA(cudaMalloc(&d.prev, field_bytes));
    CUDA(cudaMalloc(&d.cur, field_bytes));
    CUDA(cudaMalloc(&d.next, field_bytes));
    CUDA(cudaMemsetAsync(d.prev, 0, field_bytes, compute));
    CUDA(cudaMemsetAsync(d.cur, 0, field_bytes, compute));
    CUDA(cudaMemsetAsync(d.next, 0, field_bytes, compute));
    for (int axis = 0; axis < 3; ++axis)
        CUDA(cudaMalloc(&d.tables[axis], (static_cast<std::size_t>(b.count[axis])+1) * sizeof(double)));
    if (d.face_total) {
        const std::size_t face_bytes = d.face_total * sizeof(double);
        CUDA(cudaMalloc(&d.send, face_bytes));
        CUDA(cudaMalloc(&d.receive, face_bytes));
        CUDA(cudaMallocHost(&d.host_send, face_bytes));
        CUDA(cudaMallocHost(&d.host_receive, face_bytes));
    }
    d.partial_count = std::min<std::size_t>(blocks(d.v.active), 128) * THREADS;
    for (auto& partial : d.partial)
        CUDA(cudaMalloc(&partial, d.partial_count * sizeof(Partial)));
    CUDA(cudaMallocHost(&d.host_partial, sizeof(Partial)));
    CUDA(cudaStreamSynchronize(compute));
    return d;
}

void free_device(Device& d) {
    CUDA(cudaFree(d.prev));
    CUDA(cudaFree(d.cur));
    CUDA(cudaFree(d.next));
    for (auto table : d.tables) CUDA(cudaFree(table));
    if (d.face_total) {
        CUDA(cudaFree(d.send));
        CUDA(cudaFree(d.receive));
        CUDA(cudaFreeHost(d.host_send));
        CUDA(cudaFreeHost(d.host_receive));
    }
    for (auto partial : d.partial) CUDA(cudaFree(partial));
    CUDA(cudaFreeHost(d.host_partial));
}

void launch_update(const Device& d, Profile& p, cudaStream_t compute, int step, bool interior) {
    const std::size_t count = interior ? d.region.interior : d.region.boundary;
    if (!count) return;
    const Phase phase = interior ? INNER : EDGE;
    p.start(phase, compute);
    if (interior)
        update<true><<<blocks(count),THREADS,0,compute>>>(d.prev,d.cur,d.next,d.v,d.region,step==1);
    else
        update<false><<<blocks(count),THREADS,0,compute>>>(d.prev,d.cur,d.next,d.v,d.region,step==1);
    CUDA(cudaGetLastError());
    p.stop(phase, compute);
}

int begin_halo_exchange(const Device& d, const MpiBlock& b, Profile& p,
                        cudaStream_t transfer, MPI_Request* requests) {
    int pending = 0;
    const auto start = timer_now();
    for (int f = 0; f < 6; ++f) if (d.remote[f])
        MPI_Irecv(d.host_receive+d.offset[f],static_cast<int>(d.count[f]),MPI_DOUBLE,
            b.neighbors[f/2][f%2],f^1,b.comm,&requests[pending++]);
    p.mpi_post += seconds_since(start);

    p.start(PACK, transfer);
    for (int f = 0; f < 6; ++f) if (d.remote[f])
        face_kernel<<<blocks(d.count[f]),THREADS,0,transfer>>>(d.cur,d.send+d.offset[f],d.v,f,0);
    CUDA(cudaGetLastError());
    p.stop(PACK, transfer);
    p.start(D2H, transfer);
    if (d.face_total)
        CUDA(cudaMemcpyAsync(d.host_send,d.send,d.face_total*sizeof(double),cudaMemcpyDeviceToHost,transfer));
    p.stop(D2H, transfer);
    return pending;
}

void finish_halo_exchange(const Device& d, const MpiBlock& b, Profile& p,
                          cudaStream_t transfer, MPI_Request* requests, int pending) {
    auto start = timer_now();
    CUDA(cudaStreamSynchronize(transfer));
    p.send_wait += seconds_since(start);

    start = timer_now();
    for (int f = 0; f < 6; ++f) if (d.remote[f])
        MPI_Isend(d.host_send+d.offset[f],static_cast<int>(d.count[f]),MPI_DOUBLE,
            b.neighbors[f/2][f%2],f,b.comm,&requests[pending++]);
    p.mpi_post += seconds_since(start);

    start = timer_now();
    MPI_Waitall(pending, requests, MPI_STATUSES_IGNORE);
    p.mpi_wait += seconds_since(start);

    p.start(H2D, transfer);
    if (d.face_total)
        CUDA(cudaMemcpyAsync(d.receive,d.host_receive,d.face_total*sizeof(double),cudaMemcpyHostToDevice,transfer));
    p.stop(H2D, transfer);
    p.start(UNPACK, transfer);
    for (int f = 0; f < 6; ++f) if (d.remote[f])
        face_kernel<<<blocks(d.count[f]),THREADS,0,transfer>>>(d.cur,d.receive+d.offset[f],d.v,f,1);
    CUDA(cudaGetLastError());
    p.stop(UNPACK, transfer);
    p.start(LOCAL, transfer);
    for (int f = 0; f < 6; ++f) if (!d.remote[f])
        face_kernel<<<blocks(d.count[f]),THREADS,0,transfer>>>(d.cur,0,d.v,f,f/2<2?2:3);
    CUDA(cudaGetLastError());
    p.stop(LOCAL, transfer);
}

void advance_step(const Device& d, const MpiBlock& b, Profile& p, int step, bool overlap,
                  cudaStream_t compute, cudaStream_t transfer, cudaEvent_t halo_ready) {
    MPI_Request requests[12];
    const int pending = begin_halo_exchange(d, b, p, transfer, requests);
    if (overlap) launch_update(d, p, compute, step, true);
    finish_halo_exchange(d, b, p, transfer, requests, pending);

    CUDA(cudaEventRecord(halo_ready, transfer));
    CUDA(cudaStreamWaitEvent(compute, halo_ready, 0));
    if (!overlap) launch_update(d, p, compute, step, true);
    launch_update(d, p, compute, step, false);
    CUDA(cudaStreamSynchronize(compute));
}

Diagnostics diagnose(const Device& d,Profile& p,cudaStream_t compute,
                     const MpiBlock& b,const Grid& g,const Params& args,int step) {
    const timespec mark=timer_now(); p.start(DIAG,compute);
    diagnostic<<<static_cast<int>(d.partial_count/THREADS),THREADS,0,compute>>>(d.prev,d.cur,d.next,d.v,
        d.tables[0],d.tables[1],d.tables[2],std::cos(g.omega*step*args.dt),1/(args.dt*args.dt),step,d.partial[0]);
    CUDA(cudaGetLastError());
    std::size_t n=d.partial_count; int src=0;
    while(n>1) {
        const std::size_t out=(n+255)/256;
        reduce_partials<<<blocks(out),THREADS,0,compute>>>(d.partial[src],d.partial[1-src],n);
        CUDA(cudaGetLastError()); n=out; src=1-src;
    }
    p.stop(DIAG,compute); p.start(DIAG_COPY,compute);
    CUDA(cudaMemcpyAsync(d.host_partial,d.partial[src],sizeof(Partial),cudaMemcpyDeviceToHost,compute));
    p.stop(DIAG_COPY,compute); CUDA(cudaStreamSynchronize(compute));
    double local[]={d.host_partial->error,d.host_partial->change,d.host_partial->residual}, global[3], sum;
    const timespec reduce_start=timer_now();
    MPI_Allreduce(local,global,3,MPI_DOUBLE,MPI_MAX,b.comm);
    MPI_Allreduce(&d.host_partial->sum,&sum,1,MPI_DOUBLE,MPI_SUM,b.comm);
    p.mpi_reduce+=seconds_since(reduce_start);
    if(!std::isfinite(global[0]) || !std::isfinite(sum)) throw std::runtime_error("Nonfinite GPU solution/diagnostics");
    p.diagnostic_wall+=seconds_since(mark);
    return Diagnostics(step,global[0],global[1],std::sqrt(sum/g.active),global[2]);
}
std::string rank_directory(const Params& p, int rank) {
    std::ostringstream name;
    name << p.output << "/rank_" << std::setfill('0') << std::setw(4) << rank;
    return name.str();
}

struct RankOutput {
    std::string path;
    std::vector<int> samples[3];
};

RankOutput init_rank_output(const Params& p, const MpiBlock& b, int rank) {
    RankOutput out;
    out.path = rank_directory(p, rank);
    if (mkdir(out.path.c_str(), 0777) != 0)
        throw std::runtime_error("Cannot create " + out.path);
    for (int axis = 0; axis < 3; ++axis) {
        const int offset = (p.sample_stride - b.origin[axis] % p.sample_stride) % p.sample_stride;
        for (long long i = offset; i < b.count[axis]; i += p.sample_stride)
            out.samples[axis].push_back(static_cast<int>(i)+1);
    }
    return out;
}

void write_layout(const Params& p, const MpiBlock& b, int ranks) {
    std::ofstream file(p.output + "/rank_layout.json");
    file.exceptions(std::ios::failbit | std::ios::badbit);
    file << "{\"dims\":[" << b.dims[0] << ',' << b.dims[1] << ',' << b.dims[2] << "],\"blocks\":[\n";
    for (int rank = 0; rank < ranks; ++rank) {
        int coords[3];
        MPI_Cart_coords(b.comm, rank, 3, coords);
        file << (rank ? ",\n" : "") << "{\"rank\":" << rank << ",\"origin\":[";
        for (int axis = 0; axis < 3; ++axis) {
            const int z = axis == 2;
            if (axis) file << ',';
            file << mpi_part_begin(p.n-z, b.dims[axis], coords[axis])+z;
        }
        file << "],\"count\":[";
        for (int axis = 0; axis < 3; ++axis) {
            if (axis) file << ',';
            file << mpi_part_size(p.n-(axis == 2), b.dims[axis], coords[axis]);
        }
        file << "]}";
    }
    file << "\n]}\n";
    file.close();
}

struct Samples { int first[3], count[3], stride; std::size_t total; };
__global__ void export_values(const double* prev,const double* cur,const double* next,Shape v,
                              const double* x,const double* y,const double* z,Samples samples,
                              double time_factor,double inv_dt2,int step,double* output) {
    for(std::size_t t=blockIdx.x*blockDim.x+threadIdx.x;t<samples.total;t+=gridDim.x*blockDim.x) {
        std::size_t rest=t;
        int k=samples.first[2]+(rest%samples.count[2])*samples.stride; rest/=samples.count[2];
        int j=samples.first[1]+(rest%samples.count[1])*samples.stride;
        int i=samples.first[0]+(rest/samples.count[1])*samples.stride;
        const std::size_t q=i*v.s[0]+j*v.s[1]+k;
        const double value=step?next[q]:cur[q], exact=((x[i]*y[j])*time_factor)*z[k];
        output[t]=value; output[samples.total+t]=value-exact;
        output[2*samples.total+t]=fabs(exact)<=1e-12?0:fabs(value-exact)/fabs(exact);
        if(step) output[3*samples.total+t]=value-cur[q];
        if(step>1) output[4*samples.total+t]=(next[q]-2*cur[q]+prev[q]-lap(cur,q,v))*inv_dt2;
    }
}
struct ExportBuffer {
    Samples samples; double *device=0,*host=0;
    ExportBuffer(const RankOutput& out,const Params& p,bool enabled) {
        samples.total=enabled?1:0; samples.stride=p.sample_stride;
        for(int a=0;a<3;++a) {
            samples.count[a]=static_cast<int>(out.samples[a].size());
            samples.first[a]=out.samples[a].empty()?0:out.samples[a][0];
            samples.total*=samples.count[a];
        }
        if(samples.total>std::numeric_limits<std::size_t>::max()/40) throw std::overflow_error("Export bytes overflow");
        if(samples.total) { CUDA(cudaMalloc(&device,samples.total*40)); CUDA(cudaMallocHost(&host,samples.total*40)); }
    }
    void close() { if(device) CUDA(cudaFree(device)); if(host) CUDA(cudaFreeHost(host)); }
};
void save_layer(const Device& d,Profile& profile,cudaStream_t compute,
                ExportBuffer& buffer,const RankOutput& out,
                const Params& p,const Grid& g,int step) {
    const timespec mark=timer_now();
    const int kinds=step<2?3+step:5;
    profile.start(EXPORT_KERNEL,compute);
    if(buffer.samples.total) export_values<<<blocks(buffer.samples.total),THREADS,0,compute>>>(
        d.prev,d.cur,d.next,d.v,d.tables[0],d.tables[1],d.tables[2],buffer.samples,
        std::cos(g.omega*step*p.dt),1/(p.dt*p.dt),step,buffer.device);
    CUDA(cudaGetLastError()); profile.stop(EXPORT_KERNEL,compute); profile.start(EXPORT_COPY,compute);
    if(buffer.samples.total) CUDA(cudaMemcpyAsync(buffer.host,buffer.device,buffer.samples.total*kinds*8,cudaMemcpyDeviceToHost,compute));
    profile.stop(EXPORT_COPY,compute); CUDA(cudaStreamSynchronize(compute));
    const char* names[]={"field_","error_","relative_error_","change_","residual_"};
    for(int kind=0;kind<kinds;++kind) {
        std::ofstream file(out.path+"/"+names[kind]+std::to_string(step)+".bin",std::ios::binary);
        file.exceptions(std::ios::failbit|std::ios::badbit);
        if(buffer.samples.total) file.write(reinterpret_cast<const char*>(buffer.host+kind*buffer.samples.total),buffer.samples.total*8);
        file.close();
    }
    profile.export_wall+=seconds_since(mark);
}
struct Placement {
    int device, local_rank, major, minor;
    std::size_t total_memory;
    char host[MPI_MAX_PROCESSOR_NAME], bus[32];
};
Placement select_device() {
    Placement p = {};
    int length;
    MPI_Get_processor_name(p.host,&length);
    MPI_Comm local;
    MPI_Comm_split_type(MPI_COMM_WORLD,MPI_COMM_TYPE_SHARED,0,MPI_INFO_NULL,&local);
    int local_size;
    MPI_Comm_rank(local,&p.local_rank); MPI_Comm_size(local,&local_size);
    int count; CUDA(cudaGetDeviceCount(&count));
    if(!count || (count!=1 && p.local_rank>=count)) throw std::runtime_error("Not enough visible GPUs for one GPU per local rank");
    p.device=count==1?0:p.local_rank;
    CUDA(cudaSetDevice(p.device)); CUDA(cudaFree(0));
    cudaDeviceProp properties;
    CUDA(cudaGetDeviceProperties(&properties,p.device));
    p.major = properties.major;
    p.minor = properties.minor;
    p.total_memory = properties.totalGlobalMem;
    if(p.major<3 || (p.major==3 && p.minor<5)) throw std::runtime_error("Compute capability >=3.5 required");
    CUDA(cudaDeviceGetPCIBusId(p.bus,sizeof(p.bus),p.device));
    std::vector<char> buses(static_cast<std::size_t>(local_size)*sizeof(p.bus));
    MPI_Allgather(p.bus,sizeof(p.bus),MPI_CHAR,buses.data(),sizeof(p.bus),MPI_CHAR,local);
    for(int a=0;a<local_size;++a) for(int b=a+1;b<local_size;++b)
        if(!std::strcmp(&buses[a*sizeof(p.bus)],&buses[b*sizeof(p.bus)]))
            throw std::runtime_error("Two local ranks selected the same GPU; check allocation and CUDA_VISIBLE_DEVICES");
    MPI_Comm_free(&local); return p;
}
void initialize_field(const Device& d, const MpiBlock& b, const Grid& g, double* host_tables[3],
                      Profile& profile, cudaStream_t compute) {
    const double pi = std::acos(-1.0);
    for (int axis = 0; axis < 3; ++axis) {
        const double frequency = axis == 2 ? pi : 2*pi;
        host_tables[axis][0] = 0;
        for (int i = 1; i <= b.count[axis]; ++i)
            host_tables[axis][i] = std::sin(frequency * (b.origin[axis]+i-1) / g.n);
    }

    profile.start(INIT_COPY, compute);
    for (int axis = 0; axis < 3; ++axis) {
        const std::size_t bytes = (static_cast<std::size_t>(b.count[axis])+1) * sizeof(double);
        CUDA(cudaMemcpyAsync(d.tables[axis], host_tables[axis], bytes, cudaMemcpyHostToDevice, compute));
    }
    profile.stop(INIT_COPY, compute);
    profile.start(INIT, compute);
    initial<<<blocks(d.v.active),THREADS,0,compute>>>(d.cur,d.v,d.tables[0],d.tables[1],d.tables[2]);
    CUDA(cudaGetLastError());
    profile.stop(INIT, compute);
    CUDA(cudaStreamSynchronize(compute));
}

struct ExtraTimes { double setup=0, cleanup=0, mpi_init=0, cuda_context=0; };
void run_cuda(const Params& p,const Grid& g,const MpiBlock& b,int rank,bool overlap,
              std::vector<Diagnostics>& history,Timings& timing,Profile& profile,ExtraTimes& extra,
              timespec total_start) {
    cudaStream_t compute, transfer;
    cudaEvent_t halo_ready;
    CUDA(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    CUDA(cudaStreamCreateWithFlags(&transfer, cudaStreamNonBlocking));
    CUDA(cudaEventCreateWithFlags(&halo_ready, cudaEventDisableTiming));
    Device d = allocate_device(b, g, compute);
    Output out; RankOutput rank_out;
    const bool exporting=p.mode=="export", detailed=p.mode!="bench";
    if(exporting) {
        if(rank==0) init_output(out,p,g,true);
        MPI_Barrier(b.comm); rank_out=init_rank_output(p,b,rank);
    }
    ExportBuffer export_buffer(rank_out,p,exporting);
    double* host_tables[3];
    for(int a=0;a<3;++a) CUDA(cudaMallocHost(&host_tables[a],(static_cast<std::size_t>(b.count[a])+1)*8));
    extra.setup=seconds_since(total_start);
    const timespec solve_start=timer_now();
    initialize_field(d, b, g, host_tables, profile, compute);
    timing.init_seconds=seconds_since(solve_start);
    if(detailed) {
        const Diagnostics diag=diagnose(d,profile,compute,b,g,p,0);
        if(rank==0) history[0]=diag;
    }
    if(exporting) {
        save_layer(d,profile,compute,export_buffer,rank_out,p,g,0);
        if(rank==0) write_diagnostics(out,p,history[0],"field_0.bin");
    }
    profile.collect();
    const timespec steps_start=timer_now();
    for(int step=1;step<=p.steps;++step) {
        const timespec step_start=timer_now();
        advance_step(d, b, profile, step, overlap, compute, transfer, halo_ready);
        profile.step_wall+=seconds_since(step_start);
        if(detailed) {
            const Diagnostics diag=diagnose(d,profile,compute,b,g,p,step);
            if(rank==0) history[step]=diag;
            const bool snapshot = exporting && (step % p.export_every == 0 || step == p.steps);
            if (snapshot) save_layer(d, profile, compute, export_buffer, rank_out, p, g, step);
            if (exporting && rank == 0)
                write_diagnostics(out, p, history[step], snapshot ? "field_"+std::to_string(step)+".bin" : "");
        }
        std::swap(d.prev, d.cur);
        std::swap(d.cur, d.next);
        profile.collect();
    }
    const timespec end=timer_now();
    timing.solve_seconds=elapsed_seconds(solve_start,end); timing.steps_seconds=elapsed_seconds(steps_start,end);
    const timespec cleanup_start=timer_now();
    if(exporting && rank==0) out.csv.close();
    for(int a=0;a<3;++a) CUDA(cudaFreeHost(host_tables[a]));
    export_buffer.close();
    free_device(d);
    CUDA(cudaEventDestroy(halo_ready));
    CUDA(cudaStreamDestroy(transfer));
    CUDA(cudaStreamDestroy(compute));
    extra.cleanup+=seconds_since(cleanup_start);
}

void print_rank_timings(int rank, int ranks, bool overlap, const Placement& place,
                        const Timings& timing, const Profile& profile, const ExtraTimes& extra) {
    std::ostringstream line;
    line << std::fixed << std::setprecision(9)
         << "rank=" << rank << " rank_total_seconds=" << timing.total_seconds
         << " rank_init_seconds=" << timing.init_seconds
         << " rank_solve_seconds=" << timing.solve_seconds
         << " rank_steps_seconds=" << timing.steps_seconds
         << " overlap=" << (overlap ? "on" : "off") << " gpus=" << ranks
         << " device=" << place.device << " local_rank=" << place.local_rank
         << " host=" << place.host << " pci_bus=" << place.bus
         << " arch=" << WAVE_CUDA_ARCH << " cuda_runtime=" << CUDART_VERSION
         << " compute_capability=" << place.major << '.' << place.minor
         << " gpu_total_bytes=" << place.total_memory
         << " setup_seconds=" << extra.setup << " mpi_init_seconds=" << extra.mpi_init
         << " cuda_context_seconds=" << extra.cuda_context << " cleanup_seconds=" << extra.cleanup
         << " mpi_post_seconds=" << profile.mpi_post << " send_ready_wait_seconds=" << profile.send_wait
         << " mpi_wait_seconds=" << profile.mpi_wait << " step_wall_seconds=" << profile.step_wall
         << " diagnostic_seconds=" << profile.diagnostic_wall << " mpi_reduce_seconds=" << profile.mpi_reduce
         << " export_seconds=" << profile.export_wall;
    for (int i = 0; i < PHASES; ++i)
        line << ' ' << phase_names[i] << "_seconds=" << profile.seconds[i];
    line << '\n';
    std::fputs(line.str().c_str(), stdout);
    std::fflush(stdout);
}
} // namespace
#ifndef WAVE_CUDA_NO_MAIN
int main(int argc,char** argv) {
    const timespec total_start=timer_now();
    if(MPI_Init(&argc,&argv)!=MPI_SUCCESS) return 1;
    ExtraTimes extra; extra.mpi_init=seconds_since(total_start);
    int rank=0,ranks=0; MPI_Comm_rank(MPI_COMM_WORLD,&rank); MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    bool active=true;
    try {
        bool overlap=true; std::vector<char*> args(1,argv[0]);
        for(int i=1;i<argc;++i) {
            if(std::string(argv[i])=="--overlap") {
                if(++i==argc || (std::string(argv[i])!="on" && std::string(argv[i])!="off")) throw std::invalid_argument("--overlap requires on or off");
                overlap=std::string(argv[i])=="on";
            } else args.push_back(argv[i]);
        }
        Params p;
        int proceed=rank==0?parse_args(static_cast<int>(args.size()),args.data(),p,false):0;
        MPI_Bcast(&proceed,1,MPI_INT,0,MPI_COMM_WORLD);
        if(!proceed) {
            if(rank==0) std::cout<<"CUDA: --overlap on|off (default on); one MPI rank per GPU.\n";
            MPI_Finalize(); return 0;
        }
        if(rank) parse_args(static_cast<int>(args.size()),args.data(),p,false);
        if (p.steps == INT_MAX) throw std::invalid_argument("Step count too large");
        if (p.n == INT_MAX) throw std::invalid_argument("Grid dimension too large");
        Grid g=make_grid(p); MpiBlock b=make_mpi_block(p.n);
        const timespec context_start=timer_now(); const Placement place=select_device(); extra.cuda_context=seconds_since(context_start);
        Profile profile;
        Timings timing={}; std::vector<Diagnostics> history;
        if(rank==0 && p.mode!="bench") history.resize(static_cast<std::size_t>(p.steps)+1);
        run_cuda(p,g,b,rank,overlap,history,timing,profile,extra,total_start);
        double intervals[] = {timing.init_seconds, timing.solve_seconds, timing.steps_seconds};
        double maxima[3];
        MPI_Reduce(intervals,maxima,3,MPI_DOUBLE,MPI_MAX,0,b.comm);
        unsigned long long local_size=b.size,allocated=0;
        MPI_Reduce(&local_size,&allocated,1,MPI_UNSIGNED_LONG_LONG,MPI_SUM,0,b.comm);
        if(rank==0 && p.mode=="export") write_layout(p,b,ranks);
        const timespec finish_start=timer_now();
        profile.close(); MPI_Comm_free(&b.comm); CUDA(cudaDeviceReset()); MPI_Finalize(); active=false;
        extra.cleanup+=seconds_since(finish_start); timing.total_seconds=seconds_since(total_start);
        if(rank==0) {
            Timings summary = timing;
            summary.init_seconds = maxima[0];
            summary.solve_seconds = maxima[1];
            summary.steps_seconds = maxima[2];
            g.size = static_cast<std::size_t>(allocated);
            print_result(p, g, "mpi_cuda", 1, summary, history, ranks);
        }
        print_rank_timings(rank, ranks, overlap, place, timing, profile, extra);
    } catch(const std::exception& e) {
        std::cerr<<"Rank "<<rank<<": "<<e.what()<<'\n';
        if(active) MPI_Abort(MPI_COMM_WORLD,1); return 1;
    }
}
#endif
