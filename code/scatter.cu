// TRACE_OPT HYP-037. Byte-accurate cache transport. No attention or model compute.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cstring>
#define CK(x) do {auto err=(x); if(err!=cudaSuccess) {fprintf(stderr,"%s at line %d\n",cudaGetErrorString(err),__LINE__); exit(2);} } while(0)
using U=uint32_t;
using Clock=std::chrono::steady_clock;
using Row=std::vector<int>;
using Trace=std::vector<std::vector<Row>>;
constexpr int G=8,H=8, WORDS=9216/4;
struct Ref {int slot, page;};
__host__ __device__ U pattern(U page,U offset){
    return (page*2654435761u) ^ (offset*2246822519u);
}
__global__ void scatter(const U* staging,const int* ids,U* cache){
    int j=blockIdx.x;
    for(int i=threadIdx.x;i<WORDS;i+=blockDim.x)
        cache[ids[j]*WORDS+i]=staging[j*WORDS+i];
}
__global__ void check_pages(const Ref* refs,const U* cache,U* errors){
    auto r=refs[blockIdx.x];
    for(int i=threadIdx.x;i<WORDS;i+=blockDim.x)
        if(cache[r.slot*WORDS+i]!=pattern(r.page,i)) atomicAdd(errors,1U);
}
Trace readTrace(const std::string &name){
    std::ifstream f(name);
    std::string line;
    Trace tr(67,std::vector<Row>(G*H));
    if(!getline(f,line)) throw std::runtime_error("missing trace");
    while(getline(f,line)){
        std::replace(line.begin(),line.end(),',',' ');
        std::istringstream in(line);
        int t,g,h,p;
        if(!(in>>t>>g>>h) || g<0 || g>=G || h<0 || h>=H) throw std::runtime_error("invalid trace");
        auto &r=tr.at(t).at(g*H+h);
        while(in>>p){
            if(p<0 || p>=277) throw std::runtime_error("page outside arena");
            r.push_back(p);
        }
    }
    for(const auto& step:tr) for(const auto& r:step)
        if(r.size()!=32) throw std::runtime_error("expected k32");
    return tr;
}
Trace churn(){
    std::mt19937 gen(37);
    Trace tr(64,std::vector<Row>(G*H));
    for(int t=0;t<64;++t) for(int h=0;h<G*H;++h){
        auto &r=tr[t][h];
        if(t) r=tr[t-1][h];
        for(int j=0;j<(t?43:128);++j){
            int p;
            do p=gen()%4016; while(std::find(r.begin(),r.end(),p)!=r.end());
            if(t) r[(j+43*t)%128]=p; else r.push_back(p);
        }
    }
    return tr;
}
double quantile(std::vector<double> a,double q){
    std::sort(a.begin(),a.end());
    double x=q*(a.size()-1);
    size_t i=(size_t)x;
    return a[i]+(x-i)*(a[std::min(i+1,a.size()-1)]-a[i]);
}
struct Entry {int slot, last;};
int main(int argc,char** argv) {
    if(argc!=5) {fprintf(stderr,"usage: scatter TRACE.csv|synthetic pool_MiB width repeat_id\n");return 1;}
    bool synth=std::string(argv[1])=="synthetic";
    int mib=atoi(argv[2]), w=atoi(argv[3]), rep=atoi(argv[4]);
    if((mib!=192&&mib!=256)||(w!=1&&w!=2&&w!=4&&w!=8))return 1;
    Trace tr=synth?churn():readTrace(argv[1]);
    const int P=synth?4016:277,K=synth?128:32;
    const int cap=mib*1048576/(G*H*9216)-16; // recent pages reserved only
    std::vector<U> host(size_t(G)*H*P*WORDS);
    for(int p=0;p<G*H*P;++p) for(int i=0;i<WORDS;++i) host[size_t(p)*WORDS+i]=pattern(p,i);
    U *cache,*staging,*pin,*errs;
    int *ids;
    Ref *refs;
    int maxLayer=H*cap;
    CK(cudaMalloc(&cache,size_t(maxLayer)*G*9216));
    CK(cudaMalloc(&staging,maxLayer*9216));
    CK(cudaMallocHost(&pin,maxLayer*9216));
    CK(cudaMalloc(&ids,maxLayer*sizeof(int)));
    CK(cudaMalloc(&refs,G*H*K*sizeof(Ref)));
    CK(cudaMalloc(&errs,sizeof(U)));
    CK(cudaMemset(errs,0,sizeof(U)));
    CK(cudaMemset(cache,0,size_t(maxLayer)*G*9216));
    CK(cudaDeviceSynchronize());
    std::vector<std::map<int,Entry>> pools(G*H/w);
    std::vector<double> ms, mb;
    std::vector<int> dest(maxLayer);
    std::vector<Ref> requested;
    requested.reserve(G*H*K);
    long long hits=0, reqs=0, checked=0;
    int age=0;
    double cold=0;
    for(int t=0;t<(int)tr.size();++t){
        auto start=Clock::now();
        requested.clear();
        int copies=0;
        for(int g=0;g<G;++g){
            int n=0;
            for(int h=0;h<H;h+=w){
                auto &pool=pools[(g*H+h)/w];
                Row pages;
                for(int i=0;i<w;++i){
                    auto &r=tr[t][g*H+h+i];
                    pages.insert(pages.end(),r.begin(),r.end());
                }
                std::sort(pages.begin(),pages.end());
                pages.erase(std::unique(pages.begin(),pages.end()),pages.end());
                if((int)pages.size()>cap){fprintf(stderr,"union exceeds budget\n");return 3;}
                for(int p:pages){
                    auto it=pool.find(p);
                    if(t) ++reqs;
                    if(it!=pool.end()){
                        if(t)++hits;
                        it->second.last=++age;
                        continue;
                    }
                    int slot=pool.size();
                    if(slot==cap){
                        auto victim=pool.end();
                        for(auto a=pool.begin();a!=pool.end();++a)
                            if(!std::binary_search(pages.begin(),pages.end(),a->first)
                                && (victim==pool.end() || a->second.last<victim->second.last)) victim=a;
                        if(victim==pool.end())return 4;
                        slot=victim->second.slot;
                        pool.erase(victim);
                    }
                    pool.emplace(p,Entry{slot,++age});
                    for(int i=0;i<w;++i){
                        int gh=g*H+h+i;
                        dest[n]=gh*cap+slot;
                        std::memcpy(pin+n*WORDS,host.data()+size_t(gh*P+p)*WORDS,9216);
                        ++n;
                    }
                }
                for(int i=0;i<w;++i){
                    int gh=g*H+h+i;
                    for(int p:tr[t][gh]) requested.push_back({gh*cap+pool.at(p).slot,gh*P+p});
                }
            }
            if(n){
                copies+=n;
                CK(cudaMemcpy(ids,dest.data(),n*sizeof(int),cudaMemcpyHostToDevice));
                CK(cudaMemcpy(staging,pin,n*9216,cudaMemcpyHostToDevice));
                scatter<<<n,256>>>(staging,ids,cache);
                CK(cudaGetLastError());
                CK(cudaDeviceSynchronize());
            }
        }
        CK(cudaMemcpy(refs,requested.data(),requested.size()*sizeof(Ref),cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
        double elapsed=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        if(t){ms.push_back(elapsed);mb.push_back(copies*9216.0/1e6);}else cold=elapsed;
        check_pages<<<requested.size(),256>>>(refs,cache,errs);
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        checked+=requested.size();
    }
    U bad;
    CK(cudaMemcpy(&bad,errs,sizeof(U),cudaMemcpyDeviceToHost));
    printf("{\"workload\":\"%s\",\"pool_mib\":%d,\"width\":%d,\"repeat\":%d,\"slots\":%d,\"steps\":%zu,\"checked_pages\":%lld,\"bad_words\":%u,\"hit_fraction\":%.7f,\"p50_mb\":%.5f,\"cold_ms\":%.5f,\"p50_ms\":%.5f,\"p95_ms\":%.5f}\n",
        synth?"synthetic":"recorded",mib,w,rep,cap,tr.size(),checked,bad,double(hits)/reqs,quantile(mb,.5),cold,quantile(ms,.5),quantile(ms,.95));
    CK(cudaFreeHost(pin)); CK(cudaFree(staging)); CK(cudaFree(cache));
    CK(cudaFree(errs)); CK(cudaFree(refs)); CK(cudaFree(ids));
    return bad?5:0;
}
