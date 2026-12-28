// Binary stdin/stdout transport. The trusted coordinator pins the model, device
// and block ownership once at process startup. No network listener on workers.
#include "bank.hpp"
#include <algorithm>
#include <sstream>
#include <fcntl.h>

static void read_all(void *data, size_t bytes) {
    if (std::fread(data,1,bytes,stdin)!=bytes) throw std::runtime_error("truncated request");
}
static void send_all(const void *data, size_t bytes) {
    if (std::fwrite(data,1,bytes,stdout)!=bytes) throw std::runtime_error("closed coordinator");
}

int main(int argc,char **argv) {
    try {
        if (argc!=5) throw std::runtime_error("usage: moenet-bank GGUF device threads blockList");
#ifdef _WIN32
        _setmode(_fileno(stdin),_O_BINARY);
        _setmode(_fileno(stdout),_O_BINARY);
#endif
        std::vector<int> layers;
        std::istringstream list(argv[4]);
        std::string token;
        while (std::getline(list,token,',')) layers.push_back(std::stoi(token));
        NanoBank bank(argv[1],argv[2],std::stoi(argv[3]),layers);
        uint32_t ready[]={0x31594452, uint32_t(layers.size())}; // RDY1
        send_all(ready,sizeof(ready));
        std::fflush(stdout);
        uint32_t last=0;
        for (;;) {
            uint32_t h[4];
            size_t n=std::fread(h,1,sizeof(h),stdin);
            if (!n && std::feof(stdin)) return 0;
            if (n!=sizeof(h) || h[0]!=0x31454f4d || h[1]<=last || h[2]>=40 || !h[3] || h[3]>64 ||
                std::find(layers.begin(),layers.end(),int(h[2]))==layers.end())
                throw std::runtime_error("invalid request or unowned layer");
            last=h[1];
            const int rows=int(h[3]);
            std::vector<float> x(rows*768),weights(rows*10),result(rows*768);
            std::vector<int32_t> ids(rows*10);
            read_all(x.data(),x.size()*4);
            read_all(ids.data(),ids.size()*4);
            read_all(weights.data(),weights.size()*4);
            for (float f:x) if (!std::isfinite(f)) throw std::runtime_error("nonfinite input");
            for (int r=0;r<rows;r++) {
                bool seen[512]={};
                for(int j=r*10;j<r*10+10;j++) {
                    if (ids[j]<0 || ids[j]>=512 || seen[ids[j]] || !(weights[j]>=0 && weights[j]<=4))
                        throw std::runtime_error("invalid top-k route");
                    seen[ids[j]]=true;
                }
            }
            bank.compute(int(h[2]),rows,x.data(),ids.data(),weights.data(),result.data());
            send_all(h,sizeof(h));
            send_all(result.data(),result.size()*4);
            if (std::fflush(stdout)) throw std::runtime_error("reply failed");
        }
    } catch(const std::exception &e) {
        std::fprintf(stderr,"moenet-bank: %s\n",e.what());
        return 1;
    }
}
