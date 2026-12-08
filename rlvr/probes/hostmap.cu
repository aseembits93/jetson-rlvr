#include <cuda_runtime.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <grp.h>
#include <cstdio>
__global__ void write_value(int* p) { p[0] = 42; }
#define CHECK(call) do { cudaError_t s=(call); if(s!=cudaSuccess){fprintf(stderr,"%s: %s\n",#call,cudaGetErrorString(s)); return 2;} } while(0)
int main() {
    int* p=(int*)mmap(nullptr,4096,PROT_READ|PROT_WRITE,MAP_SHARED|MAP_ANONYMOUS,-1,0);
    if(p==MAP_FAILED) return 1;
    p[0]=0;
    pid_t pid=fork();
    if(pid==0) {
        if(setgroups(0,nullptr)||setgid(23456)||setuid(23456)) return 3;
        CHECK(cudaSetDeviceFlags(cudaDeviceMapHost));
        CHECK(cudaHostRegister(p,4096,cudaHostRegisterMapped));
        void* gpu=nullptr;
        CHECK(cudaHostGetDevicePointer(&gpu,p,0));
        write_value<<<1,1>>>((int*)gpu);
        CHECK(cudaDeviceSynchronize());
        CHECK(cudaHostUnregister(p));
        return 0;
    }
    int status=0; waitpid(pid,&status,0);
    printf("child_status=%d supervisor_value=%d\n",status,p[0]);
    return status==0 && p[0]==42 ? 0 : 4;
}
