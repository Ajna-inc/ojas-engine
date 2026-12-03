// Prints the sizes of the driver structs `src/sys.rs` mirrors, from NVIDIA's own headers.
// usage (OGKM = a checkout of NVIDIA/open-gpu-kernel-modules at the driver's tag):
//   gcc -I$OGKM/kernel-open/common/inc -I$OGKM/src/common/sdk/nvidia/inc -I$OGKM/src/nvidia/arch/nvalloc/unix/include tools/abi_sizes.c -o /tmp/abi && /tmp/abi
#include <stdio.h>
#include <stddef.h>
#include <nv-ioctl.h>
#include <nvos.h>
#include <nv-unix-nvos-params-wrappers.h>
#include <alloc/alloc_channel.h>
#include <class/cl0070.h>
#include <class/clc56f.h>
#include <class/cl0080.h>
#include <class/cl2080.h>
#include <ctrl/ctrl0000/ctrl0000gpu.h>
#include <ctrl/ctrl0000/ctrl0000system.h>
#include <ctrl/ctrl0080/ctrl0080gpu.h>
#include <ctrl/ctrl2080/ctrl2080gpu.h>
#include <ctrl/ctrl2080/ctrl2080gr.h>
#include <ctrl/ctrl2080/ctrl2080fb.h>
#define S(t) printf("%-52s %zu\n", #t, sizeof(t))
int main(void) {
    S(nv_ioctl_card_info_t); S(nv_ioctl_rm_api_version_t); S(nv_ioctl_register_fd_t);
    S(NVOS00_PARAMETERS); S(NVOS21_PARAMETERS); S(NVOS54_PARAMETERS);
    S(NV0080_ALLOC_PARAMETERS); S(NV2080_ALLOC_PARAMETERS);
    S(NV0000_CTRL_GPU_GET_ATTACHED_IDS_PARAMS); S(NV0000_CTRL_GPU_GET_ID_INFO_V2_PARAMS);
    S(NV0000_CTRL_SYSTEM_GET_BUILD_VERSION_V2_PARAMS); S(NV0080_CTRL_GPU_GET_CLASSLIST_V2_PARAMS);
    S(NV2080_CTRL_GR_GET_INFO_V2_PARAMS); S(NV2080_CTRL_GPU_GET_NAME_STRING_PARAMS);
    S(NV2080_CTRL_GPU_GET_GID_INFO_PARAMS); S(NV2080_CTRL_FB_GET_INFO_V2_PARAMS);
    S(NV_MEMORY_ALLOCATION_PARAMS); S(NV_VASPACE_ALLOCATION_PARAMETERS); S(NV_MEMORY_VIRTUAL_ALLOCATION_PARAMS);
    S(NVOS34_PARAMETERS); S(NVOS46_PARAMETERS); S(NVOS47_PARAMETERS);
    S(nv_ioctl_nvos02_parameters_with_fd); S(nv_ioctl_nvos33_parameters_with_fd);
    S(NV_CHANNEL_ALLOC_PARAMS); S(NV_CHANNEL_GROUP_ALLOCATION_PARAMETERS); S(NV_CTXSHARE_ALLOCATION_PARAMETERS);
#define O(t, f) printf("%s.%s@%zu\n", #t, #f, offsetof(t, f))
    O(NV_CHANNEL_ALLOC_PARAMS, gpFifoOffset); O(NV_CHANNEL_ALLOC_PARAMS, hContextShare); O(NV_CHANNEL_ALLOC_PARAMS, hVASpace);
    O(NV_CHANNEL_ALLOC_PARAMS, hUserdMemory); O(NV_CHANNEL_ALLOC_PARAMS, userdOffset); O(NV_CHANNEL_ALLOC_PARAMS, engineType);
    O(Nvc56fControl, GPGet); O(Nvc56fControl, GPPut);
    printf("card_info.gpu_id@%zu minor@%zu\n", offsetof(nv_ioctl_card_info_t, gpu_id), offsetof(nv_ioctl_card_info_t, minor_number));
    return 0;
}
