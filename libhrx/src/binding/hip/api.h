// Copyright 2025 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_EXPERIMENTAL_STREAMING_BINDING_HIP_API_H_
#define IREE_EXPERIMENTAL_STREAMING_BINDING_HIP_API_H_

// HIP API compatibility layer
// This allows HIP applications to run on IREE Stream HAL backends

#include <stddef.h>
#include <stdint.h>

#include "hrx_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

//===----------------------------------------------------------------------===//
// Export macros
//===----------------------------------------------------------------------===//

#ifdef _WIN32
#ifdef IREE_HAL_STREAMING_HIP_EXPORTS
#define HIPAPI __declspec(dllexport)
#else
#define HIPAPI __declspec(dllimport)
#endif  // IREE_HAL_STREAMING_HIP_EXPORTS
#else
#define HIPAPI __attribute__((visibility("default")))
#endif  // _WIN32

//===----------------------------------------------------------------------===//
// HIP types
//===----------------------------------------------------------------------===//

typedef int hipDevice_t;
typedef struct hipCtx_st* hipCtx_t;
typedef struct hipModule_st* hipModule_t;
typedef struct hipFunction_st* hipFunction_t;
typedef struct hipKernel_st* hipKernel_t;
typedef struct hipLibrary_st* hipLibrary_t;
typedef struct ihipLinkState_t* hipLinkState_t;
typedef struct hipStream_st* hipStream_t;
typedef struct hipEvent_st* hipEvent_t;
typedef struct hipArray_st* hipArray_t;
typedef const struct hipArray_st* hipArray_const_t;
typedef struct ihipExecutionCtx_t* hipExecutionCtx_t;
typedef struct ihipDevResourceDesc_t* hipDevResourceDesc_t;
typedef void* hipDeviceptr_t;

typedef enum hipDevResourceType {
  hipDevResourceTypeInvalid = 0,
  hipDevResourceTypeSm = 1,
  hipDevResourceTypeWorkqueueConfig = 1000,
  hipDevResourceTypeWorkqueue = 10000,
} hipDevResourceType;

typedef enum hipDevSmResourceGroup_flags {
  hipDevSmResourceGroupDefault = 0,
  hipDevSmResourceGroupBackfill = 0x1,
} hipDevSmResourceGroup_flags;

typedef enum hipDevSmResourceSplitByCount_flags {
  hipDevSmResourceSplitIgnoreSmCoscheduling = 0x1,
  hipDevSmResourceSplitMaxPotentialClusterSize = 0x2,
} hipDevSmResourceSplitByCount_flags;

typedef enum hipDevWorkqueueConfigScope {
  hipDevWorkqueueConfigScopeDeviceCtx = 0,
  hipDevWorkqueueConfigScopeGreenCtxBalanced = 1,
} hipDevWorkqueueConfigScope;

#define HIP_RESOURCE_ABI_BYTES 40

typedef struct hipDevSmResource {
  // Number of SMs represented by this resource.
  unsigned int smCount;
  // Smallest valid SM partition size.
  unsigned int minSmPartitionSize;
  // Required SM count alignment for coscheduled work.
  unsigned int smCoscheduledAlignment;
  // Resource flags from hipDevSmResourceGroup_flags.
  unsigned int flags;
} hipDevSmResource;

typedef struct hipDevWorkqueueConfigResource {
  // Device ordinal owning the workqueue configuration.
  int device;
  // Maximum number of concurrent workqueues.
  unsigned int wqConcurrencyLimit;
  // Scope over which workqueues share this configuration.
  hipDevWorkqueueConfigScope sharingScope;
} hipDevWorkqueueConfigResource;

typedef struct hipDevWorkqueueResource {
  // Runtime-owned workqueue representation.
  unsigned char reserved[HIP_RESOURCE_ABI_BYTES];
} hipDevWorkqueueResource;

typedef struct hipDevResource_st {
  // Active member of the resource payload union.
  hipDevResourceType type;
  // Runtime-owned metadata preserving the public ABI layout.
  unsigned char _internal_padding[92];
  union {
    // SM resource payload.
    hipDevSmResource sm;
    // Workqueue configuration payload.
    hipDevWorkqueueConfigResource wqConfig;
    // Workqueue payload.
    hipDevWorkqueueResource wq;
    // Storage reserving the complete resource payload ABI.
    unsigned char _oversize[HIP_RESOURCE_ABI_BYTES];
  };
  // Next resource when an API returns a linked resource sequence.
  struct hipDevResource_st* nextResource;
} hipDevResource;

typedef struct hipDevSmResourceGroupParams_st {
  // Requested SM count, or zero for ordered discovery; updated on success.
  unsigned int smCount;
  // Required coscheduled SM count, or zero for the input resource default.
  unsigned int coscheduledSmCount;
  // Advisory preferred coscheduled SM count, or zero for the required count.
  unsigned int preferredCoscheduledSmCount;
  // Group behavior from hipDevSmResourceGroup_flags.
  unsigned int flags;
  // Reserved storage preserving the public ABI layout.
  unsigned int reserved[12];
} hipDevSmResourceGroupParams;

typedef enum hipArray_Format {
  HIP_AD_FORMAT_UNSIGNED_INT8 = 0x01,
  HIP_AD_FORMAT_UNSIGNED_INT16 = 0x02,
  HIP_AD_FORMAT_UNSIGNED_INT32 = 0x03,
  HIP_AD_FORMAT_SIGNED_INT8 = 0x08,
  HIP_AD_FORMAT_SIGNED_INT16 = 0x09,
  HIP_AD_FORMAT_SIGNED_INT32 = 0x0a,
  HIP_AD_FORMAT_HALF = 0x10,
  HIP_AD_FORMAT_FLOAT = 0x20,
} hipArray_Format;

typedef struct HIP_ARRAY_DESCRIPTOR {
  size_t Width;              // Logical array width in elements.
  size_t Height;             // Logical array height in elements.
  hipArray_Format Format;    // Element format for each channel.
  unsigned int NumChannels;  // Number of packed channels per element.
} HIP_ARRAY_DESCRIPTOR;

typedef struct HIP_ARRAY3D_DESCRIPTOR {
  size_t Width;              // Logical array width in elements.
  size_t Height;             // Logical array height in elements.
  size_t Depth;              // Logical array depth in elements.
  hipArray_Format Format;    // Element format for each channel.
  unsigned int NumChannels;  // Number of packed channels per element.
  unsigned int Flags;        // Creation flags.
} HIP_ARRAY3D_DESCRIPTOR;

// Dimension type.
typedef struct dim3 {
  unsigned int x, y, z;
} dim3;

// Per-device launch description used by multi-device launch APIs.
typedef struct hipLaunchParams_t {
  // Registered host function address.
  void* func;
  // Grid dimensions in blocks.
  dim3 gridDim;
  // Block dimensions in threads.
  dim3 blockDim;
  // Array of pointers to argument values.
  void** args;
  // Dynamic shared memory available to each block, in bytes.
  size_t sharedMem;
  // Explicit stream associated with the target device.
  hipStream_t stream;
} hipLaunchParams;

// Omits synchronization of participating streams before the launch set.
#define hipCooperativeLaunchMultiDeviceNoPreSync 0x01
// Omits synchronization of participating streams after the launch set.
#define hipCooperativeLaunchMultiDeviceNoPostSync 0x02

// Pitched pointer type.
typedef struct hipPitchedPtr {
  void* ptr;
  size_t pitch;
  size_t xsize;
  size_t ysize;
} hipPitchedPtr;

// 3D extent for memory allocation.
typedef struct hipExtent {
  size_t width;   // Width in bytes for memory allocation.
  size_t height;  // Height in elements.
  size_t depth;   // Depth in elements.
} hipExtent;

#define hipArrayDefault 0x00
#define hipArrayLayered 0x01
#define hipArraySurfaceLoadStore 0x02
#define hipArrayCubemap 0x04
#define hipArrayTextureGather 0x08

// Context scheduling flags (matching CUDA).
#define hipDeviceScheduleAuto 0x00
#define hipDeviceScheduleSpin 0x01
#define hipDeviceScheduleYield 0x02
#define hipDeviceScheduleBlockingSync 0x04
#define hipDeviceMapHost 0x08
#define hipDeviceLmemResizeToMax 0x10
#define hipDeviceScheduleMask 0x07  // Mask for scheduling mode bits

// Device memory allocation flags for hipExtMallocWithFlags
#define hipDeviceMallocDefault 0x0
#define hipDeviceMallocFinegrained 0x1
#define hipMallocSignalMemory 0x2
#define hipDeviceMallocUncached 0x3

// Warns C++17 callers when a HIP error result is discarded.
#if defined(__cplusplus) && \
    (__cplusplus >= 201703L || (defined(_MSVC_LANG) && _MSVC_LANG >= 201703L))
#define HRX_HIP_NODISCARD [[nodiscard]]
#else
#define HRX_HIP_NODISCARD
#endif

typedef enum HRX_HIP_NODISCARD hipError_t {
  hipSuccess = 0,
  hipErrorInvalidValue = 1,
  hipErrorOutOfMemory = 2,
  hipErrorNotInitialized = 3,
  hipErrorDeinitialized = 4,
  hipErrorProfilerDisabled = 5,
  hipErrorProfilerNotInitialized = 6,
  hipErrorProfilerAlreadyStarted = 7,
  hipErrorProfilerAlreadyStopped = 8,
  hipErrorInvalidConfiguration = 9,
  hipErrorInvalidPitchValue = 12,
  hipErrorInvalidSymbol = 13,
  hipErrorInvalidDevicePointer = 17,
  hipErrorInvalidMemcpyDirection = 21,
  hipErrorInsufficientDriver = 35,
  hipErrorMissingConfiguration = 52,
  hipErrorPriorLaunchFailure = 53,
  hipErrorInvalidDeviceFunction = 98,
  hipErrorNoDevice = 100,
  hipErrorInvalidDevice = 101,
  hipErrorInvalidImage = 200,
  hipErrorInvalidContext = 201,
  hipErrorContextAlreadyCurrent = 202,
  hipErrorMapFailed = 205,
  hipErrorMapBufferObjectFailed = 205,  // Deprecated
  hipErrorUnmapFailed = 206,
  hipErrorArrayIsMapped = 207,
  hipErrorAlreadyMapped = 208,
  hipErrorNoBinaryForGpu = 209,
  hipErrorAlreadyAcquired = 210,
  hipErrorNotMapped = 211,
  hipErrorNotMappedAsArray = 212,
  hipErrorNotMappedAsPointer = 213,
  hipErrorECCNotCorrectable = 214,
  hipErrorUnsupportedLimit = 215,
  hipErrorContextAlreadyInUse = 216,
  hipErrorPeerAccessUnsupported = 217,
  hipErrorInvalidKernelFile = 218,
  hipErrorInvalidGraphicsContext = 219,
  hipErrorInvalidSource = 300,
  hipErrorFileNotFound = 301,
  hipErrorSharedObjectSymbolNotFound = 302,
  hipErrorSharedObjectInitFailed = 303,
  hipErrorOperatingSystem = 304,
  hipErrorInvalidHandle = 400,
  hipErrorInvalidResourceHandle = 400,  // Deprecated
  hipErrorIllegalState = 401,
  hipErrorNotFound = 500,
  hipErrorNotReady = 600,
  hipErrorIllegalAddress = 700,
  hipErrorLaunchOutOfResources = 701,
  hipErrorLaunchTimeOut = 702,
  hipErrorPeerAccessAlreadyEnabled = 704,
  hipErrorPeerAccessNotEnabled = 705,
  hipErrorSetOnActiveProcess = 708,
  hipErrorContextIsDestroyed = 709,
  hipErrorAssert = 710,
  hipErrorHostMemoryAlreadyRegistered = 712,
  hipErrorHostMemoryNotRegistered = 713,
  hipErrorLaunchFailure = 719,
  hipErrorCooperativeLaunchTooLarge = 720,
  hipErrorNotSupported = 801,
  hipErrorStreamCaptureUnsupported = 900,
  hipErrorStreamCaptureInvalidated = 901,
  hipErrorStreamCaptureMerge = 902,
  hipErrorStreamCaptureUnmatched = 903,
  hipErrorStreamCaptureUnjoined = 904,
  hipErrorStreamCaptureIsolation = 905,
  hipErrorStreamCaptureImplicit = 906,
  hipErrorCapturedEvent = 907,
  hipErrorStreamCaptureWrongThread = 908,
  hipErrorGraphExecUpdateFailure = 910,
  hipErrorInvalidResourceType = 914,
  hipErrorInvalidResourceConfiguration = 915,
  hipErrorStreamDetached = 916,
  hipErrorUnknown = 999,
  hipErrorRuntimeMemory = 1052,
  hipErrorRuntimeOther = 1053,
  hipErrorTbd = 9999  // Placeholder
} hipError_t;

#undef HRX_HIP_NODISCARD

typedef enum hipDeviceAttribute_t {
  hipDeviceAttributeCudaCompatibleBegin = 0,
  hipDeviceAttributeEccEnabled = 0,
  hipDeviceAttributeAccessPolicyMaxWindowSize = 1,
  hipDeviceAttributeAsyncEngineCount = 2,
  hipDeviceAttributeCanMapHostMemory = 3,
  hipDeviceAttributeCanUseHostPointerForRegisteredMem = 4,
  hipDeviceAttributeClockRate = 5,
  hipDeviceAttributeComputeMode = 6,
  hipDeviceAttributeComputePreemptionSupported = 7,
  hipDeviceAttributeConcurrentKernels = 8,
  hipDeviceAttributeConcurrentManagedAccess = 9,
  hipDeviceAttributeCooperativeLaunch = 10,
  hipDeviceAttributeCooperativeMultiDeviceLaunch = 11,
  hipDeviceAttributeDeviceOverlap = 12,
  hipDeviceAttributeDirectManagedMemAccessFromHost = 13,
  hipDeviceAttributeGlobalL1CacheSupported = 14,
  hipDeviceAttributeHostNativeAtomicSupported = 15,
  hipDeviceAttributeIntegrated = 16,
  hipDeviceAttributeIsMultiGpuBoard = 17,
  hipDeviceAttributeKernelExecTimeout = 18,
  hipDeviceAttributeL2CacheSize = 19,
  hipDeviceAttributeLocalL1CacheSupported = 20,
  hipDeviceAttributeLuid = 21,
  hipDeviceAttributeLuidDeviceNodeMask = 22,
  hipDeviceAttributeComputeCapabilityMajor = 23,
  hipDeviceAttributeManagedMemory = 24,
  hipDeviceAttributeMaxBlocksPerMultiProcessor = 25,
  hipDeviceAttributeMaxBlockDimX = 26,
  hipDeviceAttributeMaxBlockDimY = 27,
  hipDeviceAttributeMaxBlockDimZ = 28,
  hipDeviceAttributeMaxGridDimX = 29,
  hipDeviceAttributeMaxGridDimY = 30,
  hipDeviceAttributeMaxGridDimZ = 31,
  hipDeviceAttributeMaxSurface1D = 32,
  hipDeviceAttributeMaxSurface1DLayered = 33,
  hipDeviceAttributeMaxSurface2D = 34,
  hipDeviceAttributeMaxSurface2DLayered = 35,
  hipDeviceAttributeMaxSurface3D = 36,
  hipDeviceAttributeMaxSurfaceCubemap = 37,
  hipDeviceAttributeMaxSurfaceCubemapLayered = 38,
  hipDeviceAttributeMaxTexture1DWidth = 39,
  hipDeviceAttributeMaxTexture1DLayered = 40,
  hipDeviceAttributeMaxTexture1DLinear = 41,
  hipDeviceAttributeMaxTexture1DMipmap = 42,
  hipDeviceAttributeMaxTexture2DWidth = 43,
  hipDeviceAttributeMaxTexture2DHeight = 44,
  hipDeviceAttributeMaxTexture2DGather = 45,
  hipDeviceAttributeMaxTexture2DLayered = 46,
  hipDeviceAttributeMaxTexture2DLinear = 47,
  hipDeviceAttributeMaxTexture2DMipmap = 48,
  hipDeviceAttributeMaxTexture3DWidth = 49,
  hipDeviceAttributeMaxTexture3DHeight = 50,
  hipDeviceAttributeMaxTexture3DDepth = 51,
  hipDeviceAttributeMaxTexture3DAlt = 52,
  hipDeviceAttributeMaxTextureCubemap = 53,
  hipDeviceAttributeMaxTextureCubemapLayered = 54,
  hipDeviceAttributeMaxThreadsDim = 55,
  hipDeviceAttributeMaxThreadsPerBlock = 56,
  hipDeviceAttributeMaxThreadsPerMultiProcessor = 57,
  hipDeviceAttributeMaxPitch = 58,
  hipDeviceAttributeMemoryBusWidth = 59,
  hipDeviceAttributeMemoryClockRate = 60,
  hipDeviceAttributeComputeCapabilityMinor = 61,
  hipDeviceAttributeMultiGpuBoardGroupID = 62,
  hipDeviceAttributeMultiprocessorCount = 63,
  hipDeviceAttributeUnused1 = 64,
  hipDeviceAttributePageableMemoryAccess = 65,
  hipDeviceAttributePageableMemoryAccessUsesHostPageTables = 66,
  hipDeviceAttributePciBusId = 67,
  hipDeviceAttributePciDeviceId = 68,
  hipDeviceAttributePciDomainID = 69,
  hipDeviceAttributePersistingL2CacheMaxSize = 70,
  hipDeviceAttributeMaxRegistersPerBlock = 71,
  hipDeviceAttributeMaxRegistersPerMultiprocessor = 72,
  hipDeviceAttributeReservedSharedMemPerBlock = 73,
  hipDeviceAttributeMaxSharedMemoryPerBlock = 74,
  hipDeviceAttributeSharedMemPerBlockOptin = 75,
  hipDeviceAttributeSharedMemPerMultiprocessor = 76,
  hipDeviceAttributeSingleToDoublePrecisionPerfRatio = 77,
  hipDeviceAttributeStreamPrioritiesSupported = 78,
  hipDeviceAttributeSurfaceAlignment = 79,
  hipDeviceAttributeTccDriver = 80,
  hipDeviceAttributeTextureAlignment = 81,
  hipDeviceAttributeTexturePitchAlignment = 82,
  hipDeviceAttributeTotalConstantMemory = 83,
  hipDeviceAttributeTotalGlobalMem = 84,
  hipDeviceAttributeUnifiedAddressing = 85,
  hipDeviceAttributeUnused2 = 86,
  hipDeviceAttributeWarpSize = 87,
  hipDeviceAttributeMemoryPoolsSupported = 88,
  hipDeviceAttributeVirtualMemoryManagementSupported = 89,
  hipDeviceAttributeHostRegisterSupported = 90,
  hipDeviceAttributeMemoryPoolSupportedHandleTypes = 91,
  hipDeviceAttributeHostNumaId = 92,
  hipDeviceAttributeDmaBufSupported = 93,
  hipDeviceAttributeGPUDirectRDMAWithHipVMMSupported = 94,
  hipDeviceAttributeHandleTypeFabricSupported = 95,
  hipDeviceAttributeCudaCompatibleEnd = 9999,

  // AMD-specific attributes (ROCm 7.x uses decimal 10000 base, not 0x10000)
  hipDeviceAttributeAmdSpecificBegin = 10000,
  hipDeviceAttributeClockInstructionRate = 10000,
  hipDeviceAttributeUnused3 = 10001,
  hipDeviceAttributeMaxSharedMemoryPerMultiprocessor = 10002,
  hipDeviceAttributeUnused4 = 10003,
  hipDeviceAttributeUnused5 = 10004,
  hipDeviceAttributeHdpMemFlushCntl = 10005,
  hipDeviceAttributeHdpRegFlushCntl = 10006,
  hipDeviceAttributeCooperativeMultiDeviceUnmatchedFunc = 10007,
  hipDeviceAttributeCooperativeMultiDeviceUnmatchedGridDim = 10008,
  hipDeviceAttributeCooperativeMultiDeviceUnmatchedBlockDim = 10009,
  hipDeviceAttributeCooperativeMultiDeviceUnmatchedSharedMem = 10010,
  hipDeviceAttributeIsLargeBar = 10011,
  hipDeviceAttributeAsicRevision = 10012,
  hipDeviceAttributeCanUseStreamWaitValue = 10013,
  hipDeviceAttributeImageSupport = 10014,
  hipDeviceAttributePhysicalMultiProcessorCount = 10015,
  hipDeviceAttributeFineGrainSupport = 10016,
  hipDeviceAttributeWallClockRate = 10017,
  hipDeviceAttributeNumberOfXccs = 10018,
  hipDeviceAttributeMaxAvailableVgprsPerThread = 10019,
  hipDeviceAttributePciChipId = 10020,
  hipDeviceAttributeExpertSchedMode = 10021,
  hipDeviceAttributeMaxDynDataPrefetchRegions = 10022,
  hipDeviceAttributeAmdSpecificEnd = 19999
} hipDeviceAttribute_t;

typedef enum hipMemoryType {
  hipMemoryTypeUnregistered = 0,
  hipMemoryTypeHost = 1,
  hipMemoryTypeDevice = 2,
  hipMemoryTypeManaged = 3,
  hipMemoryTypeArray = 10,
  hipMemoryTypeUnified = 11
} hipMemoryType;

typedef struct hip_Memcpy2D {
  size_t srcXInBytes;
  size_t srcY;
  hipMemoryType srcMemoryType;
  const void* srcHost;
  hipDeviceptr_t srcDevice;
  hipArray_t srcArray;
  size_t srcPitch;
  size_t dstXInBytes;
  size_t dstY;
  hipMemoryType dstMemoryType;
  void* dstHost;
  hipDeviceptr_t dstDevice;
  hipArray_t dstArray;
  size_t dstPitch;
  size_t WidthInBytes;
  size_t Height;
} hip_Memcpy2D;

typedef struct HIP_MEMCPY3D {
  size_t srcXInBytes;           // Source column in bytes.
  size_t srcY;                  // Source row.
  size_t srcZ;                  // Source slice.
  size_t srcLOD;                // Source level of detail.
  hipMemoryType srcMemoryType;  // Source address class.
  const void* srcHost;          // Source host address.
  hipDeviceptr_t srcDevice;     // Source device address.
  hipArray_t srcArray;          // Source array handle.
  size_t srcPitch;              // Source row pitch in bytes.
  size_t srcHeight;    // Source rows per slice, or zero for the copy height.
  size_t dstXInBytes;  // Destination column in bytes.
  size_t dstY;         // Destination row.
  size_t dstZ;         // Destination slice.
  size_t dstLOD;       // Destination level of detail.
  hipMemoryType dstMemoryType;  // Destination address class.
  void* dstHost;                // Destination host address.
  hipDeviceptr_t dstDevice;     // Destination device address.
  hipArray_t dstArray;          // Destination array handle.
  size_t dstPitch;              // Destination row pitch in bytes.
  size_t dstHeight;  // Destination rows per slice, or zero for the copy height.
  size_t WidthInBytes;  // Useful bytes per row.
  size_t Height;        // Copied rows per slice.
  size_t Depth;         // Copied slices.
} HIP_MEMCPY3D;

typedef enum hipStreamFlags {
  hipStreamDefault = 0x00,
  hipStreamNonBlocking = 0x01
} hipStreamFlags_t;

#define hipStreamWaitValueGte 0x0
#define hipStreamWaitValueEq 0x1
#define hipStreamWaitValueAnd 0x2
#define hipStreamWaitValueNor 0x3
#define hipStreamWriteValueDefault 0x0
#define hipExtStreamWriteValueIncrement 0x1000
#define hipExtStreamWriteValueDecrement 0x1001

typedef enum hipStreamBatchMemOpType {
  hipStreamMemOpWaitValue32 = 0x1,
  hipStreamMemOpWriteValue32 = 0x2,
  hipStreamMemOpWaitValue64 = 0x4,
  hipStreamMemOpWriteValue64 = 0x5,
  hipStreamMemOpBarrier = 0x6,
  hipStreamMemOpFlushRemoteWrites = 0x3,
} hipStreamBatchMemOpType;

typedef union hipStreamBatchMemOpParams_union {
  // Operation selecting which union member is active.
  hipStreamBatchMemOpType operation;
  struct hipStreamMemOpWaitValueParams_t {
    // Wait operation and value width.
    hipStreamBatchMemOpType operation;
    // Device-visible address to poll.
    hipDeviceptr_t address;
    union {
      // Comparison value for a 32-bit wait.
      uint32_t value;
      // Comparison value for a 64-bit wait.
      uint64_t value64;
    };
    // Wait condition from hipStreamWaitValue*.
    unsigned int flags;
    // Reserved address alias; ignored by this implementation.
    hipDeviceptr_t alias;
  } waitValue;
  struct hipStreamMemOpWriteValueParams_t {
    // Write operation and value width.
    hipStreamBatchMemOpType operation;
    // Device-visible address to update.
    hipDeviceptr_t address;
    union {
      // Value for a 32-bit write.
      uint32_t value;
      // Value for a 64-bit write.
      uint64_t value64;
    };
    // Write behavior from hipStreamWriteValue*.
    unsigned int flags;
    // Reserved address alias; ignored by this implementation.
    hipDeviceptr_t alias;
  } writeValue;
  struct hipStreamMemOpFlushRemoteWritesParams_t {
    // Remote-write flush operation.
    hipStreamBatchMemOpType operation;
    // Reserved operation flags.
    unsigned int flags;
  } flushRemoteWrites;
  struct hipStreamMemOpMemoryBarrierParams_t {
    // Stream memory-barrier operation.
    hipStreamBatchMemOpType operation;
    // Reserved operation flags.
    unsigned int flags;
  } memoryBarrier;
  // Fixed ABI storage for every operation variant.
  uint64_t pad[6];
} hipStreamBatchMemOpParams;

typedef struct hipBatchMemOpNodeParams {
  // Context associated with the graph node.
  hipCtx_t ctx;
  // Number of operations in |paramArray|.
  unsigned int count;
  // Array of stream memory operations.
  hipStreamBatchMemOpParams* paramArray;
  // Reserved node flags.
  unsigned int flags;
} hipBatchMemOpNodeParams;

#define hipStreamPerThread ((hipStream_t)2)
#define hipStreamLegacy ((hipStream_t)1)

// Host register flags.
typedef enum hipHostRegisterFlags {
  hipHostRegisterDefault = 0x00,
  hipHostRegisterPortable = 0x01,
  hipHostRegisterMapped = 0x02,
  hipHostRegisterIoMemory = 0x04,
  hipHostRegisterReadOnly = 0x08
} hipHostRegisterFlags_t;

// AMD platforms assign the bit named hipHostRegisterReadOnly by CUDA to the
// coarse-grained host-registration policy. The device property reports that
// the CUDA read-only interpretation is unavailable.
#define hipExtHostRegisterCoarseGrained 0x08

#define hipHostAllocDefault 0x0
#define hipHostMallocDefault 0x0
#define hipHostAllocPortable 0x1
#define hipHostMallocPortable 0x1
#define hipHostAllocMapped 0x2
#define hipHostMallocMapped 0x2
#define hipHostAllocWriteCombined 0x4
#define hipHostMallocWriteCombined 0x4
#define hipHostMallocUncached 0x10000000u
#define hipHostAllocUncached hipHostMallocUncached
#define hipHostMallocNumaUser 0x20000000u
#define hipHostMallocCoherent 0x40000000u
#define hipHostMallocNonCoherent 0x80000000u

#define hipMemAttachGlobal 0x01
#define hipMemAttachHost 0x02
#define hipMemAttachSingle 0x04

#define hipCpuDeviceId ((int)-1)
#define hipInvalidDeviceId ((int)-2)

typedef enum hipEventFlags {
  hipEventDefault = 0x00,
  hipEventBlockingSync = 0x01,
  hipEventDisableTiming = 0x02,
  hipEventInterprocess = 0x04,
  hipEventReleaseToDevice = 0x40000000,
  hipEventReleaseToSystem = 0x80000000
} hipEventFlags_t;

#define hipEventRecordDefault 0x00
#define hipEventRecordExternal 0x01
#define hipEventWaitExternal 0x01
#define hipEventDisableSystemFence 0x20000000u

typedef enum hipDeviceP2PAttr {
  hipDevP2PAttrPerformanceRank = 0,
  hipDevP2PAttrAccessSupported = 1,
  hipDevP2PAttrNativeAtomicSupported = 2,
  hipDevP2PAttrHipArrayAccessSupported = 3
} hipDeviceP2PAttr;

typedef enum hipFuncAttribute {
  hipFuncAttributeMaxThreadsPerBlock = 0,
  hipFuncAttributeSharedSizeBytes = 1,
  hipFuncAttributeConstSizeBytes = 2,
  hipFuncAttributeLocalSizeBytes = 3,
  hipFuncAttributeNumRegs = 4,
  hipFuncAttributePtxVersion = 5,
  hipFuncAttributeBinaryVersion = 6,
  hipFuncAttributeCacheModeCA = 7,
  hipFuncAttributeMaxDynamicSharedSizeBytes = 8,
  hipFuncAttributePreferredSharedMemoryCarveout = 9,
  hipFuncAttributeMax
} hipFuncAttribute_t;

typedef int hipFunction_attribute;

typedef enum hipLimit_t {
  hipLimitStackSize = 0x00,
  hipLimitPrintfFifoSize = 0x01,
  hipLimitMallocHeapSize = 0x02,
  hipLimitDevRuntimeSyncDepth = 0x03,
  hipLimitDevRuntimePendingLaunchCount = 0x04,
  hipLimitMaxL2FetchGranularity = 0x05,
  hipLimitPersistingL2CacheSize = 0x06,
  hipLimitRange
} hipLimit_t;

typedef enum hipFuncCache {
  hipFuncCachePreferNone = 0,
  hipFuncCachePreferShared = 1,
  hipFuncCachePreferL1 = 2,
  hipFuncCachePreferEqual = 3
} hipFuncCache_t;

typedef enum hipSharedMemConfig {
  hipSharedMemBankSizeDefault = 0,
  hipSharedMemBankSizeFourByte = 1,
  hipSharedMemBankSizeEightByte = 2
} hipSharedMemConfig;

typedef struct hipFuncAttributes {
  // AMD compatibility architecture version: major * 10 + minor.
  int binaryVersion;
  // CUDA cache-all compilation mode; always zero on AMD.
  int cacheModeCA;
  // Constant-memory usage, or SIZE_MAX when unavailable on AMDHSA.
  size_t constSizeBytes;
  // Fixed private storage required per invocation, in bytes.
  size_t localSizeBytes;
  // Current dynamic shared-memory limit per block, in bytes.
  int maxDynamicSharedSizeBytes;
  // Maximum supported invocation count per block.
  int maxThreadsPerBlock;
  // Number of 32-bit vector registers required per invocation.
  int numRegs;
  // Preferred shared-memory percentage, or -1 for the device default.
  int preferredShmemCarveout;
  // AMD compatibility architecture version: major * 10 + minor.
  int ptxVersion;
  // Fixed shared storage required per block, in bytes.
  size_t sharedSizeBytes;
} hipFuncAttributes;

typedef enum hipMemcpyKind {
  hipMemcpyHostToHost = 0,
  hipMemcpyHostToDevice = 1,
  hipMemcpyDeviceToHost = 2,
  hipMemcpyDeviceToDevice = 3,
  hipMemcpyDefault = 4,
  hipMemcpyDeviceToDeviceNoCU = 1024
} hipMemcpyKind;

typedef struct hipIpcEventHandle_st {
  char reserved[64];
} hipIpcEventHandle_t;

typedef struct hipIpcMemHandle_st {
  char reserved[64];
} hipIpcMemHandle_t;

typedef struct hipUUID_st {
  unsigned char bytes[16];
} hipUUID;

typedef struct {
  // 32-bit integer atomics for global memory.
  unsigned hasGlobalInt32Atomics : 1;
  // 32-bit float atomic exch for global memory.
  unsigned hasGlobalFloatAtomicExch : 1;
  // 32-bit integer atomics for shared memory.
  unsigned hasSharedInt32Atomics : 1;
  // 32-bit float atomic exch for shared memory.
  unsigned hasSharedFloatAtomicExch : 1;
  // 32-bit float atomic add in global and shared memory.
  unsigned hasFloatAtomicAdd : 1;

  // 64-bit integer atomics for global memory.
  unsigned hasGlobalInt64Atomics : 1;
  // 64-bit integer atomics for shared memory.
  unsigned hasSharedInt64Atomics : 1;

  // Double-precision floating point.
  unsigned hasDoubles : 1;

  // Warp vote instructions (__any, __all).
  unsigned hasWarpVote : 1;
  // Warp ballot instructions (__ballot).
  unsigned hasWarpBallot : 1;
  // Warp shuffle operations. (__shfl_*).
  unsigned hasWarpShuffle : 1;
  // Funnel two words into one with shift&mask caps.
  unsigned hasFunnelShift : 1;

  // __threadfence_system.
  unsigned hasThreadFenceSystem : 1;
  // __syncthreads_count, syncthreads_and, syncthreads_or.
  unsigned hasSyncThreadsExt : 1;

  // Surface functions.
  unsigned hasSurfaceFuncs : 1;
  // Grid and group dims are 3D (rather than 2D).
  unsigned has3dGrid : 1;
  // Dynamic parallelism.
  unsigned hasDynamicParallelism : 1;
} hipDeviceArch_t;

// Device properties used by the original public ABI entry points.
typedef struct hipDeviceProp_tR0000 {
  // Device name.
  char name[256];
  // Global memory size in bytes.
  size_t totalGlobalMem;
  // Workgroup-local memory size in bytes.
  size_t sharedMemPerBlock;
  // Registers available per workgroup.
  int regsPerBlock;
  // Hardware wavefront size.
  int warpSize;
  // Maximum invocations per workgroup.
  int maxThreadsPerBlock;
  // Maximum workgroup dimensions.
  int maxThreadsDim[3];
  // Maximum grid dimensions.
  int maxGridSize[3];
  // Maximum core clock rate in kHz.
  int clockRate;
  // Maximum memory clock rate in kHz.
  int memoryClockRate;
  // Global memory bus width in bits.
  int memoryBusWidth;
  // Constant memory size in bytes.
  size_t totalConstMem;
  // Major compute capability.
  int major;
  // Minor compute capability.
  int minor;
  // Number of execution units.
  int multiProcessorCount;
  // L2 cache size in bytes.
  int l2CacheSize;
  // Maximum resident invocations per execution unit.
  int maxThreadsPerMultiProcessor;
  // Device compute mode.
  int computeMode;
  // Device clock-instruction rate in kHz.
  int clockInstructionRate;
  // Architectural feature flags.
  hipDeviceArch_t arch;
  // Whether concurrent kernel execution is supported.
  int concurrentKernels;
  // PCI domain identifier.
  int pciDomainID;
  // PCI bus identifier.
  int pciBusID;
  // PCI device identifier.
  int pciDeviceID;
  // Maximum shared memory per execution unit in bytes.
  size_t maxSharedMemoryPerMultiProcessor;
  // Whether this device belongs to a multi-GPU board.
  int isMultiGpuBoard;
  // Whether host memory can be mapped.
  int canMapHostMemory;
  // Deprecated numeric architecture identifier.
  int gcnArch;
  // Architecture target identifier.
  char gcnArchName[256];
  // Whether the device shares memory with the host.
  int integrated;
  // Whether cooperative launch is supported.
  int cooperativeLaunch;
  // Whether multi-device cooperative launch is supported.
  int cooperativeMultiDeviceLaunch;
  // Maximum linear one-dimensional texture size.
  int maxTexture1DLinear;
  // Maximum one-dimensional texture size.
  int maxTexture1D;
  // Maximum two-dimensional texture dimensions.
  int maxTexture2D[2];
  // Maximum three-dimensional texture dimensions.
  int maxTexture3D[3];
  // HDP memory-flush register address, when available.
  unsigned int* hdpMemFlushCntl;
  // HDP register-flush address, when available.
  unsigned int* hdpRegFlushCntl;
  // Maximum memory-copy pitch in bytes.
  size_t memPitch;
  // Texture base-address alignment in bytes.
  size_t textureAlignment;
  // Texture pitch alignment in bytes.
  size_t texturePitchAlignment;
  // Whether kernels have an execution timeout.
  int kernelExecTimeoutEnabled;
  // Whether error-correcting memory is enabled.
  int ECCEnabled;
  // Whether the device uses a compute-only driver mode.
  int tccDriver;
  // Whether cooperative devices may use different functions.
  int cooperativeMultiDeviceUnmatchedFunc;
  // Whether cooperative devices may use different grid dimensions.
  int cooperativeMultiDeviceUnmatchedGridDim;
  // Whether cooperative devices may use different block dimensions.
  int cooperativeMultiDeviceUnmatchedBlockDim;
  // Whether cooperative devices may use different shared-memory sizes.
  int cooperativeMultiDeviceUnmatchedSharedMem;
  // Whether the entire device allocation is host-addressable.
  int isLargeBar;
  // Hardware revision identifier.
  int asicRevision;
  // Whether managed allocation is supported.
  int managedMemory;
  // Whether the host can directly access managed allocations.
  int directManagedMemAccessFromHost;
  // Whether managed memory supports concurrent host and device access.
  int concurrentManagedAccess;
  // Whether pageable host memory is directly accessible.
  int pageableMemoryAccess;
  // Whether pageable access uses host page tables.
  int pageableMemoryAccessUsesHostPageTables;
} hipDeviceProp_tR0000;

typedef struct hipDeviceProp_t {
  // Device name.
  char name[256];
  // UUID of a device.
  hipUUID uuid;
  // 8-byte unique identifier. Only valid on windows.
  char luid[8];
  // LUID node mask
  unsigned int luidDeviceNodeMask;
  // Size of global memory region (in bytes).
  size_t totalGlobalMem;
  // Size of shared memory region (in bytes).
  size_t sharedMemPerBlock;
  // Registers per block.
  int regsPerBlock;
  // Warp size.
  int warpSize;
  // Maximum pitch in bytes allowed by memory copies pitched memory.
  size_t memPitch;
  // Max work items per work group or workgroup max size.
  int maxThreadsPerBlock;
  // Max number of threads in each dimension (XYZ) of a block.
  int maxThreadsDim[3];
  // Max grid dimensions (XYZ).
  int maxGridSize[3];
  // Max clock frequency of the multiProcessors in khz.
  int clockRate;
  // Size of shared memory region (in bytes).
  size_t totalConstMem;
  // Major compute capability. On HCC, this is an approximation and features
  // may differ from CUDA CC. See the arch feature flags for portable ways to
  // query feature caps.
  int major;
  // Minor compute capability. On HCC, this is an approximation and features
  // may differ from CUDA CC. See the arch feature flags for portable ways to
  // query feature caps.
  int minor;
  // Alignment requirement for textures.
  size_t textureAlignment;
  // Pitch alignment requirement for texture references bound to.
  size_t texturePitchAlignment;
  // Deprecated. Use asyncEngineCount instead.
  int deviceOverlap;
  // Number of multi-processors (compute units).
  int multiProcessorCount;
  // Run time limit for kernels executed on the device.
  int kernelExecTimeoutEnabled;
  // APU vs dGPU.
  int integrated;
  // Check whether HIP can map host memory.
  int canMapHostMemory;
  // Compute mode.
  int computeMode;
  // Maximum number of elements in 1D images.
  int maxTexture1D;
  // Maximum 1D mipmap texture size.
  int maxTexture1DMipmap;
  // Maximum size for 1D textures bound to linear memory.
  int maxTexture1DLinear;
  // Maximum dimensions (width, height) of 2D images, in image elements.
  int maxTexture2D[2];
  // Maximum number of elements in 2D array mipmap of images.
  int maxTexture2DMipmap[2];
  // Maximum 2D tex dimensions if tex are bound to pitched memory.
  int maxTexture2DLinear[3];
  // Maximum 2D tex dimensions if gather has to be performed.
  int maxTexture2DGather[2];
  // Maximum dimensions (width, height, depth) of 3D images, in image
  // elements.
  int maxTexture3D[3];
  // Maximum alternate 3D texture dims.
  int maxTexture3DAlt[3];
  // Maximum cubemap texture dims.
  int maxTextureCubemap;
  // Maximum number of elements in 1D array images.
  int maxTexture1DLayered[2];
  // Maximum number of elements in 2D array images.
  int maxTexture2DLayered[3];
  // Maximum cubemaps layered texture dims.
  int maxTextureCubemapLayered[2];
  // Maximum 1D surface size.
  int maxSurface1D;
  // Maximum 2D surface size.
  int maxSurface2D[2];
  // Maximum 3D surface size.
  int maxSurface3D[3];
  // Maximum 1D layered surface size.
  int maxSurface1DLayered[2];
  // Maximum 2D layared surface size.
  int maxSurface2DLayered[3];
  // Maximum cubemap surface size.
  int maxSurfaceCubemap;
  // Maximum cubemap layered surface size.
  int maxSurfaceCubemapLayered[2];
  // Alignment requirement for surface.
  size_t surfaceAlignment;
  // Device can possibly execute multiple kernels concurrently.
  int concurrentKernels;
  // Device has ECC support enabled.
  int ECCEnabled;
  // PCI Bus ID.
  int pciBusID;
  // PCI Device ID.
  int pciDeviceID;
  // PCI Domain ID.
  int pciDomainID;
  // 1:If device is Tesla device using TCC driver, else 0.
  int tccDriver;
  // Number of async engines.
  int asyncEngineCount;
  // Does device and host share unified address space.
  int unifiedAddressing;
  // Max global memory clock frequency in khz.
  int memoryClockRate;
  // Global memory bus width in bits.
  int memoryBusWidth;
  // L2 cache size.
  int l2CacheSize;
  // Device's max L2 persisting lines in bytes.
  int persistingL2CacheMaxSize;
  // Maximum resident threads per multi-processor.
  int maxThreadsPerMultiProcessor;
  // Device supports stream priority.
  int streamPrioritiesSupported;
  // Indicates globals are cached in L1.
  int globalL1CacheSupported;
  // Locals are cached in L1.
  int localL1CacheSupported;
  // Amount of shared memory available per multiprocessor.
  size_t sharedMemPerMultiprocessor;
  // registers available per multiprocessor.
  int regsPerMultiprocessor;
  // Device supports allocating managed memory on this system.
  int managedMemory;
  // 1 if device is on a multi-GPU board, 0 if not.
  int isMultiGpuBoard;
  // Unique identifier for a group of devices on same multiboard GPU.
  int multiGpuBoardGroupID;
  // Link between host and device supports native atomics.
  int hostNativeAtomicSupported;
  // Deprecated. CUDA only.
  int singleToDoublePrecisionPerfRatio;
  // Device supports coherently accessing pageable memory without calling
  // hipHostRegister on it.
  int pageableMemoryAccess;
  // Device can coherently access managed memory concurrently with the CPU.
  int concurrentManagedAccess;
  // Is compute preemption supported on the device.
  int computePreemptionSupported;
  // Device can access host registered memory with same address as the host.
  int canUseHostPointerForRegisteredMem;
  // HIP device supports cooperative launch.
  int cooperativeLaunch;
  // HIP device supports cooperative launch on multiple devices.
  int cooperativeMultiDeviceLaunch;
  // Per device m ax shared mem per block usable by special opt in.
  size_t sharedMemPerBlockOptin;
  // Device accesses pageable memory via the host's page tables.
  int pageableMemoryAccessUsesHostPageTables;
  // Host can directly access managed memory on the device without migration.
  int directManagedMemAccessFromHost;
  // Max number of blocks on CU.
  int maxBlocksPerMultiProcessor;
  // Max value of access policy window.
  int accessPolicyMaxWindowSize;
  // Shared memory reserved by driver per block.
  size_t reservedSharedMemPerBlock;
  // Device supports hipHostRegister.
  int hostRegisterSupported;
  // Indicates if device supports sparse hip arrays.
  int sparseHipArraySupported;
  // Device supports using the hipHostRegisterReadOnly flag with
  // hipHostRegister.
  int hostRegisterReadOnlySupported;
  // Indicates external timeline semaphore support.
  int timelineSemaphoreInteropSupported;
  // Indicates if device supports hipMallocAsync and hipMemPool APIs.
  int memoryPoolsSupported;
  // Indicates device support of RDMA APIs.
  int gpuDirectRDMASupported;
  // Bitmask to be interpreted according to
  // hipFlushGPUDirectRDMAWritesOptions.
  unsigned int gpuDirectRDMAFlushWritesOptions;
  // value of hipGPUDirectRDMAWritesOrdering.
  int gpuDirectRDMAWritesOrdering;
  // Bitmask of handle types support with mempool based IPC
  unsigned int memoryPoolSupportedHandleTypes;
  // Device supports deferred mapping HIP arrays and HIP mipmapped arrays.
  int deferredMappingHipArraySupported;
  // Device supports IPC events.
  int ipcEventSupported;
  // Device supports cluster launch.
  int clusterLaunch;
  // Indicates device supports unified function pointers.
  int unifiedFunctionPointers;
  // CUDA Reserved.
  int reserved[63];

  // Reserved for adding new entries for HIP/CUDA.
  int hipReserved[32];

  /* HIP Only struct members */

  // AMD GCN Arch Name. HIP Only.
  char gcnArchName[256];
  // Maximum Shared Memory Per CU. HIP Only.
  size_t maxSharedMemoryPerMultiProcessor;
  // Frequency in khz of the timer used by the device-side "clock*"
  // instructions. New for HIP.
  int clockInstructionRate;
  // Architectural feature flags.  New for HIP.
  hipDeviceArch_t arch;
  // Address of HDP_MEM_COHERENCY_FLUSH_CNTL register.
  unsigned int* hdpMemFlushCntl;
  // Address of HDP_REG_COHERENCY_FLUSH_CNTL register.
  unsigned int* hdpRegFlushCntl;
  // HIP device supports cooperative launch on multiple devices with unmatched
  // functions.
  int cooperativeMultiDeviceUnmatchedFunc;
  // HIP device supports cooperative launch on multiple devices with unmatched
  // grid dimensions.
  int cooperativeMultiDeviceUnmatchedGridDim;
  // HIP device supports cooperative launch on multiple devices with unmatched
  // block dimensions.
  int cooperativeMultiDeviceUnmatchedBlockDim;
  // HIP device supports cooperative launch on multiple devices with unmatched
  // shared memories.
  int cooperativeMultiDeviceUnmatchedSharedMem;
  // 1: if it is a large PCI bar device, else 0.
  int isLargeBar;
  // Revision of the GPU in this device.
  int asicRevision;
} hipDeviceProp_t;

// Current source ABI names resolve to the R0600 entry points. The unsuffixed
// DSO symbols remain the original R0000 ABI for binaries built against older
// headers.
typedef hipDeviceProp_t hipDeviceProp_tR0600;
#define hipGetDeviceProperties hipGetDevicePropertiesR0600
#define hipChooseDevice hipChooseDeviceR0600

typedef enum hipJitOption {
  hipJitOptionMaxRegisters = 0,
  hipJitOptionThreadsPerBlock = 1,
  hipJitOptionWallTime = 2,
  hipJitOptionInfoLogBuffer = 3,
  hipJitOptionInfoLogBufferSizeBytes = 4,
  hipJitOptionErrorLogBuffer = 5,
  hipJitOptionErrorLogBufferSizeBytes = 6,
  hipJitOptionOptimizationLevel = 7,
  hipJitOptionTargetFromContext = 8,
  hipJitOptionTarget = 9,
  hipJitOptionFallbackStrategy = 10,
  hipJitOptionGenerateDebugInfo = 11,
  hipJitOptionLogVerbose = 12,
  hipJitOptionGenerateLineInfo = 13,
  hipJitOptionCacheMode = 14,
  hipJitOptionSm3xOpt = 15,
  hipJitOptionFastCompile = 16,
  hipJitOptionGlobalSymbolNames = 17,
  hipJitOptionGlobalSymbolAddresses = 18,
  hipJitOptionGlobalSymbolCount = 19,
  hipJitOptionLto = 20,
  hipJitOptionFtz = 21,
  hipJitOptionPrecDiv = 22,
  hipJitOptionPrecSqrt = 23,
  hipJitOptionFma = 24,
  hipJitOptionPositionIndependentCode = 25,
  hipJitOptionMinCTAPerSM = 26,
  hipJitOptionMaxThreadsPerBlock = 27,
  hipJitOptionOverrideDirectiveValues = 28,
  hipJitOptionNumOptions = 29,
  hipJitOptionIRtoISAOptExt = 10000,
  hipJitOptionIRtoISAOptCountExt = 10001,
} hipJitOption;

typedef enum hipJitInputType {
  hipJitInputCubin = 0,
  hipJitInputPtx = 1,
  hipJitInputFatBinary = 2,
  hipJitInputObject = 3,
  hipJitInputLibrary = 4,
  hipJitInputNvvm = 5,
  hipJitNumLegacyInputTypes = 6,
  hipJitInputLLVMBitcode = 100,
  hipJitInputLLVMBundledBitcode = 101,
  hipJitInputLLVMArchivesOfBundledBitcode = 102,
  hipJitInputSpirv = 103,
  hipJitNumInputTypes = 10,
} hipJitInputType;

typedef enum hipLibraryOption_e {
  hipLibraryHostUniversalFunctionAndDataTable = 0,
  hipLibraryBinaryIsPreserved = 1,
} hipLibraryOption;

typedef void (*hipHostFn_t)(void* userData);
typedef void (*hipStreamCallback_t)(hipStream_t stream, hipError_t status,
                                    void* user_data);

typedef size_t (*hipOccupancyB2DSize)(int blockSize);

#define hipOccupancyDefault 0x00
#define hipOccupancyDisableCachingOverride 0x01

// Graph types.
typedef struct hipGraph_st* hipGraph_t;
typedef struct hipGraphExec_st* hipGraphExec_t;
typedef struct hipGraphNode_st* hipGraphNode_t;
typedef struct hipUserObject* hipUserObject_t;

// User object creation flags.
typedef enum hipUserObjectFlags {
  hipUserObjectNoDestructorSync = 0x1
} hipUserObjectFlags;

// User object retain flags.
typedef enum hipUserObjectRetainFlags {
  hipGraphUserObjectMove = 0x1
} hipUserObjectRetainFlags;

// Memory advice enum.
typedef enum hipMemAdvise_enum {
  hipMemAdviseSetReadMostly = 1,
  hipMemAdviseUnsetReadMostly = 2,
  hipMemAdviseSetPreferredLocation = 3,
  hipMemAdviseUnsetPreferredLocation = 4,
  hipMemAdviseSetAccessedBy = 5,
  hipMemAdviseUnsetAccessedBy = 6,
  hipMemAdviseSetCoarseGrain = 100,
  hipMemAdviseUnsetCoarseGrain = 101,
} hipMemAdvise_t;
typedef hipMemAdvise_t hipMemoryAdvise;

// Pointer attribute enum.
typedef enum hipPointer_attribute {
  HIP_POINTER_ATTRIBUTE_CONTEXT = 1,
  HIP_POINTER_ATTRIBUTE_MEMORY_TYPE = 2,
  HIP_POINTER_ATTRIBUTE_DEVICE_POINTER = 3,
  HIP_POINTER_ATTRIBUTE_HOST_POINTER = 4,
  HIP_POINTER_ATTRIBUTE_P2P_TOKENS = 5,
  HIP_POINTER_ATTRIBUTE_SYNC_MEMOPS = 6,
  HIP_POINTER_ATTRIBUTE_BUFFER_ID = 7,
  HIP_POINTER_ATTRIBUTE_IS_MANAGED = 8,
  HIP_POINTER_ATTRIBUTE_DEVICE_ORDINAL = 9,
  HIP_POINTER_ATTRIBUTE_IS_LEGACY_HIP_IPC_CAPABLE = 10,
  HIP_POINTER_ATTRIBUTE_RANGE_START_ADDR = 11,
  HIP_POINTER_ATTRIBUTE_RANGE_SIZE = 12,
  HIP_POINTER_ATTRIBUTE_MAPPED = 13,
  HIP_POINTER_ATTRIBUTE_ALLOWED_HANDLE_TYPES = 14,
  HIP_POINTER_ATTRIBUTE_IS_GPU_DIRECT_RDMA_CAPABLE = 15,
  HIP_POINTER_ATTRIBUTE_ACCESS_FLAGS = 16,
  HIP_POINTER_ATTRIBUTE_MEMPOOL_HANDLE = 17,
} hipPointer_attribute_t;

// Pointer attributes structure (runtime API).
typedef struct hipPointerAttribute_t {
  hipMemoryType type;
  int device;
  void* devicePointer;
  void* hostPointer;
  int isManaged;
  unsigned int allocationFlags;
} hipPointerAttribute_t;

// Memory range attribute enum.
typedef enum hipMemRangeAttribute {
  hipMemRangeAttributeReadMostly = 1,
  hipMemRangeAttributePreferredLocation = 2,
  hipMemRangeAttributeAccessedBy = 3,
  hipMemRangeAttributeLastPrefetchLocation = 4,
  hipMemRangeAttributeCoherencyMode = 100,
} hipMemRangeAttribute;

typedef enum hipMemRangeCoherencyMode {
  hipMemRangeCoherencyModeFineGrain = 0,
  hipMemRangeCoherencyModeCoarseGrain = 1,
  hipMemRangeCoherencyModeIndeterminate = 2,
} hipMemRangeCoherencyMode;

// Stream capture mode.
typedef enum hipStreamCaptureMode {
  hipStreamCaptureModeGlobal = 0,
  hipStreamCaptureModeThreadLocal = 1,
  hipStreamCaptureModeRelaxed = 2,
} hipStreamCaptureMode;

// Stream capture status.
typedef enum hipStreamCaptureStatus {
  hipStreamCaptureStatusNone = 0,
  hipStreamCaptureStatusActive = 1,
  hipStreamCaptureStatusInvalidated = 2,
} hipStreamCaptureStatus;

// Graph node type.
typedef enum hipGraphNodeType {
  hipGraphNodeTypeKernel = 0,
  hipGraphNodeTypeMemcpy = 1,
  hipGraphNodeTypeMemset = 2,
  hipGraphNodeTypeHost = 3,
  hipGraphNodeTypeGraph = 4,
  hipGraphNodeTypeEmpty = 5,
  hipGraphNodeTypeWaitEvent = 6,
  hipGraphNodeTypeEventRecord = 7,
  hipGraphNodeTypeExtSemasSignal = 8,
  hipGraphNodeTypeExtSemasWait = 9,
  hipGraphNodeTypeMemAlloc = 10,
  hipGraphNodeTypeMemFree = 11,
  hipGraphNodeTypeMemcpyFromSymbol = 12,
  hipGraphNodeTypeMemcpyToSymbol = 13,
  hipGraphNodeTypeBatchMemOp = 14,
  hipGraphNodeTypeCount,
} hipGraphNodeType;

// Graph instantiate flags.
typedef enum hipGraphInstantiate_flags {
  hipGraphInstantiateFlagAutoFreeOnLaunch = 1,
  hipGraphInstantiateFlagUpload = 2,
  hipGraphInstantiateFlagDeviceLaunch = 4,
  hipGraphInstantiateFlagUseNodePriority = 8,
} hipGraphInstantiate_flags;

typedef enum hipGraphMemAttributeType {
  hipGraphMemAttrUsedMemCurrent = 0,
  hipGraphMemAttrUsedMemHigh = 1,
  hipGraphMemAttrReservedMemCurrent = 2,
  hipGraphMemAttrReservedMemHigh = 3,
} hipGraphMemAttributeType;

typedef enum hipMemAllocationHandleType {
  hipMemHandleTypeNone = 0,
  hipMemHandleTypePosixFileDescriptor = 1,
  hipMemHandleTypeWin32 = 2,
  hipMemHandleTypeWin32Kmt = 4,
} hipMemAllocationHandleType;

typedef enum hipMemAllocationType {
  hipMemAllocationTypeInvalid = 0,
  hipMemAllocationTypePinned = 1,
  hipMemAllocationTypeManaged = 2,
  hipMemAllocationTypeUncached = 0x40000000,
  hipMemAllocationTypeMax = 0x7FFFFFFF
} hipMemAllocationType;

typedef enum hipMemLocationType {
  hipMemLocationTypeInvalid = 0,
  hipMemLocationTypeNone = 0,
  hipMemLocationTypeDevice = 1,
  hipMemLocationTypeHost = 2,
  hipMemLocationTypeHostNuma = 3,
  hipMemLocationTypeHostNumaCurrent = 4,
} hipMemLocationType;

typedef struct hipMemLocation {
  hipMemLocationType type;
  int id;
} hipMemLocation;

typedef enum hipMemcpyFlags {
  hipMemcpyFlagDefault = 0x0,
  hipMemcpyFlagPreferOverlapWithCompute = 0x1,
  hipMemcpyFlagExtPreferCE = 0x100,
  hipMemcpyFlagExtOpSwap = 0x200,
  hipMemcpyFlagExtOpIndirectSrc = 0x400,
  hipMemcpyFlagExtOpIndirectDst = 0x800,
  // The following preferences apply only to hipExtMemcpyBatchAsync.
  hipMemcpyFlagExtPreferComputeEngine = 0x1000,
  hipMemcpyFlagExtPreferLinear = 0x2000,
  hipMemcpyFlagExtPreferBroadcast = 0x4000,
} hipMemcpyFlags;

typedef enum hipMemcpySrcAccessOrder {
  hipMemcpySrcAccessOrderInvalid = 0x0,
  // Read only after earlier stream operations complete.
  hipMemcpySrcAccessOrderStream = 0x1,
  // All source reads finish before this API call returns.
  hipMemcpySrcAccessOrderDuringApiCall = 0x2,
  // The source is ready now and remains readable through completion.
  hipMemcpySrcAccessOrderAny = 0x3,
  hipMemcpySrcAccessOrderMax = 0x7fffffff,
} hipMemcpySrcAccessOrder;

typedef struct hipMemcpyAttributes {
  // Required source lifetime and ordering.
  hipMemcpySrcAccessOrder srcAccessOrder;
  // Advisory source locality.
  hipMemLocation srcLocHint;
  // Advisory target locality.
  hipMemLocation dstLocHint;
  // Operation and placement flags from hipMemcpyFlags.
  unsigned int flags;
} hipMemcpyAttributes;

typedef struct hipExtMemcpyAttributes {
  // Required source lifetime and ordering.
  hipMemcpySrcAccessOrder srcAccessOrder;
  // Advisory source locality.
  hipMemLocation srcLocHint;
  // Advisory target locality.
  hipMemLocation dstLocHint;
  // Operation and placement flags from hipMemcpyFlags.
  unsigned int flags;
  // Reserved for extensions. Must be zero.
  uint32_t reserved[8];
} hipExtMemcpyAttributes;

// The beta batch ABI reserves these two arguments. Both must be NULL.
typedef struct hipExtMemcpyWait hipExtMemcpyWait;
typedef struct hipExtMemcpySignal hipExtMemcpySignal;

typedef enum hipMemcpy3DOperandType {
  hipMemcpyOperandTypePointer = 0x1,
  hipMemcpyOperandTypeArray = 0x2,
  hipMemcpyOperandTypeMax = 0x7fffffff,
} hipMemcpy3DOperandType;

typedef struct hipOffset3D {
  // Horizontal offset in elements.
  size_t x;
  // Row within the layer.
  size_t y;
  // Layer within the array.
  size_t z;
} hipOffset3D;

typedef struct hipMemcpy3DOperand {
  // Selects the active member of op.
  hipMemcpy3DOperandType type;
  // Pointer layout or array origin.
  union {
    struct {
      // Address of the first element.
      void* ptr;
      // Elements between rows. Zero uses the copy width.
      size_t rowLength;
      // Rows between layers. Zero uses the copy height.
      size_t layerHeight;
      // Advisory pointer locality.
      hipMemLocation locHint;
    } ptr;
    struct {
      // Array defining the element size of both operands.
      hipArray_t array;
      // Origin in array elements.
      hipOffset3D offset;
    } array;
  } op;
} hipMemcpy3DOperand;

typedef struct hipMemcpy3DBatchOp {
  // Source of the rectangular region.
  hipMemcpy3DOperand src;
  // Destination of the rectangular region.
  hipMemcpy3DOperand dst;
  // Size in elements, or bytes along X when both operands are pointers.
  hipExtent extent;
  // Required source lifetime and ordering.
  hipMemcpySrcAccessOrder srcAccessOrder;
  // Per-operation placement flags from hipMemcpyFlags.
  unsigned int flags;
} hipMemcpy3DBatchOp;

typedef struct hipMemPoolProps {
  hipMemAllocationType allocType;
  hipMemAllocationHandleType handleTypes;
  hipMemLocation location;
  void* win32SecurityAttributes;
  size_t maxSize;
  unsigned char reserved[56];
} hipMemPoolProps;

typedef enum hipMemAccessFlags {
  hipMemAccessFlagsProtNone = 0,
  hipMemAccessFlagsProtRead = 1,
  hipMemAccessFlagsProtReadWrite = 3,
} hipMemAccessFlags;

typedef struct hipMemAccessDesc {
  hipMemLocation location;
  hipMemAccessFlags flags;
} hipMemAccessDesc;

typedef enum hipGraphInstantiateResult {
  hipGraphInstantiateSuccess = 0,
  hipGraphInstantiateError = 1,
  hipGraphInstantiateInvalidStructure = 2,
  hipGraphInstantiateNodeOperationNotSupported = 3,
  hipGraphInstantiateMultipleDevicesNotSupported = 4,
} hipGraphInstantiateResult;

typedef enum hipGraphExecUpdateResult {
  hipGraphExecUpdateSuccess = 0x0,
  hipGraphExecUpdateError = 0x1,
  hipGraphExecUpdateErrorTopologyChanged = 0x2,
  hipGraphExecUpdateErrorNodeTypeChanged = 0x3,
  hipGraphExecUpdateErrorFunctionChanged = 0x4,
  hipGraphExecUpdateErrorParametersChanged = 0x5,
  hipGraphExecUpdateErrorNotSupported = 0x6,
  hipGraphExecUpdateErrorUnsupportedFunctionChange = 0x7,
} hipGraphExecUpdateResult;

typedef struct hipGraphInstantiateParams {
  hipGraphNode_t errNode_out;
  unsigned long long flags;
  hipGraphInstantiateResult result_out;
  hipStream_t uploadStream;
} hipGraphInstantiateParams;

typedef enum hipStreamUpdateCaptureDependenciesFlags {
  hipStreamAddCaptureDependencies = 0,
  hipStreamSetCaptureDependencies = 1,
} hipStreamUpdateCaptureDependenciesFlags;

/** AnyOrderLaunch of kernels.*/
#define hipExtAnyOrderLaunch 0x01

//===----------------------------------------------------------------------===//
// Graph node parameter structures
//===----------------------------------------------------------------------===//

// Kernel launch parameter markers (must match real HIP API values).
// NOTE: These were previously 0x00, 0x01, 0x02 which is WRONG.
// The real HIP API uses 0x01, 0x02, 0x03. The mismatch caused the
// extra[] array parsing loop to read past the terminator when hipBLASLt
// (compiled against real HIP) passed extra arrays with END=0x03.
#define HIP_LAUNCH_PARAM_BUFFER_POINTER ((void*)0x01)
#define HIP_LAUNCH_PARAM_BUFFER_SIZE ((void*)0x02)
#define HIP_LAUNCH_PARAM_END ((void*)0x03)

typedef enum hipAccessProperty {
  hipAccessPropertyNormal = 0,
  hipAccessPropertyStreaming = 1,
  hipAccessPropertyPersisting = 2,
} hipAccessProperty;

typedef struct hipAccessPolicyWindow {
  void* base_ptr;
  hipAccessProperty hitProp;
  float hitRatio;
  hipAccessProperty missProp;
  size_t num_bytes;
} hipAccessPolicyWindow;

typedef enum hipLaunchAttributeID {
  hipLaunchAttributeIgnore = 0,
  hipLaunchAttributeAccessPolicyWindow = 1,
  hipLaunchAttributeCooperative = 2,
  hipLaunchAttributeSynchronizationPolicy = 3,
  hipLaunchAttributeClusterDimension = 4,
  hipLaunchAttributeClusterSchedulingPolicyPreference = 5,
  hipLaunchAttributePriority = 8,
  hipLaunchAttributeMemSyncDomainMap = 9,
  hipLaunchAttributeMemSyncDomain = 10,
  hipLaunchAttributeExtDynDataPrefetch = 1024,
  hipLaunchAttributeMax,
} hipLaunchAttributeID;

typedef enum hipSynchronizationPolicy {
  hipSyncPolicyAuto = 1,
  hipSyncPolicySpin = 2,
  hipSyncPolicyYield = 3,
  hipSyncPolicyBlockingSync = 4,
} hipSynchronizationPolicy;

typedef struct hipLaunchMemSyncDomainMap {
  unsigned char default_;
  unsigned char remote;
} hipLaunchMemSyncDomainMap;

typedef enum hipLaunchMemSyncDomain {
  hipLaunchMemSyncDomainDefault = 0,
  hipLaunchMemSyncDomainRemote = 1,
} hipLaunchMemSyncDomain;

typedef enum hipClusterSchedulingPolicy {
  hipClusterSchedulingPolicyDefault = 0,
  hipClusterSchedulingPolicySpread = 1,
  hipClusterSchedulingPolicyLoadBalancing = 2,
} hipClusterSchedulingPolicy;

typedef struct hipExtDynDataPrefetchConfig hipExtDynDataPrefetchConfig;

typedef union hipLaunchAttributeValue {
  char pad[64];
  hipAccessPolicyWindow accessPolicyWindow;
  int cooperative;
  int priority;
  hipSynchronizationPolicy syncPolicy;
  hipLaunchMemSyncDomainMap memSyncDomainMap;
  hipLaunchMemSyncDomain memSyncDomain;
  struct {
    unsigned int x;
    unsigned int y;
    unsigned int z;
  } clusterDim;
  hipClusterSchedulingPolicy clusterSchedulingPolicyPreference;
  const hipExtDynDataPrefetchConfig* dynDataPrefetch;
} hipLaunchAttributeValue;

typedef struct hipLaunchAttribute_st {
  // Attribute identifier selecting the active union member.
  hipLaunchAttributeID id;
  // Padding that aligns the attribute value to an eight-byte boundary.
  char pad[8 - sizeof(hipLaunchAttributeID)];
  union {
    // Runtime API spelling for the attribute value.
    hipLaunchAttributeValue val;
    // Driver API spelling for the attribute value.
    hipLaunchAttributeValue value;
  };
} hipLaunchAttribute;

typedef struct hipLaunchConfig_st {
  // Grid dimensions in blocks.
  dim3 gridDim;
  // Block dimensions in threads.
  dim3 blockDim;
  // Dynamic shared memory allocated per block.
  size_t dynamicSmemBytes;
  // Stream receiving the launch.
  hipStream_t stream;
  // Array of launch attributes.
  hipLaunchAttribute* attrs;
  // Number of entries in |attrs|.
  unsigned int numAttrs;
} hipLaunchConfig_t;

typedef struct HIP_LAUNCH_CONFIG_st {
  // Grid width in blocks.
  unsigned int gridDimX;
  // Grid height in blocks.
  unsigned int gridDimY;
  // Grid depth in blocks.
  unsigned int gridDimZ;
  // Block width in threads.
  unsigned int blockDimX;
  // Block height in threads.
  unsigned int blockDimY;
  // Block depth in threads.
  unsigned int blockDimZ;
  // Dynamic shared memory allocated per block.
  unsigned int sharedMemBytes;
  // Stream receiving the launch.
  hipStream_t hStream;
  // Array of launch attributes.
  hipLaunchAttribute* attrs;
  // Number of entries in |attrs|.
  unsigned int numAttrs;
} HIP_LAUNCH_CONFIG;

#define hipDrvLaunchAttributeCooperative hipLaunchAttributeCooperative
#define hipDrvLaunchAttributeID hipLaunchAttributeID
#define hipDrvLaunchAttributeValue hipLaunchAttributeValue
#define hipDrvLaunchAttribute hipLaunchAttribute

#define hipStreamAttrID hipLaunchAttributeID
#define hipStreamAttributeAccessPolicyWindow \
  hipLaunchAttributeAccessPolicyWindow
#define hipStreamAttributeSynchronizationPolicy \
  hipLaunchAttributeSynchronizationPolicy
#define hipStreamAttributeMemSyncDomainMap hipLaunchAttributeMemSyncDomainMap
#define hipStreamAttributeMemSyncDomain hipLaunchAttributeMemSyncDomain
#define hipStreamAttributePriority hipLaunchAttributePriority
#define hipStreamAttrValue hipLaunchAttributeValue

#define hipKernelNodeAttrID hipLaunchAttributeID
#define hipKernelNodeAttributeAccessPolicyWindow \
  hipLaunchAttributeAccessPolicyWindow
#define hipKernelNodeAttributeCooperative hipLaunchAttributeCooperative
#define hipKernelNodeAttributePriority hipLaunchAttributePriority
#define hipKernelNodeAttrValue hipLaunchAttributeValue

// Kernel node parameters.
typedef struct hipKernelNodeParams {
  dim3 blockDim;                // Block dimensions.
  void** extra;                 // Extra options.
  void* func;                   // Kernel function pointer.
  dim3 gridDim;                 // Grid dimensions.
  void** kernelParams;          // Array of kernel parameters.
  unsigned int sharedMemBytes;  // Dynamic shared memory size.
} hipKernelNodeParams;

typedef enum hipChannelFormatKind {
  hipChannelFormatKindSigned = 0,
  hipChannelFormatKindUnsigned = 1,
  hipChannelFormatKindFloat = 2,
  hipChannelFormatKindNone = 3,
} hipChannelFormatKind;

typedef struct hipChannelFormatDesc {
  int x;                   // Bits in x component.
  int y;                   // Bits in y component.
  int z;                   // Bits in z component.
  int w;                   // Bits in w component.
  hipChannelFormatKind f;  // Component format kind.
} hipChannelFormatDesc;

typedef struct hipPos {
  // Horizontal offset in bytes for a pointer or elements for an array.
  size_t x;
  // Row offset.
  size_t y;
  // Layer offset.
  size_t z;
} hipPos;

// Memory copy node parameters.
typedef struct hipMemcpy3DParms {
  hipArray_t srcArray;   // Source array.
  hipPos srcPos;         // Source position.
  hipPitchedPtr srcPtr;  // Source pitched pointer.

  hipArray_t dstArray;   // Destination array.
  hipPos dstPos;         // Destination position.
  hipPitchedPtr dstPtr;  // Destination pitched pointer.

  hipExtent extent;    // Copy extent.
  hipMemcpyKind kind;  // Copy kind.
} hipMemcpy3DParms;

// Memory copy graph node parameters.
typedef struct hipMemcpyNodeParams {
  int flags;                    // Must be zero.
  int reserved[3];              // Reserved, must be zero.
  hipMemcpy3DParms copyParams;  // Copy parameters.
} hipMemcpyNodeParams;

// Memset node parameters.
// NOTE: Field order must match HIP API exactly.
typedef struct hipMemsetParams {
  void* dst;                 // Destination pointer.
  unsigned int elementSize;  // Element size (1, 2, or 4 bytes).
  size_t height;             // Height in elements.
  size_t pitch;              // Pitch in bytes.
  unsigned int value;        // Value to set.
  size_t width;              // Width in elements.
} hipMemsetParams;

typedef struct hipMemAllocNodeParams {
  hipMemPoolProps poolProps;
  const hipMemAccessDesc* accessDescs;
  size_t accessDescCount;
  size_t bytesize;
  void* dptr;
} hipMemAllocNodeParams;

// Host node parameters.
typedef struct hipHostNodeParams {
  hipHostFn_t fn;  // Host function.
  void* userData;  // User data.
} hipHostNodeParams;

// Child graph node parameters.
typedef struct hipChildGraphNodeParams {
  hipGraph_t graph;  // Child graph handle.
} hipChildGraphNodeParams;

// Event wait graph node parameters.
typedef struct hipEventWaitNodeParams {
  hipEvent_t event;  // Event to wait on.
} hipEventWaitNodeParams;

// Event record graph node parameters.
typedef struct hipEventRecordNodeParams {
  hipEvent_t event;  // Event to record.
} hipEventRecordNodeParams;

// Memory free graph node parameters.
typedef struct hipMemFreeNodeParams {
  void* dptr;  // Device pointer to free.
} hipMemFreeNodeParams;

// Generic graph node parameters.
typedef struct hipGraphNodeParams {
  hipGraphNodeType type;  // Node type selecting the active union member.
  int reserved0[3];       // Reserved, must be zero.
  union {
    long long reserved1[29];               // Reserved storage.
    hipKernelNodeParams kernel;            // Kernel node parameters.
    hipMemcpyNodeParams memcpy;            // Memcpy node parameters.
    hipMemsetParams memset;                // Memset node parameters.
    hipHostNodeParams host;                // Host node parameters.
    hipChildGraphNodeParams graph;         // Child graph node parameters.
    hipEventWaitNodeParams eventWait;      // Event wait node parameters.
    hipEventRecordNodeParams eventRecord;  // Event record node parameters.
    hipMemAllocNodeParams alloc;           // Memory allocation node parameters.
    hipMemFreeNodeParams free;             // Memory free node parameters.
  };
  long long reserved2;  // Reserved, must be zero.
} hipGraphNodeParams;

//===----------------------------------------------------------------------===//
// HIP API function declarations (exported from hip_hal.c)
//===----------------------------------------------------------------------===//

// Initialization
HIPAPI hipError_t hipInit(unsigned int flags);
// Synchronously deinitializes the embedded HRX runtime. The application
// releases its resources and joins threads calling HIP before invoking this
// operation. Native driver connections and the containing HIP module retain
// process lifetime; devices, queues, and execution workers are released.
// Subsequent HIP calls may initialize a new execution lifetime.
HIPAPI hipError_t hipHALDeinit(void);
// Sets the event sink used by the embedded HRX runtime. Must be called before
// hipInit or after hipHALDeinit; otherwise returns hipErrorSetOnActiveProcess.
HIPAPI hipError_t hipHRXSetDeviceEventSink(hrx_device_event_sink_t sink);
HIPAPI hipError_t hipDriverGetVersion(int* driverVersion);
HIPAPI hipError_t hipRuntimeGetVersion(int* runtimeVersion);
HIPAPI hipError_t hipGetProcAddress(const char* symbol, void** pfn,
                                    int hipVersion, uint64_t flags,
                                    void* symbolStatus);

// Device management
HIPAPI hipError_t hipGetDevice(int* device);
HIPAPI hipError_t hipSetDevice(int device);
HIPAPI hipError_t hipGetDeviceCount(int* count);
HIPAPI hipError_t hipChooseDevice(int* device,
                                  const hipDeviceProp_t* properties);
HIPAPI hipError_t hipDeviceGet(hipDevice_t* device, int ordinal);
HIPAPI hipError_t hipDeviceGetName(char* name, int len, hipDevice_t dev);
HIPAPI hipError_t hipDeviceGetUuid(hipUUID* uuid, hipDevice_t dev);
HIPAPI hipError_t hipDeviceTotalMem(size_t* bytes, hipDevice_t dev);
HIPAPI hipError_t hipDeviceGetAttribute(int* pi, hipDeviceAttribute_t attrib,
                                        hipDevice_t dev);
HIPAPI hipError_t hipGetDeviceProperties(hipDeviceProp_t* prop, int device);
HIPAPI hipError_t hipDeviceCanAccessPeer(int* canAccessPeer, hipDevice_t dev,
                                         hipDevice_t peerDev);
HIPAPI hipError_t hipDeviceGetP2PAttribute(int* value, hipDeviceP2PAttr attrib,
                                           int srcDevice, int dstDevice);
HIPAPI hipError_t hipDeviceGetPCIBusId(char* pciBusId, int len, int device);
HIPAPI hipError_t hipDeviceGetByPCIBusId(int* device, const char* pciBusId);
HIPAPI hipError_t hipDeviceGetStreamPriorityRange(int* leastPriority,
                                                  int* greatestPriority);
HIPAPI hipError_t hipDeviceGetGraphMemAttribute(int device, int attr,
                                                void* value);
HIPAPI hipError_t hipDeviceSetGraphMemAttribute(int device, int attr,
                                                void* value);
HIPAPI hipError_t hipDeviceGraphMemTrim(int device);
HIPAPI hipError_t hipDeviceSynchronize(void);
HIPAPI hipError_t hipDeviceReset(void);
HIPAPI hipError_t hipSetDeviceFlags(unsigned int flags);
HIPAPI hipError_t hipGetDeviceFlags(unsigned int* flags);

// Execution resource and context management.
HIPAPI hipError_t hipDeviceGetDevResource(hipDevice_t device,
                                          hipDevResource* resource,
                                          hipDevResourceType type);
HIPAPI hipError_t hipDevSmResourceSplit(
    hipDevResource* result, unsigned int groupCount,
    const hipDevResource* input, hipDevResource* remainder, unsigned int flags,
    hipDevSmResourceGroupParams* groupParameters);
HIPAPI hipError_t hipDevSmResourceSplitByCount(hipDevResource* result,
                                               unsigned int* groupCount,
                                               const hipDevResource* input,
                                               hipDevResource* remainder,
                                               unsigned int flags,
                                               unsigned int minimumCount);
HIPAPI hipError_t hipDevResourceGenerateDesc(hipDevResourceDesc_t* descriptor,
                                             hipDevResource* resources,
                                             unsigned int resourceCount);
HIPAPI hipError_t hipGreenCtxCreate(hipExecutionCtx_t* context,
                                    hipDevResourceDesc_t descriptor, int device,
                                    unsigned int flags);
HIPAPI hipError_t hipExecutionCtxDestroy(hipExecutionCtx_t context);
HIPAPI hipError_t hipDeviceGetExecutionCtx(hipExecutionCtx_t* context,
                                           int device);
HIPAPI hipError_t hipExecutionCtxStreamCreate(hipStream_t* stream,
                                              hipExecutionCtx_t context,
                                              unsigned int flags, int priority);
HIPAPI hipError_t hipExecutionCtxGetDevResource(hipExecutionCtx_t context,
                                                hipDevResource* resource,
                                                hipDevResourceType type);
HIPAPI hipError_t hipExecutionCtxGetDevice(int* device,
                                           hipExecutionCtx_t context);
HIPAPI hipError_t hipExecutionCtxGetId(hipExecutionCtx_t context,
                                       unsigned long long* contextId);
HIPAPI hipError_t hipStreamGetDevResource(hipStream_t stream,
                                          hipDevResource* resource,
                                          hipDevResourceType type);
HIPAPI hipError_t hipExecutionCtxRecordEvent(hipExecutionCtx_t context,
                                             hipEvent_t event);
HIPAPI hipError_t hipExecutionCtxSynchronize(hipExecutionCtx_t context);
HIPAPI hipError_t hipExecutionCtxWaitEvent(hipExecutionCtx_t context,
                                           hipEvent_t event);

// Primary context
HIPAPI hipError_t hipDevicePrimaryCtxRetain(hipCtx_t* pctx, hipDevice_t dev);
HIPAPI hipError_t hipDevicePrimaryCtxRelease(hipDevice_t dev);
HIPAPI hipError_t hipDevicePrimaryCtxSetFlags(hipDevice_t dev,
                                              unsigned int flags);
HIPAPI hipError_t hipDevicePrimaryCtxGetState(hipDevice_t dev,
                                              unsigned int* flags, int* active);
HIPAPI hipError_t hipDevicePrimaryCtxReset(hipDevice_t dev);

// Context management
HIPAPI hipError_t hipCtxCreate(hipCtx_t* pctx, unsigned int flags,
                               hipDevice_t dev);
HIPAPI hipError_t hipCtxDestroy(hipCtx_t ctx);
HIPAPI hipError_t hipCtxPushCurrent(hipCtx_t ctx);
HIPAPI hipError_t hipCtxPopCurrent(hipCtx_t* pctx);
HIPAPI hipError_t hipCtxSetCurrent(hipCtx_t ctx);
HIPAPI hipError_t hipCtxGetCurrent(hipCtx_t* pctx);
HIPAPI hipError_t hipCtxGetDevice(hipDevice_t* device);
HIPAPI hipError_t hipCtxSynchronize(void);
HIPAPI hipError_t hipCtxEnablePeerAccess(hipCtx_t peerContext,
                                         unsigned int flags);
HIPAPI hipError_t hipCtxDisablePeerAccess(hipCtx_t peerContext);
HIPAPI hipError_t hipDeviceGetLimit(size_t* pValue, hipLimit_t limit);
HIPAPI hipError_t hipDeviceSetLimit(hipLimit_t limit, size_t value);

// Module management
HIPAPI hipError_t hipModuleLoad(hipModule_t* module, const char* fname);
HIPAPI hipError_t hipModuleLoadData(hipModule_t* module, const void* image);
HIPAPI hipError_t hipModuleLoadFatBinary(hipModule_t* module,
                                         const void* fatbin);
HIPAPI hipError_t hipModuleLoadDataEx(hipModule_t* module, const void* image,
                                      unsigned int numOptions,
                                      hipJitOption* options,
                                      void** optionValues);
HIPAPI hipError_t hipModuleUnload(hipModule_t hmod);
HIPAPI hipError_t hipModuleGetFunction(hipFunction_t* hfunc, hipModule_t hmod,
                                       const char* name);
HIPAPI hipError_t hipModuleGetGlobal(hipDeviceptr_t* dptr, size_t* bytes,
                                     hipModule_t hmod, const char* name);
HIPAPI hipError_t hipLinkCreate(unsigned int numOptions, hipJitOption* options,
                                void** optionValues, hipLinkState_t* stateOut);
HIPAPI hipError_t hipLinkAddData(hipLinkState_t state, hipJitInputType type,
                                 void* data, size_t size, const char* name,
                                 unsigned int numOptions, hipJitOption* options,
                                 void** optionValues);
HIPAPI hipError_t hipLinkAddFile(hipLinkState_t state, hipJitInputType type,
                                 const char* path, unsigned int numOptions,
                                 hipJitOption* options, void** optionValues);
HIPAPI hipError_t hipLinkComplete(hipLinkState_t state, void** hipBinOut,
                                  size_t* sizeOut);
HIPAPI hipError_t hipLinkDestroy(hipLinkState_t state);

// Library and kernel management.
HIPAPI hipError_t hipLibraryLoadData(hipLibrary_t* library, const void* code,
                                     hipJitOption* jitOptions,
                                     void** jitOptionsValues,
                                     unsigned int numJitOptions,
                                     hipLibraryOption* libraryOptions,
                                     void** libraryOptionValues,
                                     unsigned int numLibraryOptions);
HIPAPI hipError_t hipLibraryLoadFromFile(
    hipLibrary_t* library, const char* fileName, hipJitOption* jitOptions,
    void** jitOptionsValues, unsigned int numJitOptions,
    hipLibraryOption* libraryOptions, void** libraryOptionValues,
    unsigned int numLibraryOptions);
HIPAPI hipError_t hipLibraryUnload(hipLibrary_t library);
HIPAPI hipError_t hipLibraryGetKernel(hipKernel_t* kernel, hipLibrary_t library,
                                      const char* name);
HIPAPI hipError_t hipLibraryGetKernelCount(unsigned int* count,
                                           hipLibrary_t library);
HIPAPI hipError_t hipLibraryEnumerateKernels(hipKernel_t* kernels,
                                             unsigned int kernelCount,
                                             hipLibrary_t library);
HIPAPI hipError_t hipLibraryGetGlobal(void** devicePointer, size_t* byteCount,
                                      hipLibrary_t library, const char* name);
HIPAPI hipError_t hipLibraryGetManaged(void** hostPointer, size_t* byteCount,
                                       hipLibrary_t library, const char* name);
HIPAPI hipError_t hipKernelGetAttribute(int* value,
                                        hipFunction_attribute attribute,
                                        hipKernel_t kernel, hipDevice_t device);
HIPAPI hipError_t hipKernelGetFunction(hipFunction_t* function,
                                       hipKernel_t kernel);
HIPAPI hipError_t hipKernelGetLibrary(hipLibrary_t* library,
                                      hipKernel_t kernel);
HIPAPI hipError_t hipKernelGetName(const char** name, hipKernel_t kernel);
HIPAPI hipError_t hipKernelGetParamInfo(hipKernel_t kernel,
                                        size_t parameterIndex,
                                        size_t* parameterOffset,
                                        size_t* parameterSize);
HIPAPI hipError_t hipKernelSetAttribute(hipFunction_attribute attribute,
                                        int value, hipKernel_t kernel,
                                        hipDevice_t device);

// Memory management
HIPAPI hipError_t hipMemGetInfo(size_t* free, size_t* total);
HIPAPI hipError_t hipMalloc(hipDeviceptr_t* dptr, size_t bytesize);
HIPAPI hipError_t hipExtMallocWithFlags(void** ptr, size_t sizeBytes,
                                        unsigned int flags);
HIPAPI hipError_t hipMallocPitch(void** devPtr, size_t* pitch, size_t width,
                                 size_t height);
HIPAPI hipError_t hipMemAllocPitch(hipDeviceptr_t* dptr, size_t* pitch,
                                   size_t widthInBytes, size_t height,
                                   unsigned int elementSizeBytes);
HIPAPI hipError_t hipMalloc3D(hipPitchedPtr* pitchedDevPtr, hipExtent extent);
HIPAPI hipError_t hipMallocArray(hipArray_t* array,
                                 const hipChannelFormatDesc* desc, size_t width,
                                 size_t height, unsigned int flags);
HIPAPI hipError_t hipMalloc3DArray(hipArray_t* array,
                                   const hipChannelFormatDesc* desc,
                                   hipExtent extent, unsigned int flags);
HIPAPI hipError_t hipFree(hipDeviceptr_t dptr);
HIPAPI hipError_t hipFreeArray(hipArray_t array);
HIPAPI hipError_t hipMallocHost(void** pp, size_t bytesize);
HIPAPI hipError_t hipFreeHost(void* p);
HIPAPI hipError_t hipHostAlloc(void** pp, size_t bytesize, unsigned int flags);
HIPAPI hipError_t hipHostGetDevicePointer(hipDeviceptr_t* pdptr, void* p,
                                          unsigned int flags);
HIPAPI hipError_t hipMallocManaged(hipDeviceptr_t* dptr, size_t bytesize,
                                   unsigned int flags);
HIPAPI hipError_t hipHostRegister(void* ptr, size_t size, unsigned int flags);
HIPAPI hipError_t hipHostUnregister(void* ptr);
HIPAPI hipError_t hipMemGetAddressRange(hipDeviceptr_t* pbase, size_t* psize,
                                        hipDeviceptr_t dptr);
HIPAPI hipError_t hipHostGetFlags(unsigned int* flagsPtr, void* hostPtr);
HIPAPI hipError_t hipMemPtrGetInfo(void* ptr, size_t* size);

// IPC memory operations (not supported - return error)
HIPAPI hipError_t hipIpcGetMemHandle(hipIpcMemHandle_t* handle, void* devPtr);
HIPAPI hipError_t hipIpcOpenMemHandle(void** devPtr, hipIpcMemHandle_t handle,
                                      unsigned int flags);
HIPAPI hipError_t hipIpcCloseMemHandle(void* devPtr);
HIPAPI hipError_t hipIpcGetEventHandle(hipIpcEventHandle_t* handle,
                                       hipEvent_t event);
HIPAPI hipError_t hipIpcOpenEventHandle(hipEvent_t* event,
                                        hipIpcEventHandle_t handle);

// Array management.
HIPAPI hipError_t hipArrayCreate(hipArray_t* pHandle,
                                 const HIP_ARRAY_DESCRIPTOR* pAllocateArray);
HIPAPI hipError_t hipArray3DCreate(
    hipArray_t* array, const HIP_ARRAY3D_DESCRIPTOR* pAllocateArray);
HIPAPI hipError_t hipArrayDestroy(hipArray_t array);
HIPAPI hipError_t hipArrayGetDescriptor(HIP_ARRAY_DESCRIPTOR* pArrayDescriptor,
                                        hipArray_t array);
HIPAPI hipError_t hipArray3DGetDescriptor(
    HIP_ARRAY3D_DESCRIPTOR* pArrayDescriptor, hipArray_t array);
HIPAPI hipError_t hipArrayGetInfo(hipChannelFormatDesc* desc, hipExtent* extent,
                                  unsigned int* flags, hipArray_t array);

// Memory transfers
HIPAPI hipError_t hipMemcpy(void* dst, const void* src, size_t sizeBytes,
                            hipMemcpyKind kind);
// Attributes apply only to this transfer. Engine hints preserve stream order.
HIPAPI hipError_t hipMemcpyWithAttributesAsync(void* dst, const void* src,
                                               size_t size,
                                               hipMemcpyAttributes* attr,
                                               hipStream_t stream);
// attrsIdxs gives the first copy of each successive attribute range.
// failIdx is optional and is SIZE_MAX unless an individual copy failed.
HIPAPI hipError_t hipMemcpyBatchAsync(void** dsts, void** srcs, size_t* sizes,
                                      size_t count, hipMemcpyAttributes* attrs,
                                      size_t* attrsIdxs, size_t numAttrs,
                                      size_t* failIdx, hipStream_t stream);
// Beta HIP 7.18 ABI. Supports explicit compute and copy engine preferences
// for linear copies. Reserved waits and signals must be NULL.
HIPAPI hipError_t hipExtMemcpyBatchAsync(
    void** dsts, void** srcs, size_t* sizes, size_t* sizesDst,
    hipExtMemcpyWait* waits, hipExtMemcpySignal* signals, size_t count,
    hipExtMemcpyAttributes* attrs, size_t* attrsIdxs, size_t numAttrs,
    hipStream_t stream);
HIPAPI hipError_t hipMemcpy3DWithAttributesAsync(hipMemcpy3DBatchOp* op,
                                                 unsigned long long flags,
                                                 hipStream_t stream);
HIPAPI hipError_t hipMemcpy3DBatchAsync(size_t numOps,
                                        hipMemcpy3DBatchOp* opList,
                                        size_t* failIdx,
                                        unsigned long long flags,
                                        hipStream_t stream);
HIPAPI hipError_t hipMemcpyWithStream(void* dst, const void* src,
                                      size_t sizeBytes, hipMemcpyKind kind,
                                      hipStream_t stream);
HIPAPI hipError_t hipMemcpyPeer(void* dst, int dstDeviceId, const void* src,
                                int srcDeviceId, size_t sizeBytes);
HIPAPI hipError_t hipMemcpyPeerAsync(void* dst, int dstDeviceId,
                                     const void* src, int srcDeviceId,
                                     size_t sizeBytes, hipStream_t stream);
HIPAPI hipError_t hipMemcpyHtoD(hipDeviceptr_t dst, void* src,
                                size_t sizeBytes);
HIPAPI hipError_t hipMemcpyDtoH(void* dst, hipDeviceptr_t src,
                                size_t sizeBytes);
HIPAPI hipError_t hipMemcpyDtoD(hipDeviceptr_t dst, hipDeviceptr_t src,
                                size_t sizeBytes);
HIPAPI hipError_t hipMemcpy2D(void* dst, size_t dpitch, const void* src,
                              size_t spitch, size_t width, size_t height,
                              hipMemcpyKind kind);
HIPAPI hipError_t hipMemcpyParam2D(const hip_Memcpy2D* pCopy);

// Async memory transfers
HIPAPI hipError_t hipMemcpyAsync(void* dst, const void* src, size_t sizeBytes,
                                 hipMemcpyKind kind, hipStream_t stream);
HIPAPI hipError_t hipMemcpyHtoDAsync(hipDeviceptr_t dst, void* src,
                                     size_t sizeBytes, hipStream_t stream);
HIPAPI hipError_t hipMemcpyDtoHAsync(void* dst, hipDeviceptr_t src,
                                     size_t sizeBytes, hipStream_t stream);
HIPAPI hipError_t hipMemcpyDtoDAsync(hipDeviceptr_t dst, hipDeviceptr_t src,
                                     size_t sizeBytes, hipStream_t stream);
HIPAPI hipError_t hipMemcpy2DAsync(void* dst, size_t dpitch, const void* src,
                                   size_t spitch, size_t width, size_t height,
                                   hipMemcpyKind kind, hipStream_t stream);
HIPAPI hipError_t hipMemcpyParam2DAsync(const hip_Memcpy2D* pCopy,
                                        hipStream_t stream);
HIPAPI hipError_t hipMemcpyToSymbolAsync(const void* symbol, const void* src,
                                         size_t sizeBytes, size_t offset,
                                         hipMemcpyKind kind,
                                         hipStream_t stream);
HIPAPI hipError_t hipMemcpyFromSymbolAsync(void* dst, const void* symbol,
                                           size_t sizeBytes, size_t offset,
                                           hipMemcpyKind kind,
                                           hipStream_t stream);
HIPAPI hipError_t hipMemcpy3D(const hipMemcpy3DParms* p);
HIPAPI hipError_t hipMemcpy3DAsync(const hipMemcpy3DParms* p,
                                   hipStream_t stream);
HIPAPI hipError_t hipMemcpy2DArrayToArray(hipArray_t dst, size_t wOffsetDst,
                                          size_t hOffsetDst,
                                          hipArray_const_t src,
                                          size_t wOffsetSrc, size_t hOffsetSrc,
                                          size_t width, size_t height,
                                          hipMemcpyKind kind);
HIPAPI hipError_t hipMemcpy2DFromArray(void* dst, size_t dpitch,
                                       hipArray_const_t src, size_t wOffset,
                                       size_t hOffset, size_t width,
                                       size_t height, hipMemcpyKind kind);
HIPAPI hipError_t hipMemcpy2DFromArrayAsync(void* dst, size_t dpitch,
                                            hipArray_const_t src,
                                            size_t wOffset, size_t hOffset,
                                            size_t width, size_t height,
                                            hipMemcpyKind kind,
                                            hipStream_t stream);
HIPAPI hipError_t hipMemcpy2DToArray(hipArray_t dst, size_t wOffset,
                                     size_t hOffset, const void* src,
                                     size_t spitch, size_t width, size_t height,
                                     hipMemcpyKind kind);
HIPAPI hipError_t hipMemcpy2DToArrayAsync(hipArray_t dst, size_t wOffset,
                                          size_t hOffset, const void* src,
                                          size_t spitch, size_t width,
                                          size_t height, hipMemcpyKind kind,
                                          hipStream_t stream);
HIPAPI hipError_t hipMemcpyAtoA(hipArray_t dstArray, size_t dstOffset,
                                hipArray_t srcArray, size_t srcOffset,
                                size_t ByteCount);
HIPAPI hipError_t hipMemcpyAtoD(hipDeviceptr_t dstDevice, hipArray_t srcArray,
                                size_t srcOffset, size_t ByteCount);
HIPAPI hipError_t hipMemcpyAtoH(void* dst, hipArray_t srcArray,
                                size_t srcOffset, size_t count);
HIPAPI hipError_t hipMemcpyAtoHAsync(void* dstHost, hipArray_t srcArray,
                                     size_t srcOffset, size_t ByteCount,
                                     hipStream_t stream);
HIPAPI hipError_t hipMemcpyDtoA(hipArray_t dstArray, size_t dstOffset,
                                hipDeviceptr_t srcDevice, size_t ByteCount);
HIPAPI hipError_t hipMemcpyFromArray(void* dst, hipArray_const_t srcArray,
                                     size_t wOffset, size_t hOffset,
                                     size_t count, hipMemcpyKind kind);
HIPAPI hipError_t hipMemcpyHtoA(hipArray_t dstArray, size_t dstOffset,
                                const void* srcHost, size_t count);
HIPAPI hipError_t hipMemcpyHtoAAsync(hipArray_t dstArray, size_t dstOffset,
                                     const void* srcHost, size_t ByteCount,
                                     hipStream_t stream);
HIPAPI hipError_t hipMemcpyToArray(hipArray_t dst, size_t wOffset,
                                   size_t hOffset, const void* src,
                                   size_t count, hipMemcpyKind kind);
HIPAPI hipChannelFormatDesc hipCreateChannelDesc(int x, int y, int z, int w,
                                                 hipChannelFormatKind f);

// Memory set
HIPAPI hipError_t hipMemset(void* dst, int value, size_t sizeBytes);
HIPAPI hipError_t hipMemsetAsync(void* dst, int value, size_t sizeBytes,
                                 hipStream_t stream);
HIPAPI hipError_t hipMemsetD8(hipDeviceptr_t dest, unsigned char value,
                              size_t count);
HIPAPI hipError_t hipMemsetD16(hipDeviceptr_t dest, unsigned short value,
                               size_t count);
HIPAPI hipError_t hipMemsetD32(hipDeviceptr_t dest, int value, size_t count);
HIPAPI hipError_t hipMemsetD8Async(hipDeviceptr_t dest, unsigned char value,
                                   size_t count, hipStream_t stream);
HIPAPI hipError_t hipMemsetD16Async(hipDeviceptr_t dest, unsigned short value,
                                    size_t count, hipStream_t stream);
HIPAPI hipError_t hipMemsetD32Async(hipDeviceptr_t dst, int value, size_t count,
                                    hipStream_t stream);
HIPAPI hipError_t hipMemset2D(void* dst, size_t pitch, int value, size_t width,
                              size_t height);
HIPAPI hipError_t hipMemset2DAsync(void* dst, size_t pitch, int value,
                                   size_t width, size_t height,
                                   hipStream_t stream);
HIPAPI hipError_t hipMemsetD2D8(hipDeviceptr_t dst, size_t dstPitch,
                                unsigned char value, size_t width,
                                size_t height);
HIPAPI hipError_t hipMemsetD2D8Async(hipDeviceptr_t dst, size_t dstPitch,
                                     unsigned char value, size_t width,
                                     size_t height, hipStream_t stream);
HIPAPI hipError_t hipMemsetD2D16(hipDeviceptr_t dst, size_t dstPitch,
                                 unsigned short value, size_t width,
                                 size_t height);
HIPAPI hipError_t hipMemsetD2D16Async(hipDeviceptr_t dst, size_t dstPitch,
                                      unsigned short value, size_t width,
                                      size_t height, hipStream_t stream);
HIPAPI hipError_t hipMemsetD2D32(hipDeviceptr_t dst, size_t dstPitch,
                                 unsigned int value, size_t width,
                                 size_t height);
HIPAPI hipError_t hipMemsetD2D32Async(hipDeviceptr_t dst, size_t dstPitch,
                                      unsigned int value, size_t width,
                                      size_t height, hipStream_t stream);
HIPAPI hipError_t hipMemset3D(hipPitchedPtr pitchedDevPtr, int value,
                              hipExtent extent);
HIPAPI hipError_t hipMemset3DAsync(hipPitchedPtr pitchedDevPtr, int value,
                                   hipExtent extent, hipStream_t stream);
HIPAPI hipError_t hipGetChannelDesc(hipChannelFormatDesc* desc,
                                    hipArray_const_t array);

// Stream management
HIPAPI hipError_t hipStreamCreate(hipStream_t* phStream);
HIPAPI hipError_t hipStreamCreateWithFlags(hipStream_t* phStream,
                                           unsigned int flags);
HIPAPI hipError_t hipStreamCreateWithPriority(hipStream_t* phStream,
                                              unsigned int flags, int priority);
HIPAPI hipError_t hipStreamWaitEvent(hipStream_t hStream, hipEvent_t hEvent,
                                     unsigned int flags);
HIPAPI hipError_t hipStreamQuery(hipStream_t hStream);
HIPAPI hipError_t hipStreamSynchronize(hipStream_t hStream);
HIPAPI hipError_t hipStreamDestroy(hipStream_t hStream);
HIPAPI hipError_t hipStreamGetPriority(hipStream_t stream, int* priority);
HIPAPI hipError_t hipStreamGetFlags(hipStream_t stream, unsigned int* flags);
HIPAPI hipError_t hipStreamGetDevice(hipStream_t stream, hipDevice_t* device);
HIPAPI hipError_t hipStreamWriteValue32(hipStream_t stream, void* ptr,
                                        uint32_t value, unsigned int flags);
HIPAPI hipError_t hipStreamWriteValue64(hipStream_t stream, void* ptr,
                                        uint64_t value, unsigned int flags);
HIPAPI hipError_t hipStreamWaitValue32(hipStream_t stream, void* ptr,
                                       uint32_t value, unsigned int flags,
                                       uint32_t mask);
HIPAPI hipError_t hipStreamWaitValue64(hipStream_t stream, void* ptr,
                                       uint64_t value, unsigned int flags,
                                       uint64_t mask);
HIPAPI hipError_t hipStreamBatchMemOp(hipStream_t stream, unsigned int count,
                                      hipStreamBatchMemOpParams* param_array,
                                      unsigned int flags);
HIPAPI hipError_t hipExtStreamCreateWithCUMask(hipStream_t* stream,
                                               uint32_t cuMaskSize,
                                               const uint32_t* cuMask);
HIPAPI hipError_t hipExtStreamGetCUMask(hipStream_t stream, uint32_t cuMaskSize,
                                        uint32_t* cuMask);
HIPAPI hipError_t
hipThreadExchangeStreamCaptureMode(hipStreamCaptureMode* mode);
HIPAPI hipError_t hipStreamIsCapturing(hipStream_t stream,
                                       hipStreamCaptureStatus* pCaptureStatus);
HIPAPI hipError_t hipStreamGetCaptureInfo_v2(
    hipStream_t stream, hipStreamCaptureStatus* captureStatus_out,
    unsigned long long* id_out, hipGraph_t* graph_out,
    const hipGraphNode_t** dependencies_out, size_t* numDependencies_out);

// Event management
HIPAPI hipError_t hipEventCreate(hipEvent_t* phEvent);
HIPAPI hipError_t hipEventCreateWithFlags(hipEvent_t* event, unsigned flags);
HIPAPI hipError_t hipEventRecord(hipEvent_t hEvent, hipStream_t hStream);
HIPAPI hipError_t hipEventRecordWithFlags(hipEvent_t event, hipStream_t stream,
                                          unsigned int flags);
HIPAPI hipError_t hipEventQuery(hipEvent_t hEvent);
HIPAPI hipError_t hipEventSynchronize(hipEvent_t hEvent);
HIPAPI hipError_t hipEventDestroy(hipEvent_t hEvent);
HIPAPI hipError_t hipEventElapsedTime(float* pMilliseconds, hipEvent_t hStart,
                                      hipEvent_t hEnd);

// Function management
HIPAPI hipError_t hipFuncGetAttribute(int* pi, hipFuncAttribute_t attrib,
                                      hipFunction_t hfunc);
HIPAPI hipError_t hipFuncGetAttributes(hipFuncAttributes* attr,
                                       const void* function_address);
HIPAPI hipError_t hipFuncSetAttribute(hipFunction_t hfunc,
                                      hipFuncAttribute_t attrib, int value);
HIPAPI hipError_t hipFuncSetCacheConfig(hipFunction_t hfunc,
                                        hipFuncCache_t config);
HIPAPI hipError_t hipFuncSetSharedMemConfig(hipFunction_t hfunc,
                                            hipSharedMemConfig config);

// Kernel name functions
HIPAPI const char* hipKernelNameRef(const hipFunction_t f);
HIPAPI const char* hipKernelNameRefByPtr(const void* hostFunction,
                                         hipStream_t stream);

// Execution control
HIPAPI hipError_t hipLaunchKernel(const void* function_address, dim3 numBlocks,
                                  dim3 dimBlocks, void** args,
                                  size_t sharedMemBytes, hipStream_t stream);
HIPAPI hipError_t hipLaunchKernelExC(const hipLaunchConfig_t* config,
                                     const void* function_address, void** args);
// Enqueues matching registered kernel launches across explicit device streams.
// This is a non-cooperative AMD extension; |flags| only control the optional
// pre-launch and post-launch stream synchronization.
HIPAPI hipError_t hipExtLaunchMultiKernelMultiDevice(
    hipLaunchParams* launchParamsList, int numDevices, unsigned int flags);
HIPAPI hipError_t hipLaunchCooperativeKernel(const void* function_address,
                                             dim3 grid_dim, dim3 block_dim,
                                             void** kernel_params,
                                             unsigned int shared_memory_bytes,
                                             hipStream_t stream);
HIPAPI hipError_t hipModuleLaunchKernel(
    hipFunction_t f, unsigned int gridDimX, unsigned int gridDimY,
    unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
    unsigned int blockDimZ, unsigned int sharedMemBytes, hipStream_t hStream,
    void** kernelParams, void** extra);
HIPAPI hipError_t hipDrvLaunchKernelEx(const HIP_LAUNCH_CONFIG* config,
                                       hipFunction_t function,
                                       void** kernel_params, void** extra);
HIPAPI hipError_t hipModuleLaunchCooperativeKernel(
    hipFunction_t f, unsigned int gridDimX, unsigned int gridDimY,
    unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
    unsigned int blockDimZ, unsigned int sharedMemBytes, hipStream_t hStream,
    void** kernelParams);
HIPAPI hipError_t hipExtLaunchKernel(const void* function_address,
                                     dim3 numBlocks, dim3 dimBlocks,
                                     void** args, size_t sharedMemBytes,
                                     hipStream_t stream, hipEvent_t startEvent,
                                     hipEvent_t stopEvent, int flags);
HIPAPI hipError_t hipExtModuleLaunchKernel(
    hipFunction_t f, unsigned int gridDimX, unsigned int gridDimY,
    unsigned int gridDimZ, unsigned int blockDimX, unsigned int blockDimY,
    unsigned int blockDimZ, size_t sharedMemBytes, hipStream_t hStream,
    void** kernelParams, void** extra, hipEvent_t startEvent,
    hipEvent_t stopEvent, uint32_t flags);
HIPAPI hipError_t hipHccModuleLaunchKernel(
    hipFunction_t f, uint32_t globalWorkSizeX, uint32_t globalWorkSizeY,
    uint32_t globalWorkSizeZ, uint32_t localWorkSizeX, uint32_t localWorkSizeY,
    uint32_t localWorkSizeZ, size_t sharedMemBytes, hipStream_t hStream,
    void** kernelParams, void** extra, hipEvent_t startEvent,
    hipEvent_t stopEvent);
HIPAPI hipError_t hipStreamAddCallback(hipStream_t stream,
                                       hipStreamCallback_t callback,
                                       void* userData, unsigned int flags);
HIPAPI hipError_t hipLaunchHostFunc(hipStream_t hStream, hipHostFn_t fn,
                                    void* userData);

// Queries the maximum concurrently resident blocks per scheduling domain for
// a loaded module function. For a kernel with a required block shape,
// |blockSize| is its total thread count. Any other positive count yields zero.
HIPAPI hipError_t hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(
    int* numBlocks, hipFunction_t f, int blockSize, size_t dynSharedMemPerBlk);
HIPAPI hipError_t hipModuleOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* numBlocks, hipFunction_t f, int blockSize, size_t dynSharedMemPerBlk,
    unsigned int flags);

// Selects a block size maximizing resident invocations and returns the minimum
// grid size needed to occupy every scheduling domain. A required shape
// contributes only its total thread count. Both outputs are zero if no block
// fits. The caller must still use the required dimensions when launching.
HIPAPI hipError_t hipModuleOccupancyMaxPotentialBlockSize(
    int* gridSize, int* blockSize, hipFunction_t f, size_t dynSharedMemPerBlk,
    int blockSizeLimit);
HIPAPI hipError_t hipModuleOccupancyMaxPotentialBlockSizeWithFlags(
    int* gridSize, int* blockSize, hipFunction_t f, size_t dynSharedMemPerBlk,
    int blockSizeLimit, unsigned int flags);

// Runtime occupancy equivalents resolving compiler-registered host functions.
HIPAPI hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessor(
    int* numBlocks, const void* f, int blockSize, size_t dynSharedMemPerBlk);
HIPAPI hipError_t hipOccupancyMaxActiveBlocksPerMultiprocessorWithFlags(
    int* numBlocks, const void* f, int blockSize, size_t dynSharedMemPerBlk,
    unsigned int flags);

// Finds the greatest dynamic shared-memory size preserving |numBlocks|
// resident blocks per scheduling domain.
HIPAPI hipError_t hipOccupancyAvailableDynamicSMemPerBlock(
    size_t* dynamicSmemSize, const void* f, int numBlocks, int blockSize);

HIPAPI hipError_t hipOccupancyMaxPotentialBlockSize(int* gridSize,
                                                    int* blockSize,
                                                    const void* f,
                                                    size_t dynSharedMemPerBlk,
                                                    int blockSizeLimit);
HIPAPI hipError_t hipOccupancyMaxPotentialBlockSizeWithFlags(
    int* gridSize, int* blockSize, const void* f, size_t dynSharedMemPerBlk,
    int blockSizeLimit, unsigned int flags);

// Unified memory management
HIPAPI hipError_t hipMemAdvise(const void* dev_ptr, size_t count,
                               hipMemAdvise_t advice, int device);
HIPAPI hipError_t hipMemAdvise_v2(const void* dev_ptr, size_t count,
                                  hipMemoryAdvise advice,
                                  hipMemLocation location);
HIPAPI hipError_t hipMemPrefetchAsync(const void* dev_ptr, size_t count,
                                      int device, hipStream_t stream);
HIPAPI hipError_t hipMemPrefetchAsync_v2(const void* dev_ptr, size_t count,
                                         hipMemLocation location,
                                         unsigned int flags,
                                         hipStream_t stream);
HIPAPI hipError_t hipMemPrefetchBatchAsync(
    void** dev_ptrs, size_t* sizes, size_t count, hipMemLocation* prefetch_locs,
    size_t* prefetch_loc_idxs, size_t num_prefetch_locs,
    unsigned long long flags, hipStream_t stream);
HIPAPI hipError_t hipPointerGetAttribute(void* data,
                                         hipPointer_attribute_t attribute,
                                         hipDeviceptr_t ptr);
HIPAPI hipError_t hipPointerSetAttribute(const void* value,
                                         hipPointer_attribute_t attribute,
                                         hipDeviceptr_t ptr);
// Driver API: Query multiple pointer attributes (batch version).
HIPAPI hipError_t hipDrvPointerGetAttributes(unsigned int numAttributes,
                                             hipPointer_attribute_t* attributes,
                                             void** data, const void* ptr);

// Runtime API: Query pointer attributes (fills struct).
HIPAPI hipError_t hipPointerGetAttributes(hipPointerAttribute_t* attributes,
                                          const void* ptr);
HIPAPI hipError_t hipMemRangeGetAttribute(void* data, size_t data_size,
                                          hipMemRangeAttribute attribute,
                                          const void* dev_ptr, size_t count);
HIPAPI hipError_t hipMemRangeGetAttributes(void** data, size_t* data_sizes,
                                           hipMemRangeAttribute* attributes,
                                           size_t num_attributes,
                                           const void* dev_ptr, size_t count);

// User objects.
HIPAPI hipError_t hipUserObjectCreate(hipUserObject_t* object_out, void* ptr,
                                      hipHostFn_t destroy,
                                      unsigned int initialRefcount,
                                      unsigned int flags);
HIPAPI hipError_t hipUserObjectRelease(hipUserObject_t object,
                                       unsigned int count);
HIPAPI hipError_t hipUserObjectRetain(hipUserObject_t object,
                                      unsigned int count);
HIPAPI hipError_t hipGraphRetainUserObject(hipGraph_t graph,
                                           hipUserObject_t object,
                                           unsigned int count,
                                           unsigned int flags);
HIPAPI hipError_t hipGraphReleaseUserObject(hipGraph_t graph,
                                            hipUserObject_t object,
                                            unsigned int count);

// HIP graphs
HIPAPI hipError_t hipGraphCreate(hipGraph_t* pGraph, unsigned int flags);
HIPAPI hipError_t hipGraphDestroy(hipGraph_t graph);
HIPAPI hipError_t hipGraphInstantiate(hipGraphExec_t* pGraphExec,
                                      hipGraph_t graph,
                                      hipGraphNode_t* pErrorNode,
                                      char* pLogBuffer, size_t bufferSize);
HIPAPI hipError_t hipGraphInstantiateWithFlags(hipGraphExec_t* pGraphExec,
                                               hipGraph_t graph,
                                               unsigned long long flags);
HIPAPI hipError_t hipGraphInstantiateWithParams(hipGraphExec_t* pGraphExec,
                                                hipGraph_t graph,
                                                void* instantiateParams);
HIPAPI hipError_t hipGraphExecDestroy(hipGraphExec_t graphExec);
HIPAPI hipError_t hipGraphLaunch(hipGraphExec_t graphExec, hipStream_t stream);
HIPAPI hipError_t hipGraphUpload(hipGraphExec_t graphExec, hipStream_t stream);
HIPAPI hipError_t hipGraphExecUpdate(
    hipGraphExec_t hGraphExec, hipGraph_t hGraph,
    hipGraphNode_t* hErrorNode_out, hipGraphExecUpdateResult* updateResult_out);
HIPAPI hipError_t hipGraphExecGetFlags(hipGraphExec_t graphExec,
                                       unsigned long long* flags);
HIPAPI hipError_t hipGraphNodeGetEnabled(hipGraphExec_t hGraphExec,
                                         hipGraphNode_t hNode,
                                         unsigned int* isEnabled);
HIPAPI hipError_t hipGraphNodeSetEnabled(hipGraphExec_t hGraphExec,
                                         hipGraphNode_t hNode,
                                         unsigned int isEnabled);
HIPAPI hipError_t hipGraphExecEventRecordNodeSetEvent(hipGraphExec_t graphExec,
                                                      hipGraphNode_t node,
                                                      hipEvent_t event);
HIPAPI hipError_t hipGraphExecEventWaitNodeSetEvent(hipGraphExec_t graphExec,
                                                    hipGraphNode_t node,
                                                    hipEvent_t event);
HIPAPI hipError_t hipGraphExecHostNodeSetParams(hipGraphExec_t graphExec,
                                                hipGraphNode_t node,
                                                const void* pNodeParams);
HIPAPI hipError_t
hipGraphExecKernelNodeSetParams(hipGraphExec_t graphExec, hipGraphNode_t node,
                                const hipKernelNodeParams* pNodeParams);
HIPAPI hipError_t hipGraphExecMemcpyNodeSetParams(hipGraphExec_t graphExec,
                                                  hipGraphNode_t node,
                                                  const void* pNodeParams);
HIPAPI hipError_t hipGraphExecMemcpyNodeSetParams1D(hipGraphExec_t graphExec,
                                                    hipGraphNode_t node,
                                                    void* dst, const void* src,
                                                    size_t count,
                                                    hipMemcpyKind kind);
HIPAPI hipError_t hipGraphExecMemcpyNodeSetParamsFromSymbol(
    hipGraphExec_t graphExec, hipGraphNode_t node, void* dst,
    const void* symbol, size_t count, size_t offset, hipMemcpyKind kind);
HIPAPI hipError_t hipGraphExecMemcpyNodeSetParamsToSymbol(
    hipGraphExec_t graphExec, hipGraphNode_t node, const void* symbol,
    const void* src, size_t count, size_t offset, hipMemcpyKind kind);
HIPAPI hipError_t hipGraphExecMemsetNodeSetParams(hipGraphExec_t graphExec,
                                                  hipGraphNode_t node,
                                                  const void* pNodeParams);
HIPAPI hipError_t hipGraphExecChildGraphNodeSetParams(hipGraphExec_t graphExec,
                                                      hipGraphNode_t node,
                                                      hipGraph_t childGraph);
HIPAPI hipError_t hipGraphExecNodeSetParams(hipGraphExec_t graphExec,
                                            hipGraphNode_t node,
                                            hipGraphNodeParams* params);
HIPAPI hipError_t hipGraphNodeSetParams(hipGraphNode_t node,
                                        hipGraphNodeParams* params);
HIPAPI hipError_t hipGraphAddKernelNode(hipGraphNode_t* pGraphNode,
                                        hipGraph_t graph,
                                        const hipGraphNode_t* pDependencies,
                                        size_t numDependencies,
                                        const void* pNodeParams);
HIPAPI hipError_t hipDrvGraphAddMemcpyNode(hipGraphNode_t* pGraphNode,
                                           hipGraph_t graph,
                                           const hipGraphNode_t* pDependencies,
                                           size_t numDependencies,
                                           const HIP_MEMCPY3D* pCopyParams,
                                           hipCtx_t ctx);
HIPAPI hipError_t hipDrvGraphMemcpyNodeGetParams(hipGraphNode_t hNode,
                                                 HIP_MEMCPY3D* nodeParams);
HIPAPI hipError_t hipDrvGraphMemcpyNodeSetParams(
    hipGraphNode_t hNode, const HIP_MEMCPY3D* nodeParams);
HIPAPI hipError_t hipDrvGraphExecMemcpyNodeSetParams(
    hipGraphExec_t graphExec, hipGraphNode_t node,
    const HIP_MEMCPY3D* pNodeParams, hipCtx_t ctx);
HIPAPI hipError_t hipGraphAddMemcpyNode(hipGraphNode_t* pGraphNode,
                                        hipGraph_t graph,
                                        const hipGraphNode_t* pDependencies,
                                        size_t numDependencies,
                                        const void* pCopyParams);
HIPAPI hipError_t hipGraphAddMemcpyNode1D(hipGraphNode_t* pGraphNode,
                                          hipGraph_t graph,
                                          const hipGraphNode_t* pDependencies,
                                          size_t numDependencies, void* dst,
                                          const void* src, size_t count,
                                          hipMemcpyKind kind);
HIPAPI hipError_t hipGraphAddMemcpyNodeFromSymbol(
    hipGraphNode_t* pGraphNode, hipGraph_t graph,
    const hipGraphNode_t* pDependencies, size_t numDependencies, void* dst,
    const void* symbol, size_t count, size_t offset, hipMemcpyKind kind);
HIPAPI hipError_t hipGraphAddMemcpyNodeToSymbol(
    hipGraphNode_t* pGraphNode, hipGraph_t graph,
    const hipGraphNode_t* pDependencies, size_t numDependencies,
    const void* symbol, const void* src, size_t count, size_t offset,
    hipMemcpyKind kind);
HIPAPI hipError_t hipGraphAddMemsetNode(hipGraphNode_t* pGraphNode,
                                        hipGraph_t graph,
                                        const hipGraphNode_t* pDependencies,
                                        size_t numDependencies,
                                        const void* pMemsetParams);
HIPAPI hipError_t hipGraphAddBatchMemOpNode(
    hipGraphNode_t* pGraphNode, hipGraph_t graph,
    const hipGraphNode_t* pDependencies, size_t numDependencies,
    const hipBatchMemOpNodeParams* params);
HIPAPI hipError_t hipGraphBatchMemOpNodeGetParams(
    hipGraphNode_t node, hipBatchMemOpNodeParams* params);
HIPAPI hipError_t hipGraphBatchMemOpNodeSetParams(
    hipGraphNode_t node, hipBatchMemOpNodeParams* params);
HIPAPI hipError_t hipGraphExecBatchMemOpNodeSetParams(
    hipGraphExec_t graphExec, hipGraphNode_t node,
    const hipBatchMemOpNodeParams* params);
HIPAPI hipError_t hipGraphAddMemAllocNode(hipGraphNode_t* pGraphNode,
                                          hipGraph_t graph,
                                          const hipGraphNode_t* pDependencies,
                                          size_t numDependencies,
                                          void* allocParams);
HIPAPI hipError_t hipGraphAddMemFreeNode(hipGraphNode_t* pGraphNode,
                                         hipGraph_t graph,
                                         const hipGraphNode_t* pDependencies,
                                         size_t numDependencies, void* dptr);
HIPAPI hipError_t hipGraphAddHostNode(hipGraphNode_t* pGraphNode,
                                      hipGraph_t graph,
                                      const hipGraphNode_t* pDependencies,
                                      size_t numDependencies,
                                      const void* pNodeParams);
HIPAPI hipError_t hipGraphAddEmptyNode(hipGraphNode_t* pGraphNode,
                                       hipGraph_t graph,
                                       const hipGraphNode_t* pDependencies,
                                       size_t numDependencies);
HIPAPI hipError_t hipGraphGetNodes(hipGraph_t graph, hipGraphNode_t* pNodes,
                                   size_t* numNodes);
HIPAPI hipError_t
hipGraphAddEventRecordNode(hipGraphNode_t* pGraphNode, hipGraph_t graph,
                           const hipGraphNode_t* pDependencies,
                           size_t numDependencies, hipEvent_t event);
HIPAPI hipError_t hipGraphAddEventWaitNode(hipGraphNode_t* pGraphNode,
                                           hipGraph_t graph,
                                           const hipGraphNode_t* pDependencies,
                                           size_t numDependencies,
                                           hipEvent_t event);
HIPAPI hipError_t hipGraphAddDependencies(hipGraph_t graph,
                                          const hipGraphNode_t* from,
                                          const hipGraphNode_t* to,
                                          size_t numDependencies);
HIPAPI hipError_t hipGraphRemoveDependencies(hipGraph_t graph,
                                             const hipGraphNode_t* from,
                                             const hipGraphNode_t* to,
                                             size_t numDependencies);
HIPAPI hipError_t hipGraphGetEdges(hipGraph_t graph, hipGraphNode_t* from,
                                   hipGraphNode_t* to, size_t* numEdges);
HIPAPI hipError_t hipGraphGetRootNodes(hipGraph_t graph,
                                       hipGraphNode_t* pRootNodes,
                                       size_t* pNumRootNodes);
HIPAPI hipError_t hipGraphNodeGetDependencies(hipGraphNode_t node,
                                              hipGraphNode_t* pDependencies,
                                              size_t* pNumDependencies);
HIPAPI hipError_t hipGraphNodeGetDependentNodes(hipGraphNode_t node,
                                                hipGraphNode_t* pDependentNodes,
                                                size_t* pNumDependentNodes);
HIPAPI hipError_t hipGraphNodeGetType(hipGraphNode_t node,
                                      hipGraphNodeType* pType);
HIPAPI hipError_t hipGraphDestroyNode(hipGraphNode_t node);
HIPAPI hipError_t hipGraphClone(hipGraph_t* pGraphClone,
                                hipGraph_t originalGraph);
HIPAPI hipError_t hipGraphNodeFindInClone(hipGraphNode_t* pNode,
                                          hipGraphNode_t originalNode,
                                          hipGraph_t clonedGraph);
HIPAPI hipError_t hipGraphDebugDotPrint(hipGraph_t graph, const char* path,
                                        unsigned int flags);
HIPAPI hipError_t hipGraphAddChildGraphNode(hipGraphNode_t* pGraphNode,
                                            hipGraph_t graph,
                                            const hipGraphNode_t* pDependencies,
                                            size_t numDependencies,
                                            hipGraph_t childGraph);
HIPAPI hipError_t hipGraphChildGraphNodeGetGraph(hipGraphNode_t node,
                                                 hipGraph_t* pGraph);
HIPAPI hipError_t hipGraphHostNodeSetParams(hipGraphNode_t node,
                                            const void* pNodeParams);
HIPAPI hipError_t hipGraphHostNodeGetParams(hipGraphNode_t node,
                                            hipHostNodeParams* pNodeParams);
HIPAPI hipError_t hipGraphKernelNodeGetParams(hipGraphNode_t node,
                                              void* pNodeParams);
HIPAPI hipError_t hipGraphKernelNodeSetParams(hipGraphNode_t node,
                                              const void* pNodeParams);
HIPAPI hipError_t hipGraphKernelNodeCopyAttributes(hipGraphNode_t hSrc,
                                                   hipGraphNode_t hDst);
HIPAPI hipError_t hipGraphKernelNodeGetAttribute(hipGraphNode_t hNode,
                                                 hipKernelNodeAttrID attr,
                                                 hipKernelNodeAttrValue* value);
HIPAPI hipError_t
hipGraphKernelNodeSetAttribute(hipGraphNode_t hNode, hipKernelNodeAttrID attr,
                               const hipKernelNodeAttrValue* value);
HIPAPI hipError_t hipGraphMemAllocNodeGetParams(hipGraphNode_t node,
                                                hipMemAllocNodeParams* params);
HIPAPI hipError_t hipGraphMemFreeNodeGetParams(hipGraphNode_t node,
                                               void* dptr_out);
HIPAPI hipError_t hipGraphMemcpyNodeGetParams(hipGraphNode_t node,
                                              void* pNodeParams);
HIPAPI hipError_t hipGraphMemcpyNodeSetParams(hipGraphNode_t node,
                                              const void* pNodeParams);
HIPAPI hipError_t hipGraphMemcpyNodeSetParams1D(hipGraphNode_t node, void* dst,
                                                const void* src, size_t count,
                                                hipMemcpyKind kind);
HIPAPI hipError_t hipGraphMemcpyNodeSetParamsFromSymbol(
    hipGraphNode_t node, void* dst, const void* symbol, size_t count,
    size_t offset, hipMemcpyKind kind);
HIPAPI hipError_t hipGraphMemcpyNodeSetParamsToSymbol(
    hipGraphNode_t node, const void* symbol, const void* src, size_t count,
    size_t offset, hipMemcpyKind kind);
HIPAPI hipError_t hipGraphMemsetNodeGetParams(hipGraphNode_t node,
                                              void* pNodeParams);
HIPAPI hipError_t hipGraphMemsetNodeSetParams(hipGraphNode_t node,
                                              const void* pNodeParams);

// Stream capture
HIPAPI hipError_t hipStreamBeginCapture(hipStream_t stream,
                                        hipStreamCaptureMode mode);
HIPAPI hipError_t hipStreamEndCapture(hipStream_t stream, hipGraph_t* pGraph);
HIPAPI hipError_t hipStreamIsCapturing(hipStream_t stream,
                                       hipStreamCaptureStatus* pCaptureStatus);
HIPAPI hipError_t hipStreamGetCaptureInfo(
    hipStream_t stream, hipStreamCaptureStatus* pCaptureStatus,
    unsigned long long* pId);
HIPAPI hipError_t hipStreamUpdateCaptureDependencies(
    hipStream_t stream, hipGraphNode_t* dependencies, size_t numDependencies,
    unsigned int flags);
HIPAPI hipError_t hipStreamBeginCaptureToGraph(
    hipStream_t stream, hipGraph_t graph, const hipGraphNode_t* dependencies,
    const void* dependencyData, size_t numDependencies,
    hipStreamCaptureMode mode);

//===----------------------------------------------------------------------===//
// Memory pool types and definitions
//===----------------------------------------------------------------------===//

// Memory pool handle type.
typedef struct hipMemPool_st* hipMemPool_t;

// Memory pool pointer export data.
typedef struct hipMemPoolPtrExportData {
  unsigned char reserved[64];
} hipMemPoolPtrExportData;

// Memory pool attributes.
typedef enum hipMemPool_attribute {
  hipMemPoolAttrReuseFollowEventDependencies = 1,
  hipMemPoolAttrReuseAllowOpportunistic = 2,
  hipMemPoolAttrReuseAllowInternalDependencies = 3,
  hipMemPoolAttrReleaseThreshold = 4,
  hipMemPoolAttrReservedMemCurrent = 5,
  hipMemPoolAttrReservedMemHigh = 6,
  hipMemPoolAttrUsedMemCurrent = 7,
  hipMemPoolAttrUsedMemHigh = 8,
} hipMemPool_attribute;

// Generic allocation handle for virtual memory.
typedef struct ihipMemGenericAllocationHandle* hipMemGenericAllocationHandle_t;

// Memory allocation granularity flags.
typedef enum hipMemAllocationGranularity_flags {
  hipMemAllocationGranularityMinimum = 0x0,
  hipMemAllocationGranularityRecommended = 0x1
} hipMemAllocationGranularity_flags;

// Memory allocation properties for virtual memory.
typedef struct hipMemAllocationProp {
  hipMemAllocationType type;
  hipMemAllocationHandleType requestedHandleType;
  hipMemLocation location;
  void* win32HandleMetaData;
  struct {
    unsigned char compressionType;
    unsigned char gpuDirectRDMACapable;
    unsigned short usage;
  } allocFlags;
} hipMemAllocationProp;

//===----------------------------------------------------------------------===//
// Memory pool API function declarations
//===----------------------------------------------------------------------===//

// Memory pool management
HIPAPI hipError_t hipMemPoolCreate(hipMemPool_t* pool,
                                   const hipMemPoolProps* poolProps);
HIPAPI hipError_t hipMemPoolDestroy(hipMemPool_t pool);
HIPAPI hipError_t hipMemPoolSetAttribute(hipMemPool_t pool,
                                         hipMemPool_attribute attr,
                                         void* value);
HIPAPI hipError_t hipMemPoolGetAttribute(hipMemPool_t pool,
                                         hipMemPool_attribute attr,
                                         void* value);
HIPAPI hipError_t hipMemPoolSetAccess(hipMemPool_t pool,
                                      const hipMemAccessDesc* map,
                                      size_t count);
HIPAPI hipError_t hipMemPoolGetAccess(hipMemAccessFlags* flags,
                                      hipMemPool_t pool,
                                      hipMemLocation* location);
HIPAPI hipError_t hipMemPoolTrimTo(hipMemPool_t pool, size_t minBytesToKeep);
HIPAPI hipError_t hipMemPoolExportToShareableHandle(
    void* handle_out, hipMemPool_t pool, hipMemAllocationHandleType handleType,
    unsigned int flags);
HIPAPI hipError_t hipMemPoolImportFromShareableHandle(
    hipMemPool_t* pool_out, void* handle, hipMemAllocationHandleType handleType,
    unsigned int flags);
HIPAPI hipError_t
hipMemPoolExportPointer(hipMemPoolPtrExportData* shareData_out, void* ptr);
HIPAPI hipError_t hipMemPoolImportPointer(void** ptr_out, hipMemPool_t pool,
                                          hipMemPoolPtrExportData* shareData);

// Device memory pool management
HIPAPI hipError_t hipDeviceSetMemPool(int device, hipMemPool_t pool);
HIPAPI hipError_t hipDeviceGetMemPool(hipMemPool_t* pool, int device);
HIPAPI hipError_t hipDeviceGetDefaultMemPool(hipMemPool_t* pool_out,
                                             int device);
HIPAPI hipError_t hipMemGetMemPool(hipMemPool_t* pool, hipMemLocation* location,
                                   hipMemAllocationType type);
HIPAPI hipError_t hipMemSetMemPool(hipMemLocation* location,
                                   hipMemAllocationType type,
                                   hipMemPool_t pool);

// Async memory allocation
HIPAPI hipError_t hipMallocAsync(void** ptr, size_t size, hipStream_t stream);
HIPAPI hipError_t hipMallocFromPoolAsync(void** ptr, size_t size,
                                         hipMemPool_t pool, hipStream_t stream);
HIPAPI hipError_t hipFreeAsync(void* ptr, hipStream_t stream);

// Virtual memory management, qualified by the device's native VMM capability.
HIPAPI hipError_t hipMemAddressReserve(void** ptr, size_t size,
                                       size_t alignment, void* addr,
                                       unsigned long long flags);
HIPAPI hipError_t hipMemAddressFree(void* devPtr, size_t size);
HIPAPI hipError_t hipMemCreate(hipMemGenericAllocationHandle_t* handle,
                               size_t size, const hipMemAllocationProp* prop,
                               unsigned long long flags);
HIPAPI hipError_t hipMemRelease(hipMemGenericAllocationHandle_t handle);
HIPAPI hipError_t hipMemMap(void* ptr, size_t size, size_t offset,
                            hipMemGenericAllocationHandle_t handle,
                            unsigned long long flags);
HIPAPI hipError_t hipMemUnmap(void* ptr, size_t size);
HIPAPI hipError_t hipMemSetAccess(void* ptr, size_t size,
                                  const hipMemAccessDesc* desc, size_t count);
HIPAPI hipError_t hipMemGetAccess(unsigned long long* flags,
                                  const hipMemLocation* location, void* ptr);
HIPAPI hipError_t hipMemGetAllocationGranularity(
    size_t* granularity, const hipMemAllocationProp* prop,
    hipMemAllocationGranularity_flags option);
HIPAPI hipError_t hipMemGetAllocationPropertiesFromHandle(
    hipMemAllocationProp* prop, hipMemGenericAllocationHandle_t handle);
HIPAPI hipError_t hipMemExportToShareableHandle(
    void* shareableHandle, hipMemGenericAllocationHandle_t handle,
    hipMemAllocationHandleType handleType, unsigned long long flags);
HIPAPI hipError_t hipMemImportFromShareableHandle(
    hipMemGenericAllocationHandle_t* handle, void* osHandle,
    hipMemAllocationHandleType shHandleType);
HIPAPI hipError_t hipMemRetainAllocationHandle(
    hipMemGenericAllocationHandle_t* handle, void* addr);

//===----------------------------------------------------------------------===//
// Error handling
//===----------------------------------------------------------------------===//

HIPAPI const char* hipGetErrorString(hipError_t error);
HIPAPI const char* hipGetErrorName(hipError_t error);
HIPAPI hipError_t hipDrvGetErrorString(hipError_t hipError,
                                       const char** errorString);
HIPAPI hipError_t hipDrvGetErrorName(hipError_t hipError,
                                     const char** errorString);
HIPAPI hipError_t hipGetLastError(void);
HIPAPI hipError_t hipExtGetLastError(void);
HIPAPI hipError_t hipPeekAtLastError(void);

#ifdef __cplusplus
}
#endif

#endif  // IREE_EXPERIMENTAL_STREAMING_BINDING_HIP_API_H_
