// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <charconv>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <system_error>

using Microsoft::WRL::ComPtr;

// Opens just the reported adapter in a process independent of libamdf.
// No command allocator, command list, fence, or submission is needed.
int main(int argc, char** argv) {
  if (argc != 2 || std::strlen(argv[1]) != 16) {
    return 2;
  }
  uint64_t bits = 0;
  const auto parsed = std::from_chars(argv[1], argv[1] + 16, bits, 16);
  if (parsed.ec != std::errc() || parsed.ptr != argv[1] + 16) {
    return 2;
  }
  const LUID luid = {static_cast<DWORD>(bits), static_cast<LONG>(bits >> 32)};

  const auto start = GetTickCount64();
  auto report = [start](const char* phase, HRESULT result) {
    std::printf("D3D12 phase=%s offset_ms=%llu result=%08lx\n", phase,
                GetTickCount64() - start, static_cast<unsigned long>(result));
    std::fflush(stdout);
    return SUCCEEDED(result);
  };

  ComPtr<IDXGIFactory4> factory;
  if (!report("CreateDXGIFactory1",
              CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
    return 1;
  }
  ComPtr<IDXGIAdapter1> adapter;
  if (!report("EnumAdapterByLuid",
              factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter)))) {
    return 1;
  }
  DXGI_ADAPTER_DESC1 description = {};
  if (!report("GetDesc1", adapter->GetDesc1(&description))) {
    return 1;
  }
  std::printf("D3D12 luid=%08lx%08lx pci=%04x:%04x subsystem=%08x\n",
              static_cast<unsigned long>(description.AdapterLuid.HighPart),
              static_cast<unsigned long>(description.AdapterLuid.LowPart),
              description.VendorId, description.DeviceId, description.SubSysId);
  std::fflush(stdout);
  if (description.VendorId != 0x1002 ||
      description.AdapterLuid.LowPart != luid.LowPart ||
      description.AdapterLuid.HighPart != luid.HighPart) {
    return 2;
  }
  ComPtr<ID3D12Device> device;
  if (!report("CreateDevice",
              D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0,
                                IID_PPV_ARGS(&device)))) {
    return 1;
  }
  if (device->GetNodeCount() != 1) {
    return 2;
  }
  D3D12_COMMAND_QUEUE_DESC queue_description = {};
  queue_description.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
  ComPtr<ID3D12CommandQueue> queue;
  const bool created = report(
      "CreateCommandQueue",
      device->CreateCommandQueue(&queue_description, IID_PPV_ARGS(&queue)));
  const bool active =
      report("GetDeviceRemovedReason", device->GetDeviceRemovedReason());
  queue.Reset();
  device.Reset();
  adapter.Reset();
  factory.Reset();
  std::printf("D3D12 released offset_ms=%llu\n", GetTickCount64() - start);
  return created && active ? 0 : 1;
}
