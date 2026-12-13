#pragma once

#include <windows.h>
#include <dxgi.h>
#include <wrl/client.h>

namespace native {
// The affected RDNA 4 display adapters are the gfx1200 and gfx1201 devices
// supported by the Windows installer. An installed HIP runtime or a secondary
// Radeon alone doesn't identify the output showing this window.
constexpr bool needsSoftwareRaster(const DXGI_ADAPTER_DESC1& adapter) {
    return !(adapter.Flags & (DXGI_ADAPTER_FLAG_SOFTWARE | DXGI_ADAPTER_FLAG_REMOTE)) &&
        adapter.VendorId == 0x1002 &&
        (adapter.DeviceId == 0x7590 || adapter.DeviceId == 0x7550 || adapter.DeviceId == 0x7551);
}

inline bool needsSoftwareRaster(HWND window) {
    using Microsoft::WRL::ComPtr;
    const auto monitor = MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST);
    ComPtr<IDXGIFactory1> factory;
    if (!monitor || FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) return false;
    for (UINT i = 0; ; ++i) {
        ComPtr<IDXGIAdapter1> adapter;
        if (FAILED(factory->EnumAdapters1(i, &adapter))) return false;
        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(adapter->GetDesc1(&desc)) || !needsSoftwareRaster(desc)) continue;
        for (UINT j = 0; ; ++j) {
            ComPtr<IDXGIOutput> output;
            if (FAILED(adapter->EnumOutputs(j, &output))) break;
            DXGI_OUTPUT_DESC display{};
            if (SUCCEEDED(output->GetDesc(&display)) && display.AttachedToDesktop &&
                display.Monitor == monitor) return true;
        }
    }
}
} // namespace native
