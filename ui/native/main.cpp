// The desktop owns only its WebView2 surface and its private worker job.
// The startup, chat and model management pages are the regular web UI.
#include "worker.h"
#include <WebView2.h>
#include <WebView2EnvironmentOptions.h>
#include <dwmapi.h>
#include <shellapi.h>
#include <wrl.h>
#include <algorithm>
#include <string_view>

namespace {
using Microsoft::WRL::Callback;
using Microsoft::WRL::ComPtr;
using std::wstring;
using std::wstring_view;
constexpr wchar_t windowClass[] = L"TinyStrata.Win32.Chat";
constexpr UINT workerMessage = WM_APP + 11;
constexpr UINT_PTR shutdownTimer = 1;
constexpr UINT_PTR updateTimer = 2;
constexpr DWORD graceMs = 6000;

// Trust the port only on the private pipe's first OPEN. Include the slash in
// the match so that another port or a URL containing userinfo cannot match.
wstring loopbackBase(wstring_view url) {
    constexpr wstring_view prefix = L"http://127.0.0.1:";
    if (url.substr(0, prefix.size()) != prefix || url.find(L'\0') != wstring_view::npos) return {};
    const auto end = url.find(L'/', prefix.size());
    const auto port = url.substr(prefix.size(), end - prefix.size());
    if (port.empty() || port.size() > 5 || port.front() == L'0' ||
        port.find_first_not_of(L"0123456789") != wstring_view::npos ||
        (port.size() == 5 && port > L"65535")) return {};
    return wstring(url.substr(0, end)) + L'/';
}

template<class Args>
wstring eventUri(Args* args) {
    LPWSTR value = nullptr;
    args->get_Uri(&value);
    wstring uri(value ? value : L"");
    CoTaskMemFree(value);
    return uri;
}

struct Window {
    native::Worker worker;
    HWND hwnd{};
    ComPtr<ICoreWebView2Controller> controller;
    ComPtr<ICoreWebView2> web;
    wstring base, pending, error;
    bool running = false, closing = false, updating = false;

    void fail(const wstring& reason) {
        if (closing || !error.empty()) return;
        error = reason.empty() ? L"TinyStrataを起動できませんでした。" : reason;
        // Never pump a nested dialog loop or tear down a WebView in its callback.
        PostMessageW(hwnd, WM_CLOSE, 0, 0);
    }

    void webError(HRESULT result) {
        wchar_t code[24]{};
        swprintf_s(code, L" (0x%08lX)", static_cast<unsigned long>(result));
        const wstring detail = L"WebView2を起動できません。Microsoft Edge WebView2 Runtimeをインストールまたは修復してください。";
        fail(detail + code);
    }

    void layout() {
        if (!controller) return;
        RECT bounds{};
        GetClientRect(hwnd, &bounds);
        controller->put_Bounds(bounds);
    }

    void navigate() {
        // The worker and WebView2 initialize independently.
        if (!web || pending.empty() || closing || !error.empty()) return;
        const HRESULT result = web->Navigate(pending.c_str());
        pending.clear();
        if (FAILED(result)) webError(result);
    }

    bool local(const wstring& url) const {
        return !base.empty() && url.compare(0, base.size(), base) == 0;
    }

    void openLink(const wstring& url) {
        if (closing || !error.empty()) return;
        if (local(url)) {
            web->Navigate(url.c_str());
        } else if (url.rfind(L"https://", 0) == 0 || url.rfind(L"http://", 0) == 0) {
            ShellExecuteW(hwnd, L"open", url.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        }
    }

    HRESULT guardNavigation() {
        ComPtr<ICoreWebView2Settings> settings;
        ComPtr<ICoreWebView2_18> extensions;
        EventRegistrationToken token{};
        HRESULT hr = web->get_Settings(&settings);
        if (FAILED(hr)) return hr;
        if (FAILED(hr = settings->put_AreHostObjectsAllowed(FALSE)) ||
            FAILED(hr = settings->put_IsWebMessageEnabled(FALSE)) ||
            FAILED(hr = settings->put_AreDevToolsEnabled(FALSE)) ||
            FAILED(hr = settings->put_IsStatusBarEnabled(FALSE)) ||
            FAILED(hr = web.As(&extensions))) return hr;

        hr = extensions->add_LaunchingExternalUriScheme(
            Callback<ICoreWebView2LaunchingExternalUriSchemeEventHandler>(
                [](auto*, auto* args) { return args->put_Cancel(TRUE); }).Get(), &token);
        if (FAILED(hr)) return hr;
        hr = web->add_NavigationStarting(Callback<ICoreWebView2NavigationStartingEventHandler>(
            [this](auto*, auto* args) {
                const auto url = eventUri(args);
                if (local(url)) return S_OK;
                args->put_Cancel(TRUE);
                BOOL user{}, redirect{};
                if (SUCCEEDED(args->get_IsUserInitiated(&user)) && user &&
                    SUCCEEDED(args->get_IsRedirected(&redirect)) && !redirect) openLink(url);
                return S_OK;
            }).Get(), &token);
        if (FAILED(hr)) return hr;
        hr = web->add_FrameNavigationStarting(Callback<ICoreWebView2NavigationStartingEventHandler>(
            [this](auto*, auto* args) {
                const auto url = eventUri(args);
                // Existing HTML and SVG previews use sandboxed srcdoc frames.
                if (!local(url) && url != L"about:blank" && url != L"about:srcdoc") args->put_Cancel(TRUE);
                return S_OK;
            }).Get(), &token);
        if (FAILED(hr)) return hr;
        hr = web->add_NewWindowRequested(Callback<ICoreWebView2NewWindowRequestedEventHandler>(
            [this](auto*, auto* args) {
                args->put_Handled(TRUE);
                BOOL user{};
                if (SUCCEEDED(args->get_IsUserInitiated(&user)) && user) openLink(eventUri(args));
                return S_OK;
            }).Get(), &token);
        if (FAILED(hr)) return hr;
        return web->add_ProcessFailed(Callback<ICoreWebView2ProcessFailedEventHandler>(
            [this](auto*, auto* args) {
                COREWEBVIEW2_PROCESS_FAILED_KIND kind{};
                if (SUCCEEDED(args->get_ProcessFailedKind(&kind)) &&
                    (kind == COREWEBVIEW2_PROCESS_FAILED_KIND_BROWSER_PROCESS_EXITED ||
                     kind == COREWEBVIEW2_PROCESS_FAILED_KIND_RENDER_PROCESS_EXITED))
                    fail(L"WebView2が予期せず停止しました。TinyStrataを起動し直してください。");
                return S_OK;
            }).Get(), &token);
    }

    HRESULT attach(HRESULT hr, ICoreWebView2Controller* value) {
        if (closing || !error.empty()) return S_OK;
        if (FAILED(hr) || !value) {
            webError(hr);
            return S_OK;
        }
        controller = value;
        hr = controller->get_CoreWebView2(&web);
        if (SUCCEEDED(hr)) hr = guardNavigation();
        if (FAILED(hr)) {
            webError(hr);
            return S_OK;
        }
        ComPtr<ICoreWebView2Controller2> colors;
        if (SUCCEEDED(controller.As(&colors))) colors->put_DefaultBackgroundColor({255, 4, 11, 8});
        layout();
        controller->put_IsVisible(!IsIconic(hwnd));
        if (GetFocus() == hwnd) controller->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC);
        navigate();
        return S_OK;
    }

    void start() {
        wchar_t path[32768]{};
        const auto length = GetModuleFileNameW(nullptr, path, ARRAYSIZE(path));
        if (!length || length >= ARRAYSIZE(path)) return fail(L"TinyStrataのインストール先を確認できませんでした。");
        const auto root = wstring(path).substr(0, wstring_view(path).find_last_of(L'\\'));
        const auto profile = root + L"\\TinyStrata-work\\webview2";
        // Use Japanese for WebView2 menus and dialogs regardless of the Windows display language.
        auto options = Microsoft::WRL::Make<CoreWebView2EnvironmentOptions>();
        if (!options) return webError(E_OUTOFMEMORY);
        const HRESULT language = options->put_Language(L"ja-JP");
        if (FAILED(language)) return webError(language);
        // Reserve GPU memory for inference on every backend. Scope the switch
        // to this WebView2 environment and leave the worker and frame rate alone.
        const HRESULT raster = options->put_AdditionalBrowserArguments(L"--disable-gpu");
        if (FAILED(raster)) return webError(raster);
        const HRESULT result = CreateCoreWebView2EnvironmentWithOptions(nullptr, profile.c_str(), options.Get(),
            Callback<ICoreWebView2CreateCoreWebView2EnvironmentCompletedHandler>(
                [this](HRESULT hr, ICoreWebView2Environment* environment) {
                    if (closing || !error.empty()) return S_OK;
                    if (SUCCEEDED(hr) && environment) {
                        hr = environment->CreateCoreWebView2Controller(hwnd,
                            Callback<ICoreWebView2CreateCoreWebView2ControllerCompletedHandler>(
                                this, &Window::attach).Get());
                    }
                    if (FAILED(hr) || !environment) webError(hr);
                    return S_OK;
                }).Get());
        if (FAILED(result)) return webError(result);
        wstring detail;
        running = worker.start(hwnd, workerMessage, root, detail);
        if (!running) fail(detail);
    }

    void updateFailed() {
        KillTimer(hwnd, updateTimer);
        updating = false;
        MessageBoxW(hwnd, L"更新を開始できなかったか、途中で中止されました。設定からもう一度お試しください。",
                    L"TinyStrata", MB_OK | MB_ICONERROR);
    }

    void receive(const native::Event& event) {
        if (event.tag == "EXIT") {
            running = false;
            worker.close();
            if (closing) DestroyWindow(hwnd);
            else fail(L"TinyStrataの起動プロセスが終了しました（終了コード " + event.data + L"）。\nログ: TinyStrata-work\\runtime\\native.stderr.log");
        } else if (!closing && error.empty()) {
            if (event.tag == "OPEN") {
                const auto urlBase = loopbackBase(event.data);
                if (urlBase.empty() || (!base.empty() && base != urlBase))
                    return fail(L"TinyStrataの画面を開くアドレスが正しくありません。");
                base = urlBase;
                pending = event.data;
                navigate();
            } else if (event.tag == "UPDATE" && running && !base.empty() && !updating) {
                updating = SetTimer(hwnd, updateTimer, 200, nullptr) && worker.launchUpdate(event.data);
                if (!updating) updateFailed();
            } else if (event.tag == "BUSY") {
                fail(L"TinyStrataは既に起動しています。スタートメニューの「TinyStrataを終了」を実行してから再試行してください。");
            } else if (event.tag == "ERROR" || event.tag == "FATAL") {
                fail(event.data);
            }
        }
    }

    void close() {
        if (closing) return;
        closing = true;
        KillTimer(hwnd, updateTimer);
        ShowWindow(hwnd, SW_HIDE);
        if (running) worker.send("QUIT");
        if (controller) controller->Close();
        web.Reset();
        controller.Reset();
        if (!running || !SetTimer(hwnd, shutdownTimer, graceMs, nullptr)) DestroyWindow(hwnd);
    }

    static LRESULT CALLBACK procedure(HWND window, UINT msg, WPARAM w, LPARAM l) {
        if (msg == WM_NCCREATE) {
            auto data = static_cast<Window*>(reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams);
            data->hwnd = window;
            SetWindowLongPtrW(window, GWLP_USERDATA, LONG_PTR(data));
        }
        auto self = reinterpret_cast<Window*>(GetWindowLongPtrW(window, GWLP_USERDATA));
        if (!self) return DefWindowProcW(window, msg, w, l);
        switch (msg) {
        case workerMessage: {
            std::unique_ptr<native::Event> item(reinterpret_cast<native::Event*>(l));
            self->receive(*item);
            return 0;
        }
        case WM_GETMINMAXINFO: {
            const UINT dpi = GetDpiForWindow(window);
            reinterpret_cast<MINMAXINFO*>(l)->ptMinTrackSize = {MulDiv(460, dpi, 96), MulDiv(400, dpi, 96)};
            return 0;
        }
        case WM_DPICHANGED: {
            const auto r = reinterpret_cast<RECT*>(l);
            SetWindowPos(window, nullptr, r->left, r->top, r->right-r->left, r->bottom-r->top,
                         SWP_NOACTIVATE | SWP_NOZORDER);
            return 0;
        }
        case WM_SIZE:
            if (self->controller) self->controller->put_IsVisible(w != SIZE_MINIMIZED);
            if (w != SIZE_MINIMIZED) self->layout();
            return 0;
        case WM_MOVE:
            if (self->controller) self->controller->NotifyParentWindowPositionChanged();
            break;
        case WM_SETFOCUS:
            if (self->controller) self->controller->MoveFocus(COREWEBVIEW2_MOVE_FOCUS_REASON_PROGRAMMATIC);
            return 0;
        case WM_TIMER:
            if (w == shutdownTimer && self->closing) DestroyWindow(window);
            if (w == updateTimer && self->updating && !self->closing) {
                const auto state = self->worker.pollUpdate();
                if (state == native::UpdateState::Ready) self->close();
                else if (state == native::UpdateState::Failed) self->updateFailed();
            }
            return 0;
        case WM_CLOSE: self->close(); return 0;
        case WM_DESTROY:
            self->closing = true;
            self->worker.close();  // Includes the private job fallback on timeout.
            PostQuitMessage(0);
            return 0;
        }
        return DefWindowProcW(window, msg, w, l);
    }

    int run(HINSTANCE instance, int show) {
        WNDCLASSW wc{};
        wc.lpfnWndProc = Window::procedure;
        wc.hInstance = instance;
        wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        wc.hIcon = LoadIconW(instance, MAKEINTRESOURCEW(1));
        wc.lpszClassName = windowClass;
        wc.hbrBackground = CreateSolidBrush(RGB(4, 11, 8));
        if (!RegisterClassW(&wc)) return 1;
        RECT work{};
        SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0);
        const int dpi = GetDpiForSystem();
        const int width = std::min(int(work.right-work.left), MulDiv(1240, dpi, 96));
        const int height = std::min(int(work.bottom-work.top), MulDiv(860, dpi, 96));
        if (!CreateWindowExW(0, windowClass, L"TinyStrata", WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
                             (work.left + work.right - width) / 2, (work.top + work.bottom - height) / 2,
                             width, height, nullptr, nullptr, instance, this)) return 1;
        const BOOL dark = TRUE;
        DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, &dark, sizeof(dark));
        ShowWindow(hwnd, show);
        UpdateWindow(hwnd);
        start();
        MSG msg{};
        while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
        if (error.empty()) return 0;
        MessageBoxW(nullptr, error.c_str(), L"TinyStrata", MB_OK | MB_ICONERROR);
        return 1;
    }
};
} // namespace

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int show) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    // Serialize simultaneous launches. A second launch during teardown can
    // start a fresh worker once the previous window releases the job.
    HANDLE single = CreateMutexW(nullptr, FALSE, L"Local\\TinyStrata.Win32.Chat");
    if (!single) return 1;
    const auto until = GetTickCount64() + graceMs + 2000;
    while (true) {
        HWND current = FindWindowW(windowClass, nullptr);
        if (current && IsWindowVisible(current)) {
            if (IsIconic(current)) ShowWindowAsync(current, SW_RESTORE);
            SetForegroundWindow(current);
            CloseHandle(single);
            return 0;
        }
        const DWORD result = WaitForSingleObject(single, 50);
        if (result == WAIT_OBJECT_0 || result == WAIT_ABANDONED) break;
        if (result != WAIT_TIMEOUT || GetTickCount64() >= until) {
            CloseHandle(single);
            return 1;
        }
    }

    int result = 1;
    if (SUCCEEDED(CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED))) {
        Window app;
        result = app.run(instance, show);
        CoUninitialize();
    }
    ReleaseMutex(single);
    CloseHandle(single);
    return result;
}
