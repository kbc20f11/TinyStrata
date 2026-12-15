// Windows CPU-only process lifetime test. Run in a Visual Studio developer shell:
// cl /std:c++17 /EHsc /utf-8 /W4 tests/native-desktop-worker.cpp ui/native/worker.cpp
// native-desktop-worker.exe
#include "../ui/native/worker.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <wincrypt.h>
#include <bcrypt.h>
#include <fcntl.h>
#include <io.h>

#pragma comment(lib, "user32.lib")

namespace {
namespace fs = std::filesystem;
constexpr UINT kMessage = WM_APP + 1;

void check(bool ok) {
    if (!ok) throw std::runtime_error("Native desktop worker test failed");
}

// Copy this executable to the fake installation's python.exe. Simulate an
// encoder retaining a pipe even if its parent exits without running cleanup.
int simulate(const wchar_t* path) {
    _setmode(_fileno(stdout), _O_BINARY);
    _setmode(_fileno(stdin), _O_BINARY);
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION pi{};
    auto command = L"\"" + std::wstring(path) + L"\" --encoder";
    check(CreateProcessW(path, command.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW,
                         nullptr, nullptr, &startup, &pi) != FALSE);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    std::ofstream("child.pid") << pi.dwProcessId;
    std::cout << "READY \n" << std::flush;
    for (std::string line; std::getline(std::cin, line);) {
        if (line == "QUIT ") return 0;
        if (line == "CRASH ") return 79;
        if (line.compare(0, 7, "UPDATE ") == 0) {
            std::cout << line << '\n' << std::flush;
            continue;
        }
        if (line == "STALL ") {
            std::cout << "BUSY \n" << std::flush;
            Sleep(30000);
        }
        check(line.compare(0, 5, "SEND ") == 0);
        std::cout << "TEXT " << line.substr(5) << '\n' << std::flush;
    }
    return 2;
}

std::wstring expect(HWND window, const std::string& tag) {
    MSG msg{};
    const auto end = GetTickCount64() + 5000;
    while (GetTickCount64() < end) {
        if (PeekMessageW(&msg, window, kMessage, kMessage, PM_REMOVE)) {
            std::unique_ptr<native::Event> event(reinterpret_cast<native::Event*>(msg.lParam));
            check(event->tag == tag);
            return event->data;
        }
        Sleep(1);
    }
    throw std::runtime_error("Timed out waiting for " + tag);
}

// This test executable stands in for setup. It must still run after the
// worker and its child job have exited, with the exact installed directory.
int setup(int argc, wchar_t** argv) {
    const auto root = fs::path(argv[0]).parent_path().parent_path().parent_path()
        .parent_path().parent_path().parent_path();
    if (argc != 5 || std::wstring(argv[1]) != L"/APPUPDATE=1" ||
        std::wstring(argv[3]) != L"/DIR=" + root.wstring()) return 1;
    const std::wstring ready = argv[4];
    if (ready.find(L"/READYEVENT=Local\\TinyStrataUpdate-") != 0) return 3;
    if (std::wstring(argv[2]) == L"/BACKEND=hip") {
        HANDLE event = OpenEventW(EVENT_MODIFY_STATE, FALSE, ready.c_str() + 12);
        if (!event || !SetEvent(event)) return 4;
        CloseHandle(event);
    }
    if (std::wstring(argv[2]) == L"/BACKEND=cuda") return 5; // abandoned before switching
    const auto until = GetTickCount64() + 5000;
    while (!fs::exists(root / "closed")) {
        if (GetTickCount64() >= until) return 2;
        Sleep(10);
    }
    std::wofstream(root / "updated") << argv[2];
    return 0;
}

std::wstring checksum(const fs::path& source) {
    std::ifstream stream(source, std::ios::binary);
    const std::string data((std::istreambuf_iterator<char>(stream)), {});
    BYTE digest[32]{};
    DWORD size = sizeof(digest);
    check(CryptHashCertificate2(BCRYPT_SHA256_ALGORITHM, 0, nullptr,
        reinterpret_cast<const BYTE*>(data.data()), static_cast<DWORD>(data.size()), digest, &size) != FALSE);
    std::wstring result;
    for (auto byte : digest) {
        result += L"0123456789abcdef"[byte >> 4];
        result += L"0123456789abcdef"[byte & 15];
    }
    return result;
}

void requestUpdate(HWND window, native::Worker& worker, const fs::path& root, const std::wstring& backend) {
    const auto dir = root / L"TinyStrata-work/runtime/ui/updates/v1.0.0.1";
    const auto exe = dir / L"TinyStrataUISetup.exe";
    const auto source = root / L"python/python.exe";
    fs::create_directories(dir);
    const auto hash = checksum(source);
    const auto data = L"v1.0.0.1 " + hash + L" " + backend;
    check(!worker.launchUpdate(data));
    if (CreateSymbolicLinkW(exe.c_str(), source.c_str(), SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE)) {
        check(!worker.launchUpdate(data));
        fs::remove(exe);
    }
    fs::copy_file(source, exe);
    for (const auto& version : {L"1.0.0.1", L"v1.2.3", L"v1.2.3.4.5", L"v1.0.0.65536",
                                L"v1.0.0.01", L"v1.0.0.1\\..\\v1.0.0.1", L"v1.0.0.1."})
        check(!worker.launchUpdate(version + data.substr(8)));
    check(!worker.launchUpdate(data + L" /DIR=other"));
    check(!worker.launchUpdate(data + std::wstring(1, L'\0')));
    check(!worker.launchUpdate(L"v1.0.0.1 " + hash + L" cpu"));
    check(!worker.launchUpdate(L"v1.0.0.1 " + hash.substr(1) + L" hip"));
    check(!worker.launchUpdate(L"v1.0.0.1 " + std::wstring(64, L'0') + L" hip"));
    HANDLE writer = CreateFileW(exe.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                nullptr, OPEN_EXISTING, 0, nullptr);
    check(writer != INVALID_HANDLE_VALUE && !worker.launchUpdate(data));
    CloseHandle(writer);
    check(worker.send("UPDATE", data));
    check(worker.launchUpdate(expect(window, "UPDATE")));
    check(!worker.launchUpdate(data)); // no duplicate setup processes
    if (backend == L"sycl") {
        check(worker.pollUpdate() == native::UpdateState::Waiting);
        return; // The owner may close before setup needs to switch.
    }
    const auto until = GetTickCount64() + 5000;
    auto state = worker.pollUpdate();
    while (state == native::UpdateState::Waiting && GetTickCount64() < until) {
        Sleep(10);
        state = worker.pollUpdate();
    }
    if (backend == L"hip") {
        check(state == native::UpdateState::Ready);
    } else {
        check(state == native::UpdateState::Failed);
        check(worker.send("SEND", L"継続") && expect(window, "TEXT") == L"継続");
        check(worker.launchUpdate(L"v1.0.0.1 " + hash + L" sycl")); // retry
    }
}

void checkUpdate(const fs::path& root, const std::wstring& backend) {
    std::ofstream(root / "closed") << "ok";
    const auto until = GetTickCount64() + 5000;
    for (;;) {
        std::wstring received;
        std::wifstream(root / "updated") >> received;
        if (received == L"/BACKEND=" + backend) break;
        check(GetTickCount64() < until);
        Sleep(10);
    }
    fs::remove(root / "closed");
    fs::remove(root / "updated");
    auto dir = root / "TinyStrata-work/runtime/ui/updates/v1.0.0.1";
    std::error_code ec;
    while (!fs::remove(dir / "TinyStrataUISetup.exe", ec)) {
        check(GetTickCount64() < until);
        Sleep(10);
    }
    while (dir != root) {
        check(fs::remove(dir));
        dir = dir.parent_path();
    }
}
} // namespace

int wmain(int argc, wchar_t** argv) {
    if (fs::path(argv[0]).filename() == L"TinyStrataUISetup.exe") return setup(argc, argv);
    if (argc == 2 && std::wstring(argv[1]) == L"--encoder") { Sleep(30000); return 0; }
    if (argc == 4 && std::wstring(argv[1]) == L"-B") return simulate(argv[0]);
    const fs::path root = fs::temp_directory_path() / (L"Native 日本語 " + std::to_wstring(GetCurrentProcessId()));
    check(fs::create_directory(root));
    fs::create_directory(root / "python");
    fs::create_directory(root / "TinyStrata");
    wchar_t binary[MAX_PATH]{};
    check(GetModuleFileNameW(nullptr, binary, MAX_PATH) != 0);
    fs::copy_file(binary, root / "python/python.exe");

    HWND window = CreateWindowW(L"STATIC", L"transport", 0, 0, 0, 0, 0, HWND_MESSAGE,
                                nullptr, GetModuleHandleW(nullptr), nullptr);
    check(window != nullptr);
    native::Worker worker;
    std::wstring error;
    const auto text = std::wstring(100000, L'あ') + L"\n🌏, 中文\r\n";
    for (const std::string test : {"QUIT", "CRASH", "STALL"}) {
        const std::wstring backend = test == "QUIT" ? L"hip" : test == "CRASH" ? L"cuda" : L"sycl";
        check(worker.start(window, kMessage, root.wstring(), error));
        check(!worker.start(window, kMessage, root.wstring(), error));
        expect(window, "READY");
        DWORD pid{};
        std::ifstream(root / "TinyStrata/child.pid") >> pid;
        HANDLE child = OpenProcess(SYNCHRONIZE, FALSE, pid);
        check(child && WaitForSingleObject(child, 0) == WAIT_TIMEOUT);
        check(worker.send("SEND", text) && expect(window, "TEXT") == text);
        requestUpdate(window, worker, root, backend);
        check(worker.send(test));
        if (test == "STALL") {
            expect(window, "BUSY");
            check(worker.send("SEND", text));  // force shutdown with a blocked write
            Sleep(50);
        } else {
            check(expect(window, "EXIT") == (test == "QUIT" ? L"0" : L"79"));
        }
        worker.close();
        checkUpdate(root, backend == L"cuda" ? L"sycl" : backend);
        check(WaitForSingleObject(child, 3000) == WAIT_OBJECT_0);
        CloseHandle(child);
        check(!worker.send("SEND", L"worker is gone"));
        MSG msg{};
        check(!PeekMessageW(&msg, window, kMessage, kMessage, PM_REMOVE));
    }
    DestroyWindow(window);
    fs::remove(root / "TinyStrata/child.pid");
    fs::remove(root / "TinyStrata");
    fs::remove(root / "python/python.exe");
    fs::remove(root / "python");
    fs::remove(root);
}
