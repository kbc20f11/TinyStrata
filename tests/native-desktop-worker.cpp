// Windows CPU-only process lifetime test. Run in a Visual Studio developer shell:
// cl /std:c++17 /EHsc /utf-8 /W4 tests/native-desktop-worker.cpp ui/native/worker.cpp
// native-desktop-worker.exe
#include "../ui/native/worker.h"
#include "../ui/native/library.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <fcntl.h>
#include <io.h>

#pragma comment(lib, "user32.lib")

namespace {
namespace fs = std::filesystem;
constexpr UINT kMessage = WM_APP + 1;

void check(bool ok) {
    if (!ok) throw std::runtime_error("Native desktop worker test failed");
}

void catalog() {
    std::vector<native::ModelEntry> rows;
    check(native::parseCatalog(
        L"qwen4-35b-a3b\tQwen4\tloaded\t29634525248\t0\t0\t0\t1\t29634525248\n"
        L"inkling-2-mini\tInkling 2 Mini\tpaused\t12300000000\t6150000000\t1\t1\t0\t12300000000", rows));
    check(rows.size() == 2 && rows[0].installed() && !rows[1].installed());
    check(rows[0].active && !rows[0].canDelete && rows[0].progress() == L"29.63 GB");
    check(rows[1].canDelete && rows[1].canDownload && rows[1].percent() == 50);
    const auto& ja = native::libraryLabels(LANG_JAPANESE);
    check(rows[1].action(ja) == ja.resume && rows[0].action(ja) == ja.unload);
    rows[1].state = L"downloading";
    check(rows[1].running() && rows[1].action(ja) == ja.pause);
    check(!native::parseCatalog(L"broken\tentry", rows) && rows.size() == 2);
    check(!native::parseCatalog(L"id\tname\tmissing\t-2\t0\t1\t1\t0\t12", rows));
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
} // namespace

int wmain(int argc, wchar_t** argv) {
    if (argc == 2 && std::wstring(argv[1]) == L"--encoder") { Sleep(30000); return 0; }
    if (argc == 4 && std::wstring(argv[1]) == L"-B") return simulate(argv[0]);
    catalog();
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
        check(worker.start(window, kMessage, root.wstring(), error));
        check(!worker.start(window, kMessage, root.wstring(), error));
        expect(window, "READY");
        DWORD pid{};
        std::ifstream(root / "TinyStrata/child.pid") >> pid;
        HANDLE child = OpenProcess(SYNCHRONIZE, FALSE, pid);
        check(child && WaitForSingleObject(child, 0) == WAIT_TIMEOUT);
        check(worker.send("SEND", text) && expect(window, "TEXT") == text);
        check(worker.send(test));
        if (test == "STALL") {
            expect(window, "BUSY");
            check(worker.send("SEND", text));  // force shutdown with a blocked write
            Sleep(50);
        } else {
            check(expect(window, "EXIT") == (test == "QUIT" ? L"0" : L"79"));
        }
        worker.close();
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
