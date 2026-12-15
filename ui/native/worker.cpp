#include "worker.h"

#include <wincrypt.h>
#include <bcrypt.h>
#include <atomic>
#include <deque>
#include <mutex>
#include <string_view>
#include <thread>
#include <vector>

#pragma comment(lib, "crypt32.lib")
#pragma comment(lib, "bcrypt.lib")

namespace native {
namespace {
constexpr size_t kLineLimit = 16 * 1024 * 1024;

struct Handle {
    HANDLE value{};
    Handle() = default;
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
    void reset() {
        if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value);
        value = nullptr;
    }
    ~Handle() { reset(); }
};

// Only a version, a digest and a backend can cross the worker pipe.
bool updateVersion(std::wstring_view version) {
    if (version.size() < 8 || version.size() > 24 || version.front() != L'v') return false;
    size_t pos = 1;
    for (int part = 0; part < 4; ++part) {
        if (part && (pos == version.size() || version[pos++] != L'.')) return false;
        const size_t start = pos;
        unsigned value = 0;
        while (pos < version.size() && version[pos] >= L'0' && version[pos] <= L'9') {
            value = value * 10 + (version[pos++] - L'0');
            if (value > 65535) return false;
        }
        if (pos == start || (pos > start + 1 && version[start] == L'0')) return false;
    }
    return pos == version.size();
}

bool matchesDigest(HANDLE file, std::wstring_view expected) {
    BCRYPT_HASH_HANDLE hash{};
    if (BCryptCreateHash(BCRYPT_SHA256_ALG_HANDLE, &hash, nullptr, 0, nullptr, 0, 0) < 0) return false;
    BYTE bytes[65536], digest[32];
    DWORD count{};
    bool ok = false;
    while (ReadFile(file, bytes, sizeof(bytes), &count, nullptr)) {
        if (!count) {
            ok = BCryptFinishHash(hash, digest, sizeof(digest), 0) >= 0;
            break;
        }
        if (BCryptHashData(hash, bytes, count, 0) < 0) break;
    }
    BCryptDestroyHash(hash);
    if (!ok) return false;
    constexpr wchar_t hex[] = L"0123456789abcdef";
    size_t index = 0;
    for (BYTE byte : digest) {
        if (expected[index++] != hex[byte >> 4] || expected[index++] != hex[byte & 15]) return false;
    }
    return true;
}

std::wstring systemMessage(DWORD code) {
    wchar_t detail[512]{};
    FormatMessageW(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, nullptr,
                   code, MAKELANGID(LANG_JAPANESE, SUBLANG_DEFAULT), detail, 512, nullptr);
    return L"TinyStrataの起動プロセスでエラーが発生しました（Windowsエラー " +
           std::to_wstring(code) + L"）。\n" + detail;
}

bool encode(std::string& line, const std::wstring& data) {
    if (line.empty() || line.size() > 32 || line.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ_") != std::string::npos)
        return false;
    line += ' ';
    if (!data.empty()) {
        if (data.size() > kLineLimit) return false;
        const int length = static_cast<int>(data.size());
        const int size = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, data.data(), length, nullptr, 0, nullptr, nullptr);
        if (!size || line.size() + 4 * ((size + 2) / 3) > kLineLimit) return false;
        std::string bytes(size, '\0');
        if (!WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, data.data(), length, bytes.data(), size, nullptr, nullptr))
            return false;
        DWORD count = 4 * ((size + 2) / 3) + 1;
        const size_t start = line.size();
        line.resize(start + count);
        if (!CryptBinaryToStringA(reinterpret_cast<const BYTE*>(bytes.data()), size,
                                  CRYPT_STRING_BASE64 | CRYPT_STRING_NOCRLF, line.data() + start, &count))
            return false;
        line.resize(start + count);
    }
    line += '\n';
    return true;
}

bool decode(const std::string& line, Event& event) {
    const size_t split = line.find(' ');
    event.tag = line.substr(0, split);
    if (event.tag.empty() || event.tag == "EXIT" || event.tag.size() > 32 ||
        event.tag.find_first_not_of("ABCDEFGHIJKLMNOPQRSTUVWXYZ_") != std::string::npos)
        return false;
    if (split == std::string::npos || split + 1 == line.size()) return true;
    DWORD size = static_cast<DWORD>(line.size() - split - 1);
    std::vector<BYTE> bytes(size);
    if (!CryptStringToBinaryA(line.data() + split + 1, size, CRYPT_STRING_BASE64 | CRYPT_STRING_STRICT,
                              bytes.data(), &size, nullptr, nullptr))
        return false;
    event.data.resize(size);
    int chars = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, reinterpret_cast<char*>(bytes.data()),
                                    size, event.data.data(), size);
    if (!chars) return false;
    event.data.resize(chars);
    return true;
}
} // namespace

struct Worker::Session {
    HWND window;
    UINT msg;
    std::wstring installRoot;
    Handle job, process, input, output, pending;
    Handle updater, updateReady;
    std::thread writer, reader;
    std::atomic<bool> stopping{false};
    std::mutex mutex;
    std::deque<std::string> commands;

    Session(HWND window_, UINT msg_) : window(window_), msg(msg_) {}

    ~Session() {
        stopping = true;
        // Ordinarily the worker has already cancelled generation and unloaded
        // both engines. A timed-out worker may still be blocked on a pipe.
        if (process.value) TerminateJobObject(job.value, ERROR_CANCELLED);
        if (pending.value) SetEvent(pending.value);
        if (reader.joinable()) reader.join();
        if (writer.joinable()) writer.join();
        MSG queued;
        while (PeekMessageW(&queued, window, msg, msg, PM_REMOVE))
            delete reinterpret_cast<Event*>(queued.lParam);
    }

    DWORD launch(const std::wstring& root) {
        installRoot = root;
        job.value = CreateJobObjectW(nullptr, nullptr);
        if (!job.value) return GetLastError();
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};
        limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        if (!SetInformationJobObject(job.value, JobObjectExtendedLimitInformation, &limits, sizeof(limits)))
            return GetLastError();
        pending.value = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!pending.value) return GetLastError();

        SECURITY_ATTRIBUTES inherit{sizeof(SECURITY_ATTRIBUTES), nullptr, TRUE};
        Handle childIn, childOut, log;
        if (!CreatePipe(&childIn.value, &input.value, &inherit, 0) ||
            !CreatePipe(&output.value, &childOut.value, &inherit, 0) ||
            !SetHandleInformation(input.value, HANDLE_FLAG_INHERIT, 0) ||
            !SetHandleInformation(output.value, HANDLE_FLAG_INHERIT, 0))
            return GetLastError();
        const auto logPath = root + L"\\TinyStrata-work\\runtime\\native.stderr.log";
        log.value = CreateFileW(logPath.c_str(), FILE_APPEND_DATA, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                &inherit, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (log.value == INVALID_HANDLE_VALUE)
            log.value = CreateFileW(L"NUL", GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                    &inherit, OPEN_EXISTING, 0, nullptr);
        if (log.value == INVALID_HANDLE_VALUE) return GetLastError();

        const auto app = root + L"\\TinyStrata";
        const auto python = root + L"\\python\\python.exe";
        auto command = L"\"" + python + L"\" -B -u \"" + app + L"\\ui\\native\\desktop.py\"";
        STARTUPINFOEXW startup{};
        startup.StartupInfo.cb = sizeof(startup);
        startup.StartupInfo.dwFlags = STARTF_USESTDHANDLES;
        startup.StartupInfo.hStdInput = childIn.value;
        startup.StartupInfo.hStdOutput = childOut.value;
        startup.StartupInfo.hStdError = log.value;
        HANDLE inheritOnly[] = {childIn.value, childOut.value, log.value};
        SIZE_T size = 0;
        InitializeProcThreadAttributeList(nullptr, 2, 0, &size);
        std::vector<BYTE> buffer(size);
        startup.lpAttributeList = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(buffer.data());
        if (!InitializeProcThreadAttributeList(startup.lpAttributeList, 2, 0, &size)) return GetLastError();
        PROCESS_INFORMATION pi{};
        // Assign the job atomically on creation. Even a crash of the desktop
        // between CreateProcess and ResumeThread cannot leave an orphan behind.
        const bool launched =
            UpdateProcThreadAttribute(startup.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST,
                                      inheritOnly, sizeof(inheritOnly), nullptr, nullptr) &&
            UpdateProcThreadAttribute(startup.lpAttributeList, 0, PROC_THREAD_ATTRIBUTE_JOB_LIST,
                                      &job.value, sizeof(job.value), nullptr, nullptr) &&
            CreateProcessW(python.c_str(), command.data(), nullptr, nullptr, TRUE,
                           EXTENDED_STARTUPINFO_PRESENT | CREATE_SUSPENDED | CREATE_NO_WINDOW,
                           nullptr, app.c_str(), &startup.StartupInfo, &pi);
        const DWORD error = launched ? ERROR_SUCCESS : GetLastError();
        DeleteProcThreadAttributeList(startup.lpAttributeList);
        if (!launched) return error;
        process.value = pi.hProcess;
        Handle primary;
        primary.value = pi.hThread;
        if (ResumeThread(primary.value) == DWORD(-1)) return GetLastError();
        return ERROR_SUCCESS;
    }

    void post(Event event) {
        auto item = std::make_unique<Event>(std::move(event));
        while (!stopping) {
            if (PostMessageW(window, msg, 0, reinterpret_cast<LPARAM>(item.get()))) {
                item.release();
                return;
            }
            if (GetLastError() != ERROR_NOT_ENOUGH_QUOTA) return;
            Sleep(10);
        }
    }

    void readLoop() {
        char chunk[8192];
        DWORD count{};
        std::string line;
        bool invalid = false;
        while (!stopping && ReadFile(output.value, chunk, sizeof(chunk), &count, nullptr) && count) {
            if (invalid) continue;  // Drain any trailing output after a protocol error.
            for (DWORD i = 0; i < count && !stopping; ++i) {
                if (chunk[i] == '\n') {
                    Event event;
                    if (!line.empty() && line.back() == '\r') line.pop_back();
                    if (!decode(line, event)) {
                        post({"FATAL", systemMessage(ERROR_INVALID_DATA)});
                        invalid = true;
                        break;
                    }
                    post(std::move(event));
                    line.clear();
                } else if (line.size() < kLineLimit) {
                    line += chunk[i];
                } else {
                    post({"FATAL", systemMessage(ERROR_BUFFER_OVERFLOW)});
                    invalid = true;
                    break;
                }
            }
        }
        WaitForSingleObject(process.value, INFINITE);
        writer.join(); // EXIT is the last event, even if a write was in flight.
        DWORD code{};
        GetExitCodeProcess(process.value, &code);
        post({"EXIT", std::to_wstring(code)});
    }

    void writeLoop() {
        HANDLE handles[] = {process.value, pending.value};
        while (!stopping) {
            if (WaitForMultipleObjects(2, handles, FALSE, INFINITE) == WAIT_OBJECT_0) {
                // A crashed worker may have left a descendant holding stdout.
                TerminateJobObject(job.value, ERROR_CANCELLED);
                return;
            }
            std::deque<std::string> batch;
            {
                std::lock_guard<std::mutex> lock(mutex);
                batch.swap(commands);
            }
            for (const auto& line : batch) {
                if (stopping) return;
                DWORD written;
                if (!WriteFile(input.value, line.data(), static_cast<DWORD>(line.size()), &written, nullptr)
                    || written != line.size()) {
                    if (WaitForSingleObject(process.value, 100) == WAIT_TIMEOUT)
                        post({"FATAL", systemMessage(ERROR_BROKEN_PIPE)});
                    return;
                }
            }
        }
    }
};

Worker::Worker() = default;
Worker::~Worker() = default;

bool Worker::start(HWND window, UINT msg, const std::wstring& root, std::wstring& error) {
    if (session_) {
        error = systemMessage(ERROR_ALREADY_INITIALIZED);
        return false;
    }
    auto session = std::make_unique<Session>(window, msg);
    if (DWORD code = session->launch(root)) {
        error = systemMessage(code);
        return false;
    }
    try {
        session->writer = std::thread(&Session::writeLoop, session.get());
        session->reader = std::thread(&Session::readLoop, session.get());
    } catch (const std::system_error&) {
        error = systemMessage(ERROR_NO_SYSTEM_RESOURCES);
        return false;
    }
    session_ = std::move(session);
    return true;
}

bool Worker::send(const std::string& tag, const std::wstring& data) {
    if (!session_ || WaitForSingleObject(session_->process.value, 0) != WAIT_TIMEOUT) return false;
    std::string line = tag;
    if (!encode(line, data)) return false;
    {
        std::lock_guard<std::mutex> lock(session_->mutex);
        session_->commands.emplace_back(std::move(line));
    }
    return SetEvent(session_->pending.value) != 0;
}

bool Worker::launchUpdate(const std::wstring& data) {
    if (!session_ || session_->updater.value || WaitForSingleObject(session_->process.value, 0) != WAIT_TIMEOUT ||
        data.size() > 94)
        return false;
    const auto split = data.find(L' ');
    if (split == std::wstring::npos || data.size() <= split + 66 || data[split + 65] != L' ') return false;
    const auto version = data.substr(0, split);
    const auto digest = data.substr(split + 1, 64);
    const auto backend = data.substr(split + 66);
    if (!updateVersion(version) || digest.find_first_not_of(L"0123456789abcdef") != std::wstring::npos ||
        (backend != L"cuda" && backend != L"hip" && backend != L"sycl")) return false;

    const auto& root = session_->installRoot;
    if (root.size() <= 3 || root.compare(1, 2, L":\\") != 0) return false;
    const auto folder = root + L"\\TinyStrata-work\\runtime\\ui\\updates\\" + version;
    const auto path = folder + L"\\TinyStrataUISetup.exe";
    // Pin every directory and the executable through CreateProcessW. Do not
    // follow junctions or permit replacing the file after verification.
    std::deque<Handle> locks;
    for (size_t end = 3; ; ++end) {
        end = path.find(L'\\', end);
        const bool file = end == std::wstring::npos;
        auto& handle = locks.emplace_back();
        handle.value = CreateFileW(path.substr(0, end).c_str(), file ? GENERIC_READ : FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS, nullptr);
        BY_HANDLE_FILE_INFORMATION info{};
        if (handle.value == INVALID_HANDLE_VALUE || !GetFileInformationByHandle(handle.value, &info) ||
            (info.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT) ||
            bool(info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) == file) return false;
        if (file) break;
    }
    if (!matchesDigest(locks.back().value, digest)) return false;
    const auto name = L"Local\\TinyStrataUpdate-" + std::to_wstring(GetCurrentProcessId()) + L"-" +
                      std::to_wstring(GetTickCount64());
    Handle ready;
    ready.value = CreateEventW(nullptr, TRUE, FALSE, name.c_str());
    if (!ready.value || GetLastError() == ERROR_ALREADY_EXISTS) return false;
    auto command = L"\"" + path + L"\" /APPUPDATE=1 /BACKEND=" + backend +
                   L" /DIR=\"" + root + L"\" /READYEVENT=\"" + name + L"\"";
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION pi{};
    // Launch from the host, outside the job that ends with the old desktop.
    if (!CreateProcessW(path.c_str(), command.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW,
                        nullptr, folder.c_str(), &startup, &pi)) return false;
    CloseHandle(pi.hThread);
    session_->updater.value = pi.hProcess;
    std::swap(ready.value, session_->updateReady.value);
    return true;
}

UpdateState Worker::pollUpdate() {
    if (!session_ || !session_->updater.value) return UpdateState::Failed;
    // Setup signals only after staging and verifying the new payload. A
    // cancelled or failed installer exits without asking the desktop to quit.
    HANDLE handles[]{session_->updateReady.value, session_->updater.value};
    const DWORD state = WaitForMultipleObjects(2, handles, FALSE, 0);
    if (state == WAIT_TIMEOUT) return UpdateState::Waiting;
    session_->updater.reset();
    session_->updateReady.reset();
    return state == WAIT_OBJECT_0 ? UpdateState::Ready : UpdateState::Failed;
}

void Worker::close() {
    session_.reset();
}
} // namespace native
