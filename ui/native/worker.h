#pragma once

#include <windows.h>
#include <memory>
#include <string>

namespace native {
struct Event {
    std::string tag;
    std::wstring data;
};

enum class UpdateState { Waiting, Ready, Failed };

// All public calls belong to the window thread. Use a dedicated WM_APP message.
// The message handler takes ownership of the Event* in LPARAM. After sending
// QUIT, wait for EXIT before close() unless the grace period expires.
class Worker {
public:
    Worker();
    ~Worker();
    bool start(HWND window, UINT msg, const std::wstring& root, std::wstring& error);
    bool send(const std::string& tag, const std::wstring& data = {});
    bool launchUpdate(const std::wstring& data);
    UpdateState pollUpdate();
    void close();

private:
    struct Session;
    std::unique_ptr<Session> session_;
};
} // namespace native
