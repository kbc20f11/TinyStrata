// TinyStrata's optional, session-only Windows client.
#include "strings.h"
#include "worker.h"
#include <commctrl.h>
#include <dwmapi.h>
#include <richedit.h>
#include <algorithm>
#include <utility>
#include <vector>

namespace {
using std::wstring;
constexpr UINT workerMessage = WM_APP + 11;
constexpr UINT launchMessage = WM_APP + 12;
constexpr UINT_PTR shutdownTimer = 1, streamTimer = 2;
constexpr wchar_t windowClass[] = L"TinyStrata.Win32.Chat";
enum Control { Model = 101, NewChat, Transcript, Prompt, Submit, Retry };
enum class Phase { Starting, Loading, Ready, Thinking, Answer, Cancelling, Closing, Failed, Empty };

struct Palette {
    COLORREF paper, panel, line, ink, soft, accent, onAccent, highlight, danger;
};

bool darkMode() {
    DWORD light = 1, size = sizeof(light);
    RegGetValueW(HKEY_CURRENT_USER, L"Software\\Microsoft\\Windows\\CurrentVersion\\Themes\\Personalize",
                 L"AppsUseLightTheme", RRF_RT_REG_DWORD, nullptr, &light, &size);
    return !light;
}

Palette colors(bool dark) {
    return dark ? Palette{RGB(10,23,19), RGB(18,36,30), RGB(47,72,62), RGB(231,244,238),
                          RGB(157,184,173), RGB(81,228,168), RGB(6,34,24), RGB(30,65,52), RGB(255,153,132)}
                : Palette{RGB(247,250,248), RGB(255,255,255), RGB(205,221,213), RGB(20,44,36),
                          RGB(76,105,93), RGB(9,111,79), RGB(255,255,255), RGB(224,242,234), RGB(172,53,43)};
}

void box(HDC dc, RECT r, COLORREF fill, COLORREF border, int rounding) {
    auto brush = SelectObject(dc, GetStockObject(DC_BRUSH));
    auto pen = SelectObject(dc, GetStockObject(DC_PEN));
    SetDCBrushColor(dc, fill);
    SetDCPenColor(dc, border);
    RoundRect(dc, r.left, r.top, r.right, r.bottom, rounding, rounding);
    SelectObject(dc, pen);
    SelectObject(dc, brush);
}

void label(HDC dc, const wstring& value, RECT r, HFONT font, COLORREF ink,
           UINT flags = DT_CENTER | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS) {
    auto previous = SelectObject(dc, font);
    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, ink);
    DrawTextW(dc, value.c_str(), -1, &r, flags | DT_NOPREFIX);
    SelectObject(dc, previous);
}

struct Window {
    native::Worker worker;
    const native::Labels& tr = native::labels();
    const bool dark = darkMode();
    const Palette c = colors(dark);
    HBRUSH panel = CreateSolidBrush(c.panel);
    HBRUSH paper = CreateSolidBrush(c.paper);
    HWND hwnd{}, model{}, newChat{}, transcript{}, input{}, send{}, retry{};
    HICON logo{};
    HFONT body{}, heading{}, caption{}, medium{};
    RECT compose{};
    int dpi = 96;
    Phase phase = Phase::Starting;
    bool alive = false, composing = false, hasTurns = false;
    wstring selected, detail, pending, lastPrompt;
    std::vector<std::pair<wstring, wstring>> models;

    ~Window() {
        for (auto item : {body, heading, caption, medium}) DeleteObject(item);
        DeleteObject(panel);
        DeleteObject(paper);
    }
    int px(int value) const { return MulDiv(value, dpi, 96); }
    bool generating() const { return phase == Phase::Thinking || phase == Phase::Answer; }
    bool ready() const { return phase == Phase::Ready; }
    bool failed() const { return phase == Phase::Failed || phase == Phase::Empty; }
    wstring modelName() const {
        for (const auto& entry : models) if (entry.first == selected) return entry.second;
        return selected.empty() ? tr.model : selected;
    }
    const wchar_t* status() const {
        switch (phase) {
        case Phase::Ready: return tr.ready;
        case Phase::Thinking: return tr.thinking;
        case Phase::Answer: return tr.generating;
        case Phase::Cancelling: return tr.stopping;
        case Phase::Closing: return tr.closing;
        case Phase::Loading: return tr.loading;
        case Phase::Failed: return tr.failed;
        case Phase::Empty: return tr.empty;
        default: return tr.starting;
        }
    }
    void fonts() {
        auto font = [this](int size, int weight) {
            return CreateFontW(-px(size), 0, 0, 0, weight, FALSE, FALSE, FALSE,
                               DEFAULT_CHARSET, 0, 0, CLEARTYPE_QUALITY, 0, L"Segoe UI");
        };
        auto old = {body, heading, caption, medium};
        body = font(16, FW_NORMAL);
        heading = font(23, FW_SEMIBOLD);
        caption = font(13, FW_NORMAL);
        medium = font(15, FW_SEMIBOLD);
        for (auto child : {model, newChat, input, send, retry})
            SendMessageW(child, WM_SETFONT, WPARAM(child == input ? body : medium), TRUE);
        for (auto previous : old) if (previous) DeleteObject(previous);
    }
    bool create(HWND window) {
        hwnd = window;
        dpi = GetDpiForWindow(hwnd);
        BOOL on = dark;
        DwmSetWindowAttribute(hwnd, 20, &on, sizeof(on));
        auto child = [this](Control id, const wchar_t* type, DWORD style, const wchar_t* title) {
            return CreateWindowExW(0, type, title, WS_CHILD | WS_TABSTOP | style, 0, 0, 0, 0,
                                   hwnd, HMENU(INT_PTR(id)), GetModuleHandleW(nullptr), nullptr);
        };
        model = child(Model, L"BUTTON", BS_OWNERDRAW, tr.model);
        newChat = child(NewChat, L"BUTTON", BS_OWNERDRAW, tr.newChat);
        input = child(Prompt, L"EDIT", ES_MULTILINE | ES_AUTOVSCROLL | ES_WANTRETURN, L"");
        send = child(Submit, L"BUTTON", BS_OWNERDRAW, tr.send);
        retry = child(Retry, L"BUTTON", BS_OWNERDRAW, tr.retry);
        transcript = child(Transcript, MSFTEDIT_CLASS, ES_MULTILINE | ES_READONLY | WS_VSCROLL, L"");
        if (!model || !newChat || !transcript || !input || !send || !retry) return false;
        SendMessageW(transcript, EM_SETBKGNDCOLOR, 0, c.paper);
        SendMessageW(transcript, EM_EXLIMITTEXT, 0, 16 * 1024 * 1024);
        SendMessageW(transcript, EM_SETUNDOLIMIT, 0, 0);
        SendMessageW(input, EM_SETLIMITTEXT, 1024 * 1024, 0);
        SetWindowSubclass(input, inputProc, 1, DWORD_PTR(this));
        fonts();
        refresh();
        PostMessageW(hwnd, launchMessage, 0, 0);
        return true;
    }
    void layout() {
        RECT r{};
        GetClientRect(hwnd, &r);
        int w = r.right, h = r.bottom;
        int inset = std::max(px(24), (w - px(844)) / 2);
        int top = h - px(156);
        compose = {inset, top, w - inset, h - px(36)};
        MoveWindow(model, px(20), px(13), px(196), px(36), TRUE);
        MoveWindow(newChat, w - px(184), px(13), px(164), px(36), TRUE);
        MoveWindow(transcript, inset, px(83), w - 2 * inset, top - px(102), TRUE);
        SendMessageW(transcript, EM_SETMARGINS, EC_RIGHTMARGIN, MAKELPARAM(0, px(12)));
        MoveWindow(input, inset + px(16), top + px(14), w - 2 * inset - px(32), px(51), TRUE);
        MoveWindow(send, compose.right - px(123), compose.bottom - px(47), px(110), px(35), TRUE);
        MoveWindow(retry, (w - px(180)) / 2, (top + px(60)) / 2 + px(72), px(180), px(38), TRUE);
        InvalidateRect(hwnd, nullptr, FALSE);
    }
    void refresh() {
        SetWindowTextW(model, modelName().c_str());
        SetWindowTextW(send, generating() || phase == Phase::Cancelling ? tr.stop : tr.send);
        EnableWindow(model, ready() && models.size() > 1);
        EnableWindow(newChat, ready() && hasTurns);
        EnableWindow(input, ready() || generating());
        EnableWindow(send, generating() || (ready() && GetWindowTextLengthW(input) > 0));
        EnableWindow(retry, !alive);
        for (auto button : {model, newChat, input, send}) ShowWindow(button, SW_SHOWNA);
        ShowWindow(retry, failed() ? SW_SHOWNA : SW_HIDE);
        ShowWindow(transcript, hasTurns && !failed() && phase != Phase::Closing ? SW_SHOWNA : SW_HIDE);
        InvalidateRect(hwnd, nullptr, FALSE);
        if (ready() && GetActiveWindow() == hwnd) SetFocus(input);
    }
    void button(const DRAWITEMSTRUCT& item) const {
        RECT r = item.rcItem;
        HDC dc = item.hDC;
        int id = int(item.CtlID);
        bool primary = id == Submit || id == Retry;
        bool active = !(item.itemState & ODS_DISABLED);
        bool pressed = (item.itemState & ODS_SELECTED) != 0;
        COLORREF fill = primary && active ? (generating() ? c.danger : c.accent) :
                        (pressed || primary) ? c.highlight : c.panel;
        COLORREF ink = primary && active ? c.onAccent : active ? c.ink : c.soft;
        FillRect(dc, &r, id == Submit ? panel : paper);
        box(dc, r, fill, (active && (item.itemState & ODS_FOCUS)) ? c.accent : primary ? fill : c.line, px(14));
        if (pressed) OffsetRect(&r, 0, 1);
        wchar_t text[128]{};
        GetWindowTextW(item.hwndItem, text, 128);
        if (id == Model) {
            RECT mark{r.right-px(36),r.top,r.right-px(8),r.bottom};
            label(dc, L"▾", mark, body, ink);
            r.left += px(15);
            r.right -= px(36);
            label(dc, text, r, medium, ink, DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS);
        } else {
            label(dc, (id == NewChat ? L"＋  " : L"") + wstring(text), r, medium, ink);
        }
        if ((item.itemState & ODS_FOCUS) && !(item.itemState & ODS_NOFOCUSRECT)) {
            r = item.rcItem;
            InflateRect(&r, -px(4), -px(4));
            DrawFocusRect(dc, &r);
        }
    }
    void paint() const {
        PAINTSTRUCT ps{};
        HDC dc = BeginPaint(hwnd, &ps);
        RECT bounds{};
        GetClientRect(hwnd, &bounds);
        int w = bounds.right, center = (compose.top + px(60)) / 2;
        FillRect(dc, &ps.rcPaint, paper);
        RECT rule{0, px(61), w, px(62)};
        SetDCBrushColor(dc, c.line);
        FillRect(dc, &rule, HBRUSH(GetStockObject(DC_BRUSH)));
        label(dc, ready() || generating() || phase == Phase::Cancelling ? status() : L"TinyStrata",
              {px(222),0,w-px(188),px(62)}, caption, ready() ? c.accent : c.soft);
        if (!hasTurns || failed() || phase == Phase::Closing) {
            const int size = px(68);
            RECT mark{(w-size)/2,center-px(92),(w+size)/2,center-px(24)};
            box(dc, mark, RGB(10,48,38), RGB(10,48,38), px(30));
            DrawIconEx(dc, mark.left+px(7), mark.top+px(7), logo, px(54), px(54), 0, nullptr, DI_NORMAL);
            label(dc, ready() ? tr.welcome : status(),
                  {px(20),center-px(12),w-px(20),center+px(26)}, heading, c.ink);
            auto subtitle = failed() ? detail : ready() ? tr.session : selected;
            label(dc, subtitle, {px(32),center+px(32),w-px(32),center+px(70)}, caption, c.soft,
                  DT_CENTER | DT_WORDBREAK | DT_END_ELLIPSIS);
        }
        box(dc, compose, c.panel, GetFocus() == input ? c.accent : c.line, px(24));
        label(dc, tr.enterHint, {compose.left+px(17), compose.bottom-px(47), compose.right-px(131),
               compose.bottom-px(12)}, caption, c.soft, DT_LEFT | DT_VCENTER | DT_SINGLELINE | DT_END_ELLIPSIS);
        if (hasTurns && !failed())
            label(dc, tr.session, {0, compose.bottom, w, bounds.bottom}, caption, c.soft);
        EndPaint(hwnd, &ps);
    }
    // Append only new text. Do not pull the viewport to the end if the reader
    // scrolled up or is selecting an earlier passage for copying.
    void append(const wstring& text, COLORREF color, int size = 12, bool bold = false, bool follow = false) {
        if (text.empty()) return;
        CHARRANGE selection{};
        POINT scroll{};
        SCROLLINFO info{sizeof(info), SIF_ALL};
        SendMessageW(transcript, EM_EXGETSEL, 0, LPARAM(&selection));
        SendMessageW(transcript, EM_GETSCROLLPOS, 0, LPARAM(&scroll));
        if (!GetScrollInfo(transcript, SB_VERT, &info) ||
            (selection.cpMin == selection.cpMax && info.nPos + int(info.nPage) >= info.nMax - px(4))) follow = true;
        SendMessageW(transcript, WM_SETREDRAW, FALSE, 0);
        CHARRANGE end{-1, -1};
        SendMessageW(transcript, EM_EXSETSEL, 0, LPARAM(&end));
        CHARFORMAT2W style{};
        style.cbSize = sizeof(style);
        style.dwMask = CFM_SIZE | CFM_COLOR | CFM_BOLD | CFM_FACE;
        style.dwEffects = bold ? CFE_BOLD : 0;
        style.crTextColor = color;
        style.yHeight = size * 20;
        wcscpy_s(style.szFaceName, L"Segoe UI");
        SendMessageW(transcript, EM_SETCHARFORMAT, SCF_SELECTION, LPARAM(&style));
        SendMessageW(transcript, EM_REPLACESEL, FALSE, LPARAM(text.c_str()));
        if (follow) SendMessageW(transcript, WM_VSCROLL, SB_BOTTOM, 0);
        else {
            SendMessageW(transcript, EM_EXSETSEL, 0, LPARAM(&selection));
            SendMessageW(transcript, EM_SETSCROLLPOS, 0, LPARAM(&scroll));
        }
        SendMessageW(transcript, WM_SETREDRAW, TRUE, 0);
        InvalidateRect(transcript, nullptr, FALSE);
    }
    void flush() {
        KillTimer(hwnd, streamTimer);
        append(pending, c.ink);
        pending.clear();
    }
    void launch() {
        wchar_t path[32768]{};
        GetModuleFileNameW(nullptr, path, ARRAYSIZE(path));
        wstring root(path);
        root.resize(root.find_last_of(L'\\'));
        phase = Phase::Starting;
        detail.clear();
        models.clear();
        selected.clear();
        hasTurns = false;
        SetWindowTextW(transcript, L"");
        alive = worker.start(hwnd, workerMessage, root, detail);
        if (!alive) phase = Phase::Failed;
        refresh();
    }
    void close() {
        if (!alive) {
            DestroyWindow(hwnd);
        } else if (phase != Phase::Closing) {
            phase = Phase::Closing;
            KillTimer(hwnd, streamTimer);
            pending.clear();
            refresh();
            worker.send("QUIT");
            // Allow the HIP engine's 60s grace period and the image encoder's
            // shutdown. Only a stuck private job should ever hit this timer.
            SetTimer(hwnd, shutdownTimer, 80000, nullptr);
        }
    }
    void receive(const native::Event& event) {
        auto& tag = event.tag;
        auto& data = event.data;
        if (tag == "EXIT") {
            worker.close();
            alive = false;
            if (phase == Phase::Closing) {
                DestroyWindow(hwnd);
                return;
            }
            if (!failed()) {
                detail = tr.disconnected;
                phase = Phase::Failed;
            }
        } else if (phase == Phase::Closing) {
            return;
        } else if (tag == "MODEL") {
            auto sep = data.find(L'\t');
            if (sep != wstring::npos) models.emplace_back(data.substr(0,sep), data.substr(sep+1));
            return;
        } else if (tag == "LOADING" || tag == "READY") {
            phase = tag == "READY" ? Phase::Ready : Phase::Loading;
            selected = data;
        } else if (tag == "FATAL" || tag == "BUSY" || tag == "EMPTY") {
            phase = tag == "EMPTY" ? Phase::Empty : Phase::Failed;
            detail = tag == "BUSY" ? tr.busy : tag == "EMPTY" ? tr.emptyHelp : data;
            KillTimer(hwnd, streamTimer);
            pending.clear();
            if (tag == "FATAL") worker.send("QUIT");
        } else if (tag == "TEXT") {
            if (phase == Phase::Thinking) {
                phase = Phase::Answer;
                refresh();
            }
            if (pending.empty()) SetTimer(hwnd, streamTimer, 33, nullptr);
            pending += data;
            return;
        } else if (tag == "ERROR" || tag == "DONE" || tag == "CANCELLED") {
            flush();
            if (tag == "ERROR") {
                hasTurns = true;
                append(L"\r\n" + wstring(tr.error) + L"  " + data, c.danger);
                if (!GetWindowTextLengthW(input)) SetWindowTextW(input, lastPrompt.c_str());
            } else if (tag == "CANCELLED") {
                append(L"\r\n" + wstring(tr.stopped), c.soft, 10);
            } else if (!data.empty()) {
                append(L"\r\n" + data, c.soft, 10);
            }
            lastPrompt.clear();
            phase = Phase::Ready;
        } else return; // THINK is private. Only display its activity and final answer.
        refresh();
    }
    void act(int id) {
        if (id == Retry && failed() && !alive) {
            launch();
        } else if (id == Submit && generating()) {
            worker.send("STOP");
            phase = Phase::Cancelling;
            refresh();
        } else if (!ready()) return;
        else if (id == NewChat && worker.send("NEW")) {
            hasTurns = false;
            SetWindowTextW(transcript, L"");
            SetWindowTextW(input, L"");
            refresh();
        } else if (id == Model && models.size() > 1) {
            HMENU menu = CreatePopupMenu();
            RECT r{};
            GetWindowRect(model, &r);
            for (size_t i=0; i<models.size(); ++i) {
                AppendMenuW(menu, models[i].first == selected ? MF_CHECKED : MF_STRING, i+1, models[i].second.c_str());
            }
            unsigned n = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_NONOTIFY, r.left, r.bottom, 0, hwnd, nullptr);
            DestroyMenu(menu);
            if (n && n <= models.size() && selected != models[n-1].first && ready()) {
                if (worker.send("SELECT", models[n-1].first)) {
                    phase = Phase::Loading;
                    selected = models[n-1].first;
                    refresh();
                }
            }
        } else if (id == Submit) {
            wstring text(GetWindowTextLengthW(input)+1, L'\0');
            text.resize(GetWindowTextW(input, text.data(), int(text.size())));
            if (text.find_first_not_of(L" \r\n\t　") == wstring::npos || !worker.send("SEND", text)) return;
            lastPrompt = text;
            SetWindowTextW(input, L"");
            auto prefix = hasTurns ? L"\r\n\r\n" : L"";
            hasTurns = true;
            phase = Phase::Thinking;
            refresh();
            append(prefix + wstring(tr.you) + L"\r\n", c.soft, 11, true, true);
            append(text + L"\r\n\r\n", c.ink, 12, false, true);
            append(modelName() + L"\r\n", c.accent, 11, true, true);
        }
    }
    static LRESULT CALLBACK inputProc(HWND edit, UINT msg, WPARAM w, LPARAM l, UINT_PTR, DWORD_PTR data) {
        auto& self = *reinterpret_cast<Window*>(data);
        if (msg == WM_IME_STARTCOMPOSITION) self.composing = true;
        if (msg == WM_IME_ENDCOMPOSITION) self.composing = false;
        if (msg == WM_KEYDOWN && w == 'A' && (GetKeyState(VK_CONTROL) < 0)) {
            SendMessageW(edit, EM_SETSEL, 0, -1);
            return 0;
        }
        if (msg == WM_CHAR && w == VK_RETURN && !self.composing && GetKeyState(VK_SHIFT) >= 0) {
            if (self.ready() && !(l & (1 << 30))) self.act(Submit);
            return 0;
        }
        auto result = DefSubclassProc(edit, msg, w, l);
        if (msg == WM_SETTEXT && self.ready())
            EnableWindow(self.send, GetWindowTextLengthW(edit) > 0);
        if (msg == WM_PAINT && !GetWindowTextLengthW(edit) && !self.composing) {
            RECT rect{};
            GetClientRect(edit, &rect);
            auto dc = GetDC(edit);
            label(dc, self.tr.hint, rect, self.body, self.c.soft, DT_SINGLELINE | DT_LEFT);
            ReleaseDC(edit, dc);
        }
        return result;
    }

    static LRESULT CALLBACK procedure(HWND window, UINT msg, WPARAM w, LPARAM l) {
        if (msg == WM_NCCREATE) {
            auto data = reinterpret_cast<CREATESTRUCTW*>(l)->lpCreateParams;
            SetWindowLongPtrW(window, GWLP_USERDATA, LONG_PTR(data));
        }
        auto self = reinterpret_cast<Window*>(GetWindowLongPtrW(window, GWLP_USERDATA));
        if (!self) return DefWindowProcW(window, msg, w, l);
        switch (msg) {
        case WM_CREATE: return self->create(window) ? 0 : -1;
        case launchMessage:
            if (self->phase == Phase::Starting) self->launch();
            return 0;
        case workerMessage: {
            std::unique_ptr<native::Event> item(reinterpret_cast<native::Event*>(l));
            self->receive(*item);
            return 0;
        }
        case WM_COMMAND:
            if (LOWORD(w) == Prompt) {
                if (HIWORD(w) == EN_CHANGE && self->ready())
                    EnableWindow(self->send, GetWindowTextLengthW(self->input) > 0);
                if (HIWORD(w) == EN_SETFOCUS || HIWORD(w) == EN_KILLFOCUS)
                    InvalidateRect(window, &self->compose, FALSE);
            } else if (HIWORD(w) == BN_CLICKED) self->act(LOWORD(w));
            return 0;
        case WM_GETMINMAXINFO: {
            auto mm = reinterpret_cast<MINMAXINFO*>(l);
            mm->ptMinTrackSize = {self->px(640), self->px(520)};
            return 0;
        }
        case WM_DPICHANGED: {
            self->dpi = LOWORD(w);
            self->fonts();
            const auto r = reinterpret_cast<RECT*>(l);
            SetWindowPos(window, nullptr, r->left, r->top, r->right-r->left, r->bottom-r->top,
                         SWP_NOACTIVATE | SWP_NOZORDER);
            return 0;
        }
        case WM_SIZE: if (w != SIZE_MINIMIZED) self->layout(); return 0;
        case WM_ERASEBKGND: return 1;
        case WM_PAINT: self->paint(); return 0;
        case WM_DRAWITEM: self->button(*reinterpret_cast<DRAWITEMSTRUCT*>(l)); return TRUE;
        case WM_CTLCOLORSTATIC:
        case WM_CTLCOLOREDIT:
            if (HWND(l) == self->input) {
                SetTextColor(HDC(w), self->c.ink);
                SetBkColor(HDC(w), self->c.panel);
                return LRESULT(self->panel);
            }
            break;
        case WM_SETFOCUS:
            if (self->ready()) SetFocus(self->input);
            break;
        case WM_TIMER:
            if (w == shutdownTimer) DestroyWindow(window);
            else if (w == streamTimer) self->flush();
            return 0;
        case WM_CLOSE: self->close(); return 0;
        case WM_DESTROY:
            self->worker.close();
            PostQuitMessage(0);
            return 0;
        }
        return DefWindowProcW(window, msg, w, l);
    }
};
} // namespace

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, PWSTR, int show) {
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    if (HWND existing = FindWindowW(windowClass, nullptr)) {
        if (IsIconic(existing)) ShowWindow(existing, SW_RESTORE);
        SetForegroundWindow(existing);
        return 0;
    }
    if (!LoadLibraryExW(L"Msftedit.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) return 1;
    Window app;
    WNDCLASSW wc{};
    wc.lpfnWndProc = Window::procedure;
    wc.hInstance = instance;
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hIcon = app.logo = LoadIconW(instance, MAKEINTRESOURCEW(1));
    wc.lpszClassName = windowClass;
    if (!RegisterClassW(&wc)) return 1;
    RECT work{};
    SystemParametersInfoW(SPI_GETWORKAREA, 0, &work, 0);
    int dpi = GetDpiForSystem();
    int width = std::min(int(work.right-work.left), MulDiv(980, dpi, 96));
    int height = std::min(int(work.bottom-work.top), MulDiv(754, dpi, 96));
    auto window = CreateWindowExW(0, windowClass, L"TinyStrata", WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
                                   (work.left + work.right - width) / 2, (work.top + work.bottom - height) / 2,
                                   width, height, nullptr, nullptr, instance, &app);
    if (!window) return 1;
    ShowWindow(window, show);
    UpdateWindow(window);
    MSG msg{};
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        if (msg.message == WM_KEYDOWN && msg.wParam == VK_TAB) {
            HWND next = GetNextDlgTabItem(window, GetFocus(), GetKeyState(VK_SHIFT) < 0);
            if (next) SetFocus(next);
            continue;
        }
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    return int(msg.wParam);
}
