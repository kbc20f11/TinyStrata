// TinyStrata's optional, session-only Windows client.
#include "library.h"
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
enum Control { Model = 101, NewChat, Transcript, Prompt, Submit, Retry, Manage, Unload, Library, Row = 1000 };
enum class Phase { Starting, Loading, Ready, Thinking, Answer, Cancelling, Closing, Failed, Empty, Unloading, Unloaded };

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
    const native::LibraryLabels& lib = native::libraryLabels();
    const bool dark = darkMode();
    const Palette c = colors(dark);
    HBRUSH panel = CreateSolidBrush(c.panel);
    HBRUSH paper = CreateSolidBrush(c.paper);
    HWND hwnd{}, model{}, newChat{}, transcript{}, input{}, send{}, retry{};
    HWND manage{}, unload{}, library{};
    HICON logo{};
    HFONT body{}, heading{}, caption{}, medium{};
    RECT compose{};
    int dpi = 96;
    Phase phase = Phase::Starting;
    bool alive = false, composing = false, hasTurns = false;
    wstring selected, detail, pending, lastPrompt;
    std::vector<native::ModelEntry> models;
    bool managing = false, libraryPending = false;
    int scrollPos = 0;

    ~Window() {
        for (auto item : {body, heading, caption, medium}) DeleteObject(item);
        DeleteObject(panel);
        DeleteObject(paper);
    }
    int px(int value) const { return MulDiv(value, dpi, 96); }
    bool generating() const { return phase == Phase::Thinking || phase == Phase::Answer; }
    bool ready() const { return phase == Phase::Ready; }
    bool canChoose() const { return ready() || phase == Phase::Unloaded; }
    bool canPick() const {
        return canChoose() && std::any_of(models.begin(), models.end(), [this](const auto& m) {
            return m.installed() && (!ready() || m.id != selected);
        });
    }
    bool failed() const { return phase == Phase::Failed || phase == Phase::Empty; }
    wstring modelName() const {
        for (const auto& entry : models) if (entry.id == selected) return entry.name;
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
        case Phase::Unloading: return lib.unloading;
        case Phase::Unloaded: return lib.unloaded;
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
        for (auto child : {model, newChat, input, send, retry, manage, unload})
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
        manage = child(Manage, L"BUTTON", BS_OWNERDRAW, lib.manage);
        unload = child(Unload, L"BUTTON", BS_OWNERDRAW, lib.unload);
        transcript = child(Transcript, MSFTEDIT_CLASS, ES_MULTILINE | ES_READONLY | WS_VSCROLL, L"");
        if (!model || !newChat || !transcript || !input || !send || !retry || !manage || !unload) return false;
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
        MoveWindow(model, px(16), px(13), std::min(px(196), w - px(496)), px(36), TRUE);
        MoveWindow(newChat, w - px(181), px(13), px(165), px(36), TRUE);
        int margin = std::max(px(18), (w-px(922))/2);
        MoveWindow(manage, managing ? w-margin-px(130) : w-px(319), px(13), px(130), px(36), TRUE);
        MoveWindow(unload, w - px(472), px(13), px(145), px(36), TRUE);
        if (library) {
            MoveWindow(library, 0, px(62), w, h - px(62), TRUE);
            scrollLibrary(scrollPos);
        }
        MoveWindow(transcript, inset, px(83), w - 2 * inset, top - px(102), TRUE);
        SendMessageW(transcript, EM_SETMARGINS, EC_RIGHTMARGIN, MAKELPARAM(0, px(12)));
        MoveWindow(input, inset + px(16), top + px(14), w - 2 * inset - px(32), px(51), TRUE);
        MoveWindow(send, compose.right - px(123), compose.bottom - px(47), px(110), px(35), TRUE);
        MoveWindow(retry, (w - px(226)) / 2, (top + px(60)) / 2 + px(72), px(226), px(38), TRUE);
        InvalidateRect(hwnd, nullptr, FALSE);
    }
    int rowHeight() const {
        RECT r{};
        GetClientRect(hwnd, &r);
        return px(r.right < px(825) ? 110 : 88);
    }
    void scrollLibrary(int position) {
        RECT r{};
        GetClientRect(library, &r);
        int height = rowHeight(), count = int(models.size());
        SCROLLINFO info{sizeof(info), SIF_RANGE | SIF_PAGE | SIF_POS, 0,
                        count * height + px(20) - 1, UINT(r.bottom), position};
        scrollPos = SetScrollInfo(library, SB_VERT, &info, TRUE);
        GetClientRect(library, &r); // account for the newly visible scrollbar
        int right = r.right - std::max(px(34), (int(r.right) - px(890)) / 2);
        for (int i = 0; i < count; ++i) {
            int y = px(10) + i * height - scrollPos + (height - px(34)) / 2;
            MoveWindow(GetDlgItem(library, Row+2*i), right-px(128), y, px(128), px(34), TRUE);
            MoveWindow(GetDlgItem(library, Row+2*i+1), right-px(211), y, px(75), px(34), TRUE);
        }
        InvalidateRect(library, nullptr, FALSE);
    }
    void paintLibrary() const {
        PAINTSTRUCT ps{};
        auto dc = BeginPaint(library, &ps);
        RECT r{};
        GetClientRect(library, &r);
        // Buffer the rows so a progress update never flashes the background.
        auto mem = CreateCompatibleDC(dc);
        auto bitmap = CreateCompatibleBitmap(dc, r.right, r.bottom);
        auto old = SelectObject(mem, bitmap);
        FillRect(mem, &r, paper);
        const int height = rowHeight(), inset = std::max(px(34), (int(r.right) - px(890)) / 2);
        const bool compact = height > px(90);
        constexpr UINT left = DT_LEFT | DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS;
        constexpr UINT right = DT_RIGHT | DT_SINGLELINE | DT_VCENTER | DT_END_ELLIPSIS;
        for (int i = 0; i < int(models.size()); ++i) {
            int y = px(10) + i * height - scrollPos;
            if (y + height < ps.rcPaint.top || y >= ps.rcPaint.bottom) continue;
            const auto& m = models[i];
            bool loaded = m.state == L"loaded";
            int edge = r.right - inset - px(228), bottom = y + height - px(5);
            box(mem, {inset-px(16), y+px(5), r.right-inset+px(16), bottom},
                c.panel, loaded ? c.accent : c.line, px(18));
            int textEnd = compact ? edge : edge - px(166);
            label(mem, m.title(), {inset,y+px(14),textEnd,y+px(39)}, medium, c.ink, left);
            label(mem, native::modelDescription(m.id), {inset,y+px(41),textEnd,y+px(73)},
                  caption, c.soft, DT_LEFT | DT_WORDBREAK | DT_END_ELLIPSIS);
            COLORREF color = m.state == L"failed" ? c.danger : loaded || m.running() ? c.accent : c.soft;
            wstring statusText = m.status(lib);
            if (m.state == L"downloading" && m.total) statusText += L"  " + std::to_wstring(m.percent()) + L"%";
            if (compact) {
                label(mem, statusText + L"     " + m.progress(),
                      {inset,y+px(72),edge,bottom-px(7)}, caption, color, left);
            } else {
                label(mem, statusText, {textEnd,y+px(14),edge,y+px(39)}, caption, color, right);
                label(mem, m.progress(), {textEnd,y+px(39),edge,y+px(63)}, caption, c.soft, right);
            }
            if (m.total && (m.running() || (m.resumable() && m.done))) {
                RECT track{inset,bottom-px(7),edge,bottom-px(4)};
                SetDCBrushColor(mem, c.line);
                FillRect(mem, &track, HBRUSH(GetStockObject(DC_BRUSH)));
                track.right = track.left + MulDiv(track.right - track.left, m.percent(), 100);
                SetDCBrushColor(mem, c.accent);
                FillRect(mem, &track, HBRUSH(GetStockObject(DC_BRUSH)));
            }
        }
        BitBlt(dc, 0, 0, r.right, r.bottom, mem, 0, 0, SRCCOPY);
        SelectObject(mem, old);
        DeleteObject(bitmap);
        DeleteDC(mem);
        EndPaint(library, &ps);
    }
    static LRESULT CALLBACK listProc(HWND list, UINT msg, WPARAM w, LPARAM l, UINT_PTR, DWORD_PTR data) {
        auto& self = *reinterpret_cast<Window*>(data);
        switch (msg) {
        case WM_PAINT: self.paintLibrary(); return 0;
        case WM_ERASEBKGND: return 1;
        case WM_DRAWITEM: self.button(*reinterpret_cast<DRAWITEMSTRUCT*>(l)); return TRUE;
        case WM_COMMAND:
            if (HIWORD(w) == BN_SETFOCUS) {
                int y = (LOWORD(w)-Row)/2 * self.rowHeight() + self.px(10);
                RECT r{};
                GetClientRect(list, &r);
                if (y < self.scrollPos) self.scrollLibrary(y);
                else if (y + self.rowHeight() > self.scrollPos + r.bottom)
                    self.scrollLibrary(y + self.rowHeight() - r.bottom);
            } else if (HIWORD(w) == BN_CLICKED) self.act(LOWORD(w));
            return 0;
        case WM_VSCROLL: {
            SCROLLINFO info{sizeof(info), SIF_ALL};
            GetScrollInfo(list, SB_VERT, &info);
            int at = info.nPos;
            switch (LOWORD(w)) {
            case SB_LINEUP: at -= self.px(32); break;
            case SB_LINEDOWN: at += self.px(32); break;
            case SB_PAGEUP: at -= int(info.nPage); break;
            case SB_PAGEDOWN: at += int(info.nPage); break;
            case SB_THUMBTRACK: case SB_THUMBPOSITION: at = info.nTrackPos; break;
            default: return 0;
            }
            self.scrollLibrary(at);
            return 0;
        }
        }
        return DefSubclassProc(list, msg, w, l);
    }
    bool openLibrary() {
        if (managing || !alive) return false;
        library = CreateWindowExW(WS_EX_CONTROLPARENT, L"STATIC", lib.manage,
            WS_CHILD | WS_CLIPCHILDREN | WS_VSCROLL, 0,0,0,0, hwnd, HMENU(INT_PTR(Library)),
            GetModuleHandleW(nullptr), nullptr);
        if (!library) return false;
        SetWindowSubclass(library, listProc, 1, DWORD_PTR(this));
        scrollPos = 0;
        managing = true;
        for (auto child : {model, newChat, unload, retry, input, transcript, send}) ShowWindow(child, SW_HIDE);
        layout();
        updateLibrary();
        ShowWindow(library, SW_SHOWNA);
        SetFocus(manage);
        worker.send("LIST");
        return true;
    }
    void hideLibrary() {
        if (!library) return;
        managing = false;
        DestroyWindow(library);
        library = nullptr;
        layout();
    }
    void updateLibrary() {
        wstring title = managing ? lib.close : lib.manage;
        if (!managing) {
            for (const auto& m : models)
                if (m.running() && m.total) title += L"  " + std::to_wstring(m.percent()) + L"%";
        }
        SetWindowTextW(manage, title.c_str());
        EnableWindow(manage, managing || (alive && !models.empty() && (canChoose() || generating() || phase == Phase::Empty)));
        if (!managing) return;
        bool created = false;
        for (int i = 0; i < int(models.size()); ++i) {
            const auto& m = models[i];
            bool enabled = m.installed() ? canChoose() : m.canDownload || m.state == L"downloading";
            for (int n : {0, 1}) {
                int id = Row + 2*i + n;
                HWND button = GetDlgItem(library, id);
                if (!button) {
                    button = CreateWindowExW(0, L"BUTTON", nullptr, WS_CHILD | WS_TABSTOP | BS_OWNERDRAW | BS_NOTIFY,
                        0,0,0,0, library, HMENU(INT_PTR(id)), GetModuleHandleW(nullptr), nullptr);
                    created = true;
                }
                const auto value = n ? lib.remove : m.action(lib);
                wchar_t current[100]{};
                GetWindowTextW(button, current, ARRAYSIZE(current));
                if (wcscmp(current, value)) SetWindowTextW(button, value);
                EnableWindow(button, !libraryPending && (n ? m.canDelete && !generating() : enabled));
                ShowWindow(button, n && !m.canDelete ? SW_HIDE : SW_SHOWNA);
            }
        }
        if (created) scrollLibrary(scrollPos);
        else InvalidateRect(library, nullptr, FALSE);
    }
    void refresh() {
        updateLibrary();
        if (managing) return;
        SetWindowTextW(model, modelName().c_str());
        SetWindowTextW(send, generating() || phase == Phase::Cancelling ? tr.stop : tr.send);
        SetWindowTextW(unload, phase == Phase::Unloaded ? lib.reload : lib.unload);
        SetWindowTextW(retry, phase == Phase::Empty ? lib.openManager : tr.retry);
        EnableWindow(model, canPick());
        EnableWindow(unload, canChoose());
        EnableWindow(newChat, canChoose() && hasTurns);
        EnableWindow(input, ready() || generating());
        EnableWindow(send, generating() || (ready() && GetWindowTextLengthW(input) > 0));
        EnableWindow(retry, phase == Phase::Empty ? alive : !alive);
        for (auto button : {model, newChat, input, send, manage}) ShowWindow(button, SW_SHOWNA);
        ShowWindow(unload, selected.empty() || failed() ? SW_HIDE : SW_SHOWNA);
        ShowWindow(retry, failed() ? SW_SHOWNA : SW_HIDE);
        ShowWindow(transcript, hasTurns && !failed() && phase != Phase::Closing ? SW_SHOWNA : SW_HIDE);
        InvalidateRect(hwnd, nullptr, FALSE);
        if (ready() && GetActiveWindow() == hwnd) SetFocus(input);
    }
    void button(const DRAWITEMSTRUCT& item) const {
        RECT r = item.rcItem;
        HDC dc = item.hDC;
        int id = int(item.CtlID);
        bool row = id >= Row;
        bool primary = id == Submit || id == Retry || (row && !(id % 2) &&
                        size_t((id-Row)/2) < models.size() && models[(id-Row)/2].state != L"loaded");
        bool active = !(item.itemState & ODS_DISABLED);
        bool pressed = (item.itemState & ODS_SELECTED) != 0;
        COLORREF fill = primary && active ? (id == Submit && generating() ? c.danger : c.accent) :
                        (pressed || primary) ? c.highlight : c.panel;
        COLORREF ink = primary && active ? c.onAccent : active ? c.ink : c.soft;
        if (row && (id % 2) && active) ink = c.danger;
        FillRect(dc, &r, id == Submit || row ? panel : paper);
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
            label(dc, (id == NewChat ? L"＋  " : L"") + wstring(text), r, row ? caption : medium, ink);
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
        if (managing) {
            int margin = std::max(px(18), (w-px(922))/2);
            label(dc, lib.manage, {margin,0,w-margin-px(136),px(62)}, heading, c.ink, DT_LEFT | DT_VCENTER | DT_SINGLELINE);
            if (w >= px(825) && std::any_of(models.begin(), models.end(), [](const auto& m) { return m.active && m.installed(); }))
                label(dc, lib.activeHint, {margin+px(172),0,w-margin-px(144),px(62)}, caption, c.soft);
            EndPaint(hwnd, &ps);
            return;
        }
        if (w >= px(786) && !failed())
            label(dc, status(), {px(219),0,w-px(479),px(62)}, caption, ready() ? c.accent : c.soft);
        if (!hasTurns || failed() || phase == Phase::Closing) {
            const int size = px(68);
            RECT mark{(w-size)/2,center-px(92),(w+size)/2,center-px(24)};
            box(dc, mark, RGB(10,48,38), RGB(10,48,38), px(30));
            DrawIconEx(dc, mark.left+px(7), mark.top+px(7), logo, px(54), px(54), 0, nullptr, DI_NORMAL);
            label(dc, ready() ? tr.welcome : status(),
                  {px(20),center-px(12),w-px(20),center+px(26)}, heading, c.ink);
            auto subtitle = failed() ? detail : ready() ? tr.session : modelName();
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
        // WM_SETREDRAW(TRUE) makes a hidden child visible again. Streaming
        // continues behind the manager, without drawing over its rows.
        if (!managing) SendMessageW(transcript, WM_SETREDRAW, FALSE, 0);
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
        if (!managing) SendMessageW(transcript, WM_SETREDRAW, TRUE, 0);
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
        hideLibrary();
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
            hideLibrary();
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
        } else if (tag == "CATALOG") {
            auto prior = models.size();
            if (!native::parseCatalog(data, models) || models.empty()) {
                hideLibrary();
                phase = Phase::Failed;
                detail = tr.disconnected;
                worker.send("QUIT");
                refresh();
                return;
            }
            libraryPending = false;
            if (managing && models.size() != prior) {
                hideLibrary();
                openLibrary();
            }
            updateLibrary();
            if (canChoose()) EnableWindow(model, canPick());
            return;
        } else if (tag == "NOTICE") {
            libraryPending = false;
            updateLibrary();
            MessageBoxW(hwnd, data.c_str(), tr.error, MB_OK | MB_ICONWARNING);
            return;
        } else if (tag == "LOADING" || tag == "READY" || tag == "UNLOADED") {
            if (tag == "LOADING") hideLibrary();
            phase = tag == "READY" ? Phase::Ready : tag == "UNLOADED" ? Phase::Unloaded : Phase::Loading;
            selected = data;
        } else if (tag == "FATAL" || tag == "BUSY" || tag == "EMPTY") {
            if (tag != "EMPTY") hideLibrary();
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
            if (managing) worker.send("LIST");
        } else return; // THINK is private. Only display its activity and final answer.
        refresh();
    }
    void choose(const wstring& id) {
        if (worker.send("SELECT", id)) {
            hideLibrary();
            phase = Phase::Loading;
            selected = id;
            refresh();
        }
    }
    void release() {
        if (ready() && worker.send("UNLOAD")) {
            hideLibrary();
            phase = Phase::Unloading;
            refresh();
        }
    }
    void libraryAction(int id) {
        size_t index = (id - Row) / 2;
        if (!managing || libraryPending || index >= models.size()) return;
        // MessageBox pumps the window queue, so retain the exact ID the user confirmed.
        auto item = models[index];
        if (id % 2) {
            if (!item.canDelete || generating()) return;
            auto prompt = item.title() + L"\n\n" + lib.deleteConfirm;
            if (MessageBoxW(hwnd, prompt.c_str(), lib.manage,
                            MB_YESNO | MB_DEFBUTTON2 | MB_ICONWARNING) != IDYES || !managing) return;
            libraryPending = worker.send("DELETE", item.id);
        } else if (item.installed()) {
            if (!canChoose()) return;
            if (ready() && item.id == selected) release();
            else choose(item.id);
            return;
        } else if (item.canDownload || item.state == L"downloading") {
            libraryPending = worker.send(item.canDownload ? "DOWNLOAD" : "PAUSE", item.id);
        }
        updateLibrary();
    }
    void act(int id) {
        if (id >= Row) {
            libraryAction(id);
        } else if (id == Manage || (id == Retry && phase == Phase::Empty)) {
            if (managing) {
                hideLibrary();
                refresh();
            } else openLibrary();
        } else if (id == Retry && failed() && !alive) {
            launch();
        } else if (id == Unload && canChoose()) {
            if (ready()) release();
            else choose(selected);
        } else if (id == Submit && generating()) {
            worker.send("STOP");
            phase = Phase::Cancelling;
            refresh();
        } else if (!canChoose()) return;
        else if (id == NewChat && worker.send("NEW")) {
            hasTurns = false;
            SetWindowTextW(transcript, L"");
            SetWindowTextW(input, L"");
            refresh();
        } else if (id == Model) {
            HMENU menu = CreatePopupMenu();
            RECT r{};
            GetWindowRect(model, &r);
            std::vector<wstring> options;
            for (const auto& item : models) if (item.installed()) {
                options.push_back(item.id);
                AppendMenuW(menu, ready() && item.id == selected ? MF_CHECKED : MF_STRING, options.size(), item.name.c_str());
            }
            unsigned n = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_NONOTIFY, r.left, r.bottom, 0, hwnd, nullptr);
            DestroyMenu(menu);
            if (n && n <= options.size() && canChoose() && (!ready() || selected != options[n-1]))
                choose(options[n-1]);
        } else if (id == Submit && ready()) {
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
        case WM_MOUSEWHEEL:
            if (self->library) self->scrollLibrary(self->scrollPos -
                MulDiv(GET_WHEEL_DELTA_WPARAM(w), self->rowHeight(), WHEEL_DELTA));
            return 0;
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
            if (self->managing) SetFocus(self->manage);
            else if (self->ready()) SetFocus(self->input);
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
        if (app.managing && msg.message == WM_KEYDOWN && msg.wParam == VK_ESCAPE) {
            app.act(Manage);
            continue;
        }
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
