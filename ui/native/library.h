#pragma once

#include "strings.h"
#include <algorithm>
#include <array>
#include <string>
#include <vector>

namespace native {

// A single snapshot replaces the menu and the management view together. Only
// the service knows which files belong to a model and may safely be removed.
struct ModelEntry {
    std::wstring id, name, state;
    unsigned long long bytes{}, done{}, total{};
    bool canDownload{}, canDelete{}, active{};

    bool installed() const { return state == L"loaded" || state == L"installed"; }
    bool running() const { return state == L"downloading" || state == L"verifying"; }
    bool resumable() const { return state == L"partial" || state == L"paused" || state == L"failed"; }
    int percent() const { return total ? int(100.0 * (std::min)(total, done) / total) : 0; }

    const wchar_t* status(const LibraryLabels& tr) const {
        if (state == L"loaded") return tr.loaded;
        if (state == L"installed") return tr.installed;
        if (state == L"downloading") return tr.downloading;
        if (state == L"verifying") return tr.verifying;
        if (state == L"partial") return tr.partial;
        if (state == L"paused") return tr.paused;
        if (state == L"failed") return tr.failed;
        return tr.missing;
    }
    const wchar_t* action(const LibraryLabels& tr) const {
        if (state == L"loaded") return tr.unload;
        if (installed()) return tr.load;
        if (state == L"downloading") return tr.pause;
        if (state == L"verifying") return tr.verifying;
        if (state == L"failed") return labels().retry;
        return resumable() ? tr.resume : tr.download;
    }
    std::wstring title() const {
        if (id == L"qwen3.6-35b-a3b" || id == L"qwen4-35b-a3b" || id == L"tiel-coder-35b-a3b")
            return name + L" 35B-A3B";
        if (id == L"clover-35b-a3b-preview") return name + L" 35B-A3B Preview";
        if (id == L"gemma-4-26b-a4b-it") return name + L" 26B-A4B";
        if (id == L"lfm2.5-24b-a2b") return name + L" 24B-A2B";
        return name;
    }
    static std::wstring sizeText(unsigned long long value) {
        if (!value) return L"0 MB";
        wchar_t buf[48]{};
        if (value < 1000000000) swprintf_s(buf, L"%.1f MB", double(value) / 1e6);
        else swprintf_s(buf, L"%.2f GB", double(value) / 1e9);
        return buf;
    }
    std::wstring progress() const {
        if (!total || (!running() && !(resumable() && done))) return sizeText(bytes);
        return sizeText(done) + L" / " + sizeText(total);
    }
};

inline bool parseCatalog(const std::wstring& text, std::vector<ModelEntry>& result) {
    std::vector<ModelEntry> next;
    size_t pos = 0;
    while (pos < text.size()) {
        std::array<std::wstring, 9> fields;
        for (size_t i = 0; i < fields.size(); ++i) {
            size_t end = text.find_first_of(L"\t\n", pos);
            bool last = end == std::wstring::npos || text[end] == L'\n';
            if (last != (i + 1 == fields.size())) return false;
            fields[i] = text.substr(pos, end - pos);
            pos = end == std::wstring::npos ? text.size() : end + 1;
        }
        if (fields[0].empty() || fields[1].empty() || next.size() >= 256) return false;
        for (int i : {3, 4, 8})
            if (fields[i].empty() || fields[i].size() > 19 ||
                fields[i].find_first_not_of(L"0123456789") != std::wstring::npos) return false;
        for (int i : {5, 6, 7}) if (fields[i] != L"1" && fields[i] != L"0") return false;
        next.push_back({fields[0], fields[1], fields[2], _wcstoui64(fields[3].c_str(), nullptr, 10),
                        _wcstoui64(fields[4].c_str(), nullptr, 10), _wcstoui64(fields[8].c_str(), nullptr, 10),
                        fields[5] == L"1", fields[6] == L"1", fields[7] == L"1"});
    }
    result.swap(next);
    return true;
}

} // namespace native
