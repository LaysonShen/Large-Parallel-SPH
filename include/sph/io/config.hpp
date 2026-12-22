#pragma once

#include <algorithm>
#include <cctype>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "sph/core/types.hpp"
#include "sph/core/vec3.hpp"

namespace sph {
namespace io {

namespace detail {

inline std::string trim(const std::string& s) {
    const std::string ws = " \t\r\n";
    const std::size_t first = s.find_first_not_of(ws);
    if (first == std::string::npos) return std::string();
    const std::size_t last = s.find_last_not_of(ws);
    return s.substr(first, last - first + 1);
}

inline std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}

} // namespace detail

// Tiny INI-like configuration:
//
//   [domain]
//   lower = 0 0 0
//   periodic = 1 0 0
//
// Section names are prefixed with a dot (domain.lower).  `#` and `//` start
// comments.  Values are kept as strings and parsed on demand.
class Config {
public:
    Config() = default;

    static Config from_file(const std::string& path) {
        std::ifstream in(path.c_str());
        if (!in) throw std::runtime_error("cannot open configuration file: " + path);
        Config cfg = parse(in);
        cfg.source_path_ = path;
        return cfg;
    }

    std::string source_directory() const {
        const std::size_t slash = source_path_.find_last_of("/\\");
        return slash == std::string::npos ? std::string()
                                         : source_path_.substr(0, slash + 1);
    }

    std::string resolve_path(const std::string& value) const {
        if (value.empty() || source_path_.empty()) return value;
        if (value[0] == '/' || value[0] == '\\' ||
            (value.size() > 1 && value[1] == ':')) {
            return value;
        }
        return source_directory() + value;
    }

    static Config parse(std::istream& in) {
        Config cfg;
        std::string line;
        std::string section;

        while (std::getline(in, line)) {
            const std::size_t hash = line.find('#');
            if (hash != std::string::npos) line.erase(hash);
            const std::size_t slash = line.find("//");
            if (slash != std::string::npos) line.erase(slash);

            line = detail::trim(line);
            if (line.empty()) continue;

            if (line.front() == '[' && line.back() == ']') {
                section = detail::trim(line.substr(1, line.size() - 2));
                continue;
            }

            const std::size_t eq = line.find('=');
            if (eq == std::string::npos) {
                throw std::runtime_error("invalid configuration line: " + line);
            }

            std::string key = detail::trim(line.substr(0, eq));
            const std::string value = detail::trim(line.substr(eq + 1));
            if (!section.empty()) key = section + "." + key;
            cfg.values_[key] = value;
        }
        return cfg;
    }

    bool has(const std::string& key) const {
        return values_.find(key) != values_.end();
    }

    std::string string(const std::string& key, const std::string& fallback) const {
        const auto it = values_.find(key);
        return it == values_.end() ? fallback : it->second;
    }

    Real real(const std::string& key, Real fallback) const {
        const auto it = values_.find(key);
        if (it == values_.end()) return fallback;
        std::istringstream ss(it->second);
        Real v = Real(0);
        if (!(ss >> v)) throw std::runtime_error("expected a number for '" + key + "'");
        return v;
    }

    int integer(const std::string& key, int fallback) const {
        const auto it = values_.find(key);
        if (it == values_.end()) return fallback;
        std::istringstream ss(it->second);
        int v = 0;
        if (!(ss >> v)) throw std::runtime_error("expected an integer for '" + key + "'");
        return v;
    }

    bool boolean(const std::string& key, bool fallback) const {
        const auto it = values_.find(key);
        if (it == values_.end()) return fallback;
        const std::string v = detail::lower(detail::trim(it->second));
        if (v == "1" || v == "true" || v == "yes" || v == "on") return true;
        if (v == "0" || v == "false" || v == "no" || v == "off") return false;
        throw std::runtime_error("expected a boolean for '" + key + "'");
    }

    Vec3 vec3(const std::string& key, const Vec3& fallback) const {
        const auto it = values_.find(key);
        if (it == values_.end()) return fallback;
        std::istringstream ss(it->second);
        std::vector<Real> v;
        Real x = Real(0);
        while (ss >> x) v.push_back(x);
        if (v.empty() || v.size() > 3) {
            throw std::runtime_error("expected 1 to 3 numbers for '" + key + "'");
        }
        Vec3 result = fallback;
        result.x = v[0];
        if (v.size() > 1) result.y = v[1];
        if (v.size() > 2) result.z = v[2];
        return result;
    }

    Vec3i vec3i(const std::string& key, const Vec3i& fallback) const {
        const auto it = values_.find(key);
        if (it == values_.end()) return fallback;
        std::istringstream ss(it->second);
        std::vector<int> v;
        int x = 0;
        while (ss >> x) v.push_back(x);
        if (v.empty() || v.size() > 3) {
            throw std::runtime_error("expected 1 to 3 integers for '" + key + "'");
        }
        Vec3i result = fallback;
        result.x = v[0];
        if (v.size() > 1) result.y = v[1];
        if (v.size() > 2) result.z = v[2];
        return result;
    }

    const std::map<std::string, std::string>& values() const { return values_; }

private:
    std::map<std::string, std::string> values_;
    std::string source_path_;
};

} // namespace io
} // namespace sph

