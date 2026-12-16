// Logical engine devices refer to the runtime ordinals discovered before selection.
#pragma once
#include <vector>
#include <utility>

namespace basalt::platform {
class HipDeviceMap {
    bool selected_ = false;
    std::vector<int> devices_;
public:
    void select(std::vector<int> devices) { devices_ = std::move(devices); selected_ = true; }
    bool selected() const { return selected_; }
    int count() const { return static_cast<int>(devices_.size()); }
    int physical(int logical) const {
        if (!selected_) return logical;
        return logical >= 0 && logical < count() ? devices_[logical] : -1;
    }
    int logical(int physical) const {
        if (!selected_) return physical;
        for (int i = 0; i < count(); ++i) if (devices_[i] == physical) return i;
        return -1;
    }
};
// Configured once at startup, before engine worker threads are created.
inline HipDeviceMap hip_device_map;
} // namespace basalt::platform
