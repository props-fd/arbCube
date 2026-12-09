// Recover the sticker state at one recorded decision of every demonstration.
// Action codes 0..11 are in face/turn order; each inverse gather is supplied
// by the side-specific 3D simulator, as is the complete solved sticker row.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

extern "C" int replay_decisions(
    int rows, int stickers, const std::uint8_t* solved,
    const std::int16_t* inverse_gathers, const std::int32_t* offsets,
    const std::uint8_t* words, const std::int32_t* positions,
    const std::uint8_t* native_starts, std::uint8_t* selected) {
    std::vector<std::uint8_t> current(stickers), previous(stickers);
    for (int r = 0; r < rows; ++r) {
        std::copy(solved, solved + stickers, current.begin());
        int decision = offsets[r] + positions[r];
        int stop = native_starts ? offsets[r] : decision;
        for (int j = offsets[r + 1] - 1; j >= stop; --j) {
            const auto* indices = inverse_gathers + stickers * words[j];
            for (int s = 0; s < stickers; ++s) previous[s] = current[indices[s]];
            current.swap(previous);
            if (j == decision) {
                std::copy(current.begin(), current.end(), selected + r * stickers);
            }
        }
        if (native_starts && std::memcmp(current.data(), native_starts + r * stickers, stickers))
            return r;
    }
    return -1;
}
