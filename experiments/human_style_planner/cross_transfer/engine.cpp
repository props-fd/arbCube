// Exact half-turn-metric search on the five target edges and one corner.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

using Group = std::array<int, 4>;
constexpr int radix = 24;
constexpr int key_count = radix * radix * radix * radix;
static std::array<std::array<std::array<int, radix>, 18>, 6> turns;
static std::vector<Group> groups;
static std::vector<std::vector<uint8_t>> distances;

static int pattern_key(const int* state, const Group& pieces) {
    int key = 0;
    for (int piece : pieces) key = radix * key + state[piece];
    return key;
}

static std::vector<uint8_t> make_table(const Group& pieces, const int* goal) {
    std::vector<uint8_t> result(key_count, 255);
    std::vector<int> queue = {pattern_key(goal, pieces)};
    result[queue.front()] = 0;
    for (size_t head = 0; head < queue.size(); head++) {
        int key = queue[head];
        int next_distance = result[key] + 1;
        Group digits = {key / (radix * radix * radix), key / (radix * radix) % radix,
                        key / radix % radix, key % radix};
        for (int turn = 0; turn < 18; turn++) {
            int child = 0;
            for (int j = 0; j < 4; j++) {
                child = radix * child + turns[pieces[j]][turn][digits[j]];
            }
            if (result[child] == 255) {
                result[child] = next_distance;
                queue.push_back(child);
            }
        }
    }
    return result;
}

extern "C" void setup(const int* moves, const int* goal) {
    groups.clear();
    distances.clear();
    for (int piece = 0; piece < 6; piece++)
        for (int turn = 0; turn < 18; turn++)
            for (int pos = 0; pos < radix; pos++)
                turns[piece][turn][pos] = moves[(piece * 18 + turn) * radix + pos];

    // Lexicographic combination order agrees with Python itertools.combinations.
    for (int a = 0; a < 3; a++)
        for (int b = a + 1; b < 4; b++)
            for (int c = b + 1; c < 5; c++)
                for (int d = c + 1; d < 6; d++) {
                    groups.push_back({a, b, c, d});
                    distances.push_back(make_table(groups.back(), goal));
                }
}

static int lower_bound(const int* state) {
    int bound = 0;
    for (size_t i = 0; i < groups.size(); i++)
        bound = std::max(bound, int(distances[i][pattern_key(state, groups[i])]));
    return bound;
}

static void apply_move(const int* state, int turn, int* result) {
    for (int j = 0; j < 6; j++) result[j] = turns[j][turn][state[j]];
}

extern "C" void features(const int* states, int count, uint8_t* output) {
    for (int i = 0; i < count; i++) {
        for (int turn = 0; turn <= 18; turn++) {
            const int* state = states + 6 * i;
            int child[6];
            if (turn < 18) {
                apply_move(state, turn, child);
                state = child;
            }
            for (size_t j = 0; j < groups.size(); j++)
                *output++ = distances[j][pattern_key(state, groups[j])];
        }
    }
}

static bool reachable(const int* state, int remaining, int previous_face, uint64_t& expanded) {
    int bound = lower_bound(state);
    if (bound > remaining) return false;
    if (bound == 0) return true;
    expanded++;
    for (int turn = 0; turn < 18; turn++) {
        int face = turn / 3;
        // Adjacent turns of one face combine. Opposite faces commute.
        if (face == previous_face || (previous_face >= 3 && face == previous_face - 3)) continue;
        int child[6];
        apply_move(state, turn, child);
        if (reachable(child, remaining - 1, face, expanded)) return true;
    }
    return false;
}

extern "C" int labels(const int* state, uint8_t* optimal, uint64_t* expanded) {
    uint64_t count = 0;
    int best = lower_bound(state);
    for (; best <= 16; best++) {
        if (reachable(state, best, -1, count)) break;
    }
    if (best > 16) return -1;
    for (int turn = 0; turn < 18; turn++) {
        int child[6];
        apply_move(state, turn, child);
        // Reset previous_face to preserve legal optimal alternatives that start
        // with the other ordering of a commuting opposite-face pair.
        optimal[turn] = best > 0 && reachable(child, best - 1, -1, count);
    }
    *expanded = count;
    return best;
}
