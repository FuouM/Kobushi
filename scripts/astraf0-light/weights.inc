// Stands in for the file that AstraF0_Light's tools/embed.py generates, which
// is four times as large: the packed weights themselves, unpacked when the
// module starts. A translation of that script's decode() (arithmetic-coded,
// predicted weights); included by cpp/model/weights.cpp.

constexpr auto embedded_layout = WeightLayout::Standard;
constexpr unsigned char coded[] = {
#include "model.inc"
};
uint8_t packed[91648];
alignas(64) Tile matrices[16416];

class Unpack {
    static constexpr int Tables = 42, Slots = 4096;
    struct Slot {
        uint8_t symbol;
        uint16_t count, base;
    };
    const uint8_t *data = coded + 40; // after the file's header
    size_t pos = 512;
    std::unique_ptr<Slot[]> tables{new Slot[Tables * Slots]};
    uint32_t states[4];
    uint8_t *out = packed;
    Tile *tile = matrices;
    int8_t w[512][384];

    int get(int table, int lane = 0) {
        uint32_t state = states[lane];
        const uint32_t slot = state & (Slots - 1);
        const Slot &s = tables[table * Slots + slot];
        state = s.count * (state >> 12) + slot - s.base;
        if (state < 65536) {
            state = state << 16 | data[pos + 1] << 8 | data[pos];
            pos += 2;
        }
        states[lane] = state;
        return s.symbol;
    }
    void read(int table, int n, uint8_t *to) {
        for (int i = 0; i < n; i++)
            to[i] = uint8_t(get(table));
    }
    static int odd(int x) { return x & 1 ? -x : x + 1; }
    static int floor_div(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }
    /** x wrapped to -half .. half - 1. */
    static int wrap(int x, int half) { return ((x + half) & (2 * half - 1)) - half; }

    template <class T> void write(T v) {
        std::memcpy(out, &v, sizeof v);
        out += sizeof v;
    }
    void floats(int n = D, int table = 3) {
        const bool full = table == 6 || table == 18 || table == 19 || table == 20 || table == 22;
        uint8_t high[2 * D + D], low[2 * D + D];
        read(table, n, high);
        read(full ? 4 : 25, n, low);
        for (int i = 0; i < n; i++)
            write(uint16_t((uint32_t(high[i]) << 24 | uint32_t(low[i]) << (full ? 17 : 20)) >> 16));
    }

    void hidden(int k, int c) {
        uint8_t mode[2 * D], rows[512], cols[2 * D], grid[144];
        if (k == 512)
            read(30, c, mode);
        if (k == D && get(29)) {
            read(26, k, rows);
            read(27, c, cols);
            read(28, 144, grid);
        } else {
            read(0, k, rows);
            read(1, c, cols);
            for (int i = 0; i < 8; i++)
                for (int j = 0; j < 12; j++)
                    grid[12 * i + j] = uint8_t(std::clamp(i + j - 4, 0, 7));
        }
        for (int r = 0; r < k; r++)
            for (int j = 0; j < c; j++) {
                if (k != 512) {
                    w[r][j] = int8_t(odd(get(7 + grid[12 * rows[r] + cols[j]], j & 3)));
                    continue;
                }
                const int u = r > 0 ? w[r - 1][j] : 0, v = r > 1 ? w[r - 2][j] : 0;
                const int level = rows[r] + cols[j] + (std::abs(u) + std::abs(v)) / 4 - 5;
                int delta = odd(get(7 + std::clamp(level, 0, 7), j & 3));
                const int guesses[] = {-u - 4 * v, 9 * u + 2 * v, -5 * u - v, 3 * u + v};
                const int guess = guesses[mode[j]];
                if (guess & 16)
                    delta = -delta;
                w[r][j] = int8_t(wrap(delta + 2 * floor_div(guess + 16, 32), 16));
            }
    }
    void output() {
        constexpr int tables[] = {5, 17, 31};
        constexpr int gains[] = {38, 18, -11, -5, 7, 4};
        uint8_t labels[D];
        read(16, D, labels);
        for (int r = 0; r < D; r++) {
            int last[6] = {};
            for (int j = 0; j < N; j++) {
                const int v = get(tables[labels[r]]), step = v ^ -(v & 1);
                int guess = 0;
                for (int i = 0; i < 6; i++)
                    guess += gains[i] * last[i];
                const int value = 2 * floor_div(guess, 128) + 1 + (guess & 64 ? step : -step);
                for (int i = 5; i > 0; i--)
                    last[i] = last[i - 1];
                last[0] = wrap(value, 32);
                w[r][j] = int8_t(last[0]);
            }
            std::fill(w[r] + N, w[r] + M, int8_t(0));
        }
    }
    void dense(int k, int c) {
        const bool head = c == M;
        head ? output() : hidden(k, c);
        for (int j = 0; j < c; j += 16)
            for (int i = 0; i < k; i += 4, tile++)
                for (int t = 0; t < 16; t++)
                    for (int r = 0; r < 4; r++)
                        (*tile)[t][r] = w[i + r][j + t];
        tile += (64 - k % 64) % 64 / 4;
        for (int j = 0; j < c; j++) {
            int32_t sum = 0;
            for (int r = 0; r < k; r++)
                sum += w[r][j];
            write(int32_t(-128 * sum));
        }
        if (head) {
            floats(N, 20);
            floats(N, 21);
        } else if (c == 2 * D) {
            floats(c, 22);
            floats(D, 23);
            floats(D, 24);
        } else {
            floats(c, 6);
            floats(c);
        }
    }
    void filters(const uint8_t *depth) {
        uint8_t classes[D];
        read(15, D, classes);
        int prev[D] = {};
        for (int row = 0; row < 31; row++) {
            const int d = std::abs(row - 15);
            const int zone = (d >= 1) + (d >= 2) + (d >= 3) + (d >= 6) + (d >= 15);
            for (int j = 0; j < D; j++) {
                const int u = std::abs(prev[j]);
                const int key = 4 * zone + (u >= 2) + (u >= 7) + (u >= 20);
                const int v = wrap(get(32 + depth[key * 8 + classes[j]]), 128);
                prev[j] = prev[j] < 0 ? -v : v;
                write(uint8_t(prev[j]));
            }
        }
    }

  public:
    Unpack() {
        std::memcpy(packed, data, pos);
        out += pos;
        for (int t = 0; t < Tables; t++)
            for (int filled = 0, symbol = 0; filled < Slots;) {
                int count = data[pos++];
                if (!count) {
                    symbol += data[pos++];
                    continue;
                }
                if (count >= 128)
                    count = (count - 128) * 256 + data[pos++];
                std::fill_n(&tables[t * Slots + filled], count,
                            Slot{uint8_t(symbol++), uint16_t(count), uint16_t(filled)});
                filled += count;
            }
        std::memcpy(states, data + pos, sizeof states);
        pos += sizeof states;

        uint8_t depth[192];
        read(2, 192, depth);
        dense(512, D);
        floats(D, 18);
        floats();
        for (int layer = 0; layer < 7; layer++) {
            if (layer == 4)
                for (int i = 0; i < 5; i++)
                    floats();
            filters(depth);
            floats(D, 19);
            floats(D, 23);
            for (int width : {2 * D, 2 * D, D})
                dense(D, width);
        }
        floats(D, 18);
        floats();
        dense(D, M);
    }
};
[[maybe_unused]] const bool unpacked = std::make_unique<Unpack>() != nullptr;
