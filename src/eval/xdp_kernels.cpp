#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

extern "C" void placement_bin_areas(int count, const double* xy, const double* sizes,
                                     double origin_x, double origin_y, double width, double height,
                                     double bin, int x_count, int y_count, double* areas) {
    for (int i = 0; i < count; ++i) {
        const double left = std::max(0.0, xy[2 * i] - origin_x);
        const double bottom = std::max(0.0, xy[2 * i + 1] - origin_y);
        const double right = std::min(width, xy[2 * i] + sizes[2 * i] - origin_x);
        const double top = std::min(height, xy[2 * i + 1] + sizes[2 * i + 1] - origin_y);
        if (right <= left || top <= bottom) continue;
        const int end_x = std::min(x_count, int(std::ceil(right / bin)));
        const int end_y = std::min(y_count, int(std::ceil(top / bin)));
        for (int y = int(bottom / bin); y < end_y; ++y) {
            const double dy = std::min(top, (y + 1) * bin) - std::max(bottom, y * bin);
            for (int x = int(left / bin); x < end_x; ++x) {
                const double dx = std::min(right, (x + 1) * bin) - std::max(left, x * bin);
                areas[y * x_count + x] += dx * dy;
            }
        }
    }
}

extern "C" void placement_net_hpwl(int count, const int32_t* pointers, const int32_t* owners,
                                    const double* centers, const float* offsets, int perl_bounds,
                                    double* values) {
    const double infinity = std::numeric_limits<double>::infinity();
    for (int net = 0; net < count; ++net) {
        double lx = perl_bounds ? 100000000.0 : infinity, ly = lx;
        double hx = perl_bounds ? -1.0 : -infinity, hy = hx;
        for (int pin = pointers[net]; pin < pointers[net + 1]; ++pin) {
            const auto node = owners[pin];
            const double x = centers[2 * node] + offsets[2 * pin];
            const double y = centers[2 * node + 1] + offsets[2 * pin + 1];
            lx = std::min(lx, x);
            ly = std::min(ly, y);
            hx = std::max(hx, x);
            hy = std::max(hy, y);
        }
        values[net] = pointers[net] == pointers[net + 1] ? 0 : hx - lx + hy - ly;
    }
}

namespace {
using I = int32_t;
constexpr double eps = 1e-8;
constexpr double infinity = std::numeric_limits<double>::infinity();

struct Box {
    double lo_x = infinity, lo_y = infinity, hi_x = -infinity, hi_y = -infinity;
    void add(double x, double y) {
        lo_x = std::min(lo_x, x);
        hi_x = std::max(hi_x, x);
        lo_y = std::min(lo_y, y);
        hi_y = std::max(hi_y, y);
    }
    bool empty() const { return lo_x > hi_x; }
    double hpwl() const { return empty() ? 0 : hi_x - lo_x + hi_y - lo_y; }
    double excess(double x, double y) const {
        return empty() ? 0 : std::max({lo_x - x, x - hi_x, 0.0}) +
                             std::max({lo_y - y, y - hi_y, 0.0});
    }
};

struct Nets {
    const I *ptr, *owners, *pin_net, *cell_ptr, *cell_pins;
    const float *offset;
    const double *size;
    double dx(I pin) const { return size[2 * owners[pin]] / 2 + offset[2 * pin]; }
    double dy(I pin) const { return size[2 * owners[pin] + 1] / 2 + offset[2 * pin + 1]; }
    void add(Box& box, I pin, const double* xy) const {
        box.add(xy[2 * owners[pin]] + dx(pin), xy[2 * owners[pin] + 1] + dy(pin));
    }
};

struct Hint {
    I net;
    double x, y;
    Box outside;
};

double ceil_site(double value, double origin, double spacing) {
    return origin + spacing * std::ceil((value - origin) / spacing - eps);
}
double floor_site(double value, double origin, double spacing) {
    return origin + spacing * std::floor((value - origin) / spacing + eps);
}
double near_site(double value, double origin, double spacing) {
    return origin + spacing * std::round((value - origin) / spacing);
}

struct LocalPin { int cell; double dx, dy; };
struct LocalNet { Box outside; size_t begin, end; };

struct DensityBins {
    double lower_x, lower_y, width, limit, weight;
    int nx, ny;
    std::vector<double> area;
    int index(double x, double y) const {
        int a = std::clamp(int(std::floor((x - lower_x) / width)), 0, nx - 1);
        int b = std::clamp(int(std::floor((y - lower_y) / width)), 0, ny - 1);
        return b * nx + a;
    }
    double change(const int* keys, const double* values, int count) const {
        double delta = 0;
        for (int i = 0; i < count; ++i) {
            double old = area[keys[i]];
            delta += std::max(0.0, old + values[i] - limit) - std::max(0.0, old - limit);
        }
        return weight * delta / width;
    }
};

struct Window {
    const Nets& nets;
    double* xy;
    DensityBins& bins;
    std::vector<I> ids;
    std::vector<LocalNet> local_nets;
    std::vector<LocalPin> pins;
    std::array<I, 3> cells{};
    std::array<std::array<double, 2>, 3> original{}, best{};
    int size = 0;
    double objective = 0;

    double wire(const std::array<std::array<double, 2>, 3>& positions) const {
        double sum = 0;
        for (const auto& net : local_nets) {
            Box box = net.outside;
            for (size_t j = net.begin; j < net.end; ++j) {
                const auto& pin = pins[j];
                box.add(positions[pin.cell][0] + pin.dx, positions[pin.cell][1] + pin.dy);
            }
            sum += box.hpwl();
        }
        return sum;
    }

    bool load(const I* objects, int count) {
        size = count;
        ids.clear();
        pins.clear();
        local_nets.clear();
        for (int i = 0; i < count; ++i) {
            I node = cells[i] = objects[i];
            original[i] = {xy[2 * node], xy[2 * node + 1]};
            for (I k = nets.cell_ptr[node]; k < nets.cell_ptr[node + 1]; ++k) {
                I net = nets.pin_net[nets.cell_pins[k]];
                if (nets.ptr[net + 1] - nets.ptr[net] > 64) return false;
                ids.push_back(net);
            }
        }
        std::sort(ids.begin(), ids.end());
        ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        if (ids.empty()) return false;
        for (I net : ids) {
            Box outside;
            size_t begin = pins.size();
            for (I k = nets.ptr[net]; k < nets.ptr[net + 1]; ++k) {
                auto end = cells.begin() + count;
                auto it = std::find(cells.begin(), end, nets.owners[k]);
                if (it == end) nets.add(outside, k, xy);
                else pins.push_back({int(it - cells.begin()), nets.dx(k), nets.dy(k)});
            }
            local_nets.push_back({outside, begin, pins.size()});
        }
        objective = wire(original);
        best = original;
        return true;
    }

    int density_delta(const std::array<std::array<double, 2>, 3>& positions, int* keys, double* values) const {
        int count = 0;
        auto add = [&](int key, double value) {
            int at = 0;
            while (at != count && keys[at] != key) ++at;
            if (at == count) {
                keys[count] = key;
                values[count++] = 0;
            }
            values[at] += value;
        };
        if (bins.weight <= 0) return 0;
        for (int i = 0; i < size; ++i) {
            double w = nets.size[2 * cells[i]], h = nets.size[2 * cells[i] + 1];
            int from = bins.index(original[i][0] + w / 2, original[i][1] + h / 2);
            int to = bins.index(positions[i][0] + w / 2, positions[i][1] + h / 2);
            if (from != to) {
                add(from, -w * h);
                add(to, w * h);
            }
        }
        return count;
    }

    void try_positions(const std::array<std::array<double, 2>, 3>& positions) {
        int keys[6];
        double values[6];
        int count = density_delta(positions, keys, values);
        double score = wire(positions) + bins.change(keys, values, count);
        if (score + 1e-7 < objective) {
            objective = score;
            best = positions;
        }
    }

    bool commit() {
        if (best == original) return false;
        int keys[6];
        double values[6];
        int count = density_delta(best, keys, values);
        for (int i = 0; i < count; ++i) bins.area[keys[i]] += values[i];
        for (int i = 0; i < size; ++i) {
            xy[2 * cells[i]] = best[i][0];
            xy[2 * cells[i] + 1] = best[i][1];
        }
        return true;
    }
};
}  // namespace

extern "C" int xdp_lg(int n, const I* order, int rows, const double* row_y, const I* row_ptr,
                      const double* slots, const double* candidate, double* xy, I* assignment,
                      const double* size, const I* net_ptr, const I* owners, const I* pin_net,
                      const I* cell_ptr, const I* cell_pins, const float* offset, int radius) {
    Nets nets{net_ptr, owners, pin_net, cell_ptr, cell_pins, offset, size};
    int count = row_ptr[rows];
    std::vector<double> used(count, 0), target(n);
    std::vector<std::vector<int>> cells(count);
    std::vector<Hint> hints;
    for (int i = 0; i < n; ++i) {
        I cell = order[i];
        double x = candidate[2 * cell], y = candidate[2 * cell + 1], width = size[2 * cell];
        int mid = int(std::lower_bound(row_y, row_y + rows, y) - row_y);
        mid = std::min(mid, rows - 1);
        if (mid > 0 && std::abs(row_y[mid - 1] - y) <= std::abs(row_y[mid] - y)) --mid;
        hints.clear();
        for (I k = cell_ptr[cell]; k < cell_ptr[cell + 1]; ++k) {
            I p = cell_pins[k], net = pin_net[p];
            if (net_ptr[net + 1] - net_ptr[net] > 64) continue;
            if (std::any_of(hints.begin(), hints.end(), [&](const Hint& h) { return h.net == net; })) continue;
            Box other;
            for (I j = net_ptr[net]; j < net_ptr[net + 1]; ++j) {
                const double* positions = assignment[owners[j]] != -1 ? xy : candidate;
                if (owners[j] != cell) nets.add(other, j, positions);
            }
            if (!other.empty()) hints.push_back({net, nets.dx(p), nets.dy(p), other});
        }
        int best = -1, best_row = -1;
        double best_score = infinity, best_x = x;
        auto scan = [&](int row) {
            for (int slot = row_ptr[row]; slot < row_ptr[row + 1]; ++slot) {
                const double* s = slots + 4 * slot;
                double reserve = s[3] * std::ceil(width / s[3] - eps);
                if (s[0] + used[slot] + reserve > s[1] + eps) continue;
                // Pre-reserve a span. Final placement packs within the same subrow.
                double pos = std::clamp(near_site(x, s[2], s[3]), s[0], floor_site(s[1] - width, s[2], s[3]));
                double score = 1.5 * (std::abs(pos - x) + std::abs(row_y[row] - y));
                for (const auto& hint : hints) score += hint.outside.excess(pos + hint.x, row_y[row] + hint.y);
                if (score < best_score) {
                    best = slot;
                    best_row = row;
                    best_x = pos;
                    best_score = score;
                }
            }
        };
        for (int row = std::max(0, mid - radius); row <= std::min(rows - 1, mid + radius); ++row) scan(row);
        for (int delta = radius + 1; best < 0 && delta < rows; ++delta) {
            if (mid >= delta) scan(mid - delta);
            if (mid + delta < rows) scan(mid + delta);
        }
        if (best < 0) return cell + 1;
        const double* s = slots + 4 * best;
        used[best] += s[3] * std::ceil(width / s[3] - eps);
        target[i] = best_x;
        xy[2 * cell] = best_x;
        xy[2 * cell + 1] = row_y[best_row];
        assignment[cell] = best;
        cells[best].push_back(i);
    }
    for (int slot = 0; slot < count; ++slot) {
        const double* s = slots + 4 * slot;
        auto& items = cells[slot];
        std::stable_sort(items.begin(), items.end(), [&](int a, int b) { return target[a] > target[b]; });
        double right = s[1], remaining = used[slot];
        for (int i : items) {
            I node = order[i];
            double width = size[2 * node];
            remaining -= s[3] * std::ceil(width / s[3] - eps);
            double low = s[0] + remaining;
            double high = floor_site(right - width, s[2], s[3]);
            if (low > high + eps) return node + 1;
            xy[2 * node] = std::min(std::max(near_site(target[i], s[2], s[3]), low), high);
            right = xy[2 * node];
        }
    }
    return 0;
}

extern "C" int xdp_dp(int groups, const I* group_ptr, I* cells, const double* spacing,
                     int rows, const I* row_ptr, const I* row_group, const double* row_y,
                     int objects, const uint8_t* fixed, const double* size, double* xy,
                     const I* net_ptr, const I* owners, const I* pin_net, const I* cell_ptr,
                     const I* cell_pins, const float* offset, double lower_x, double lower_y,
                     double upper_x, double upper_y, double bin, double target, double weight,
                     int pass_count, I* stats) {
    Nets nets{net_ptr, owners, pin_net, cell_ptr, cell_pins, offset, size};
    int nx = std::max(1, int(std::ceil((upper_x - lower_x) / bin)));
    int ny = std::max(1, int(std::ceil((upper_y - lower_y) / bin)));
    DensityBins density{lower_x, lower_y, bin, bin * bin * target, weight, nx, ny,
                        std::vector<double>(size_t(nx) * ny, 0)};
    if (weight > 0) {
        for (int i = 0; i < objects; ++i) {
            if (!fixed[i]) {
                double w = size[2 * i], h = size[2 * i + 1];
                density.area[density.index(xy[2 * i] + w / 2, xy[2 * i + 1] + h / 2)] += w * h;
            }
        }
    }
    Window window{nets, xy, density};
    std::vector<std::vector<I>> row_cells(rows);
    std::vector<std::vector<double>> row_x(rows);
    for (int pass = 0; pass < pass_count; ++pass) {
        int accepted = 0;
        for (int group = 0; group < groups; ++group) {
            I* first = cells + group_ptr[group];
            I* last = cells + group_ptr[group + 1];
            std::sort(first, last, [&](I a, I b) { return xy[2 * a] < xy[2 * b]; });
            for (I* current = first; last - current >= 3; current += 2) {
                if (!window.load(current, 3)) continue;
                ++stats[0];
                std::array<int, 3> order{0, 1, 2}, best_order{0, 1, 2};
                double begin = xy[2 * current[0]], end = xy[2 * current[2]] + size[2 * current[2]];
                double site = spacing[group];
                double widths[3], gaps[2];
                for (int i = 0; i < 3; ++i) widths[i] = site * std::ceil(size[2 * current[i]] / site - eps);
                for (int i = 0; i < 2; ++i) gaps[i] = std::max(0.0, xy[2 * current[i + 1]] - xy[2 * current[i]] - widths[i]);
                while (std::next_permutation(order.begin(), order.end())) {
                    auto positions = window.original;
                    double x = begin;
                    for (int i = 0; i < 3; ++i) {
                        positions[order[i]][0] = x;
                        if (i < 2) x += widths[order[i]] + gaps[i];
                    }
                    if (x + size[2 * current[order[2]]] > end + eps) continue;
                    double old = window.objective;
                    window.try_positions(positions);
                    if (window.objective < old) best_order = order;
                }
                if (window.commit()) {
                    std::array<I, 3> original{current[0], current[1], current[2]};
                    for (int i = 0; i < 3; ++i) current[i] = original[best_order[i]];
                    ++stats[1];
                    ++accepted;
                }
            }
        }
        if (pass + 1 < pass_count) continue;
        for (int row = 0; row < rows; ++row) {
            auto& nodes = row_cells[row];
            nodes.clear();
            for (int i = row_ptr[row]; i < row_ptr[row + 1]; ++i) {
                int group = row_group[i];
                nodes.insert(nodes.end(), cells + group_ptr[group], cells + group_ptr[group + 1]);
            }
            std::sort(nodes.begin(), nodes.end(), [&](I a, I b) { return xy[2 * a] < xy[2 * b]; });
            row_x[row].clear();
            for (I node : nodes) row_x[row].push_back(xy[2 * node]);
        }
        for (int row = 0; row + 1 < rows; row += 2) {
            if (std::abs(row_y[row + 1] - row_y[row] - bin / 10) > eps) continue;
            const auto& keys = row_x[row + 1];
            if (keys.empty()) continue;
            for (size_t j = 0; j < row_cells[row].size(); j += 8) {
                I a = row_cells[row][j];
                double x = xy[2 * a];
                if (xy[2 * a + 1] != row_y[row]) continue;
                int center = int(std::lower_bound(keys.begin(), keys.end(), x) - keys.begin());
                for (int k = std::max(0, center - 2); k < std::min(int(keys.size()), center + 3); ++k) {
                    I b = row_cells[row + 1][k];
                    if (xy[2 * b + 1] != row_y[row + 1] || size[2 * a] != size[2 * b] ||
                        size[2 * a + 1] != size[2 * b + 1] || std::abs(xy[2 * b] - x) > bin / 2) continue;
                    I pair[] = {a, b};
                    if (!window.load(pair, 2)) continue;
                    ++stats[2];
                    auto positions = window.original;
                    std::swap(positions[0], positions[1]);
                    window.try_positions(positions);
                    if (window.commit()) {
                        ++stats[3];
                        ++accepted;
                        break;
                    }
                }
            }
        }
        if (!accepted) break;
    }
    return stats[1] + stats[3];
}
