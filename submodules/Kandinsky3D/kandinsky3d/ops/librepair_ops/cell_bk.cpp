// Self-contained BK (growth, augmentation, adoption), PAMI 2004, section 3.
// Algorithm reference: https://www.csd.uwo.ca/~yboykov/Papers/pami04.pdf
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <climits>
#include <deque>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
using Row = std::array<int32_t, 8>;

// Boykov-Kolmogorov residual graph. Edges occur in forward/reverse pairs
// (e, e ^ 1). Parent edges point toward their tree's terminal.
class BK {
    struct Arc {
        int to, next;
        int64_t capacity;
    };
    std::vector<Arc> arcs;
    std::vector<int> head, parent, distance, trail;
    std::vector<uint64_t> stamp;
    std::vector<int8_t> tree;
    std::vector<bool> queued;
    std::deque<int> active, orphans;
    uint64_t epoch = 0;
    int source, sink;

    void activate(int v) {
        if (!queued[v]) {
            queued[v] = true;
            active.push_back(v);
        }
    }
    void orphan(int v) {
        parent[v] = -1;
        orphans.push_back(v);
    }
    // A cache is valid only while choosing one orphan's parent: no stale paths.
    int root_distance(int v) {
        trail.clear();
        while (v != source && v != sink && parent[v] >= 0 && stamp[v] != epoch) {
            trail.push_back(v);
            v = arcs[parent[v]].to;
        }
        if (v != source && v != sink && parent[v] < 0)
            return INT_MAX;
        int d = (v == source || v == sink) ? 0 : distance[v];
        for (auto i = trail.rbegin(); i != trail.rend(); ++i) {
            distance[*i] = ++d;
            stamp[*i] = epoch;
        }
        return d;
    }
    void adopt() {
        while (!orphans.empty()) {
            int v = orphans.front();
            orphans.pop_front();
            ++epoch;
            int best = -1, closest = INT_MAX;
            for (int e = head[v]; e >= 0; e = arcs[e].next) {
                int u = arcs[e].to;
                if (tree[u] != tree[v] || !arcs[e ^ (tree[v] > 0)].capacity)
                    continue;
                int d = root_distance(u);
                if (d < closest) {
                    best = e;
                    closest = d;
                }
            }
            if (best >= 0) {
                parent[v] = best;
                continue;
            }
            for (int e = head[v]; e >= 0; e = arcs[e].next) {
                int u = arcs[e].to;
                if (tree[u] != tree[v])
                    continue;
                if (arcs[e ^ (tree[v] > 0)].capacity)
                    activate(u);
                if (parent[u] >= 0 && arcs[parent[u]].to == v)
                    orphan(u);
            }
            tree[v] = 0;
        }
    }
    int64_t augment(int bridge) {
        int64_t amount = arcs[bridge].capacity;
        int a = arcs[bridge ^ 1].to, b = arcs[bridge].to;
        for (int v = a; v != source; v = arcs[parent[v]].to)
            amount = std::min(amount, arcs[parent[v] ^ 1].capacity);
        for (int v = b; v != sink; v = arcs[parent[v]].to)
            amount = std::min(amount, arcs[parent[v]].capacity);
        arcs[bridge].capacity -= amount;
        arcs[bridge ^ 1].capacity += amount;
        for (int start : {a, b}) {
            int root = tree[start] > 0 ? source : sink;
            for (int v = start; v != root;) {
                int p = parent[v], e = p ^ (tree[v] > 0);
                arcs[e].capacity -= amount;
                arcs[e ^ 1].capacity += amount;
                if (!arcs[e].capacity)
                    orphan(v);
                v = arcs[p].to;
            }
        }
        return amount;
    }

  public:
    BK(int nodes, int64_t edges)
        : head(nodes + 2, -1), parent(nodes + 2, -1), distance(nodes + 2), stamp(nodes + 2), tree(nodes + 2),
          queued(nodes + 2), source(nodes), sink(nodes + 1) {
        if (edges > INT_MAX / 2)
            throw std::overflow_error("BK arc indices exceed int32");
        arcs.reserve(2 * edges);
    }
    void edge(int u, int v, int64_t capacity) {
        if (arcs.size() > size_t(INT_MAX - 2))
            throw std::overflow_error("BK arc indices exceed int32");
        int e = arcs.size();
        arcs.push_back({v, head[u], capacity});
        head[u] = e;
        arcs.push_back({u, head[v], 0});
        head[v] = e + 1;
    }
    void terminal(int v, int64_t positive, int64_t negative) {
        if (positive)
            edge(source, v, positive);
        if (negative)
            edge(v, sink, negative);
    }
    int64_t maxflow() {
        tree[source] = 1;
        tree[sink] = -1;
        activate(source);
        activate(sink);
        int64_t flow = 0;
        while (!active.empty()) {
            int v = active.front();
            active.pop_front();
            queued[v] = false;
            if (!tree[v])
                continue;
            for (int e = head[v]; e >= 0; e = arcs[e].next) {
                if (!arcs[e ^ (tree[v] < 0)].capacity)
                    continue;
                int u = arcs[e].to;
                if (!tree[u]) {
                    tree[u] = tree[v];
                    parent[u] = e ^ 1;
                    activate(u);
                } else if (tree[u] != tree[v]) {
                    flow += augment(e ^ (tree[v] < 0));
                    activate(v);
                    adopt();
                    break;
                }
            }
        }
        return flow;
    }
    std::vector<bool> positive_side() const {
        // Residual reachability gives the unique smallest positive minimum cut.
        std::vector<bool> seen(head.size());
        std::deque<int> queue{source};
        seen[source] = true;
        while (!queue.empty()) {
            int v = queue.front();
            queue.pop_front();
            for (int e = head[v]; e >= 0; e = arcs[e].next) {
                int u = arcs[e].to;
                if (arcs[e].capacity && !seen[u]) {
                    seen[u] = true;
                    queue.push_back(u);
                }
            }
        }
        if (seen[sink])
            throw std::runtime_error("BK left an augmenting path");
        return seen;
    }
};

struct UnionFind {
    std::vector<int32_t> parent, rank;
    explicit UnionFind(int n) : parent(n), rank(n, 0) {
        std::iota(parent.begin(), parent.end(), 0);
    }
    int find(int v) {
        while (v != parent[v]) {
            parent[v] = parent[parent[v]];
            v = parent[v];
        }
        return v;
    }
    void join(int a, int b) {
        a = find(a);
        b = find(b);
        if (a == b)
            return;
        if (rank[a] < rank[b])
            std::swap(a, b);
        parent[b] = a;
        if (rank[a] == rank[b])
            ++rank[a];
    }
};

// Each mixed-sign cell costs one unit. Cells with the same corner classes
// represent the same cut constraint, so a single edge can carry their total cost.
static std::vector<int32_t> merge_duplicate_cells(std::vector<Row> &rows) {
    std::sort(rows.begin(), rows.end());
    std::vector<int32_t> weights;
    weights.reserve(rows.size());
    size_t count = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        if (count && rows[i] == rows[count - 1]) {
            if (weights.back() == std::numeric_limits<int32_t>::max())
                throw std::overflow_error("Factor weight");
            ++weights.back();
        } else {
            rows[count++] = rows[i];
            weights.push_back(1);
        }
    }
    rows.resize(count);

    return weights;
}

static std::vector<std::pair<int32_t, int32_t>> group_connected_cells(const std::vector<Row> &rows,
                                                                      int num_free) {
    // Components share free variables, never merely a fixed terminal.
    UnionFind uf(num_free);
    for (const Row &r : rows) {
        int first = -1;
        for (int x : r)
            if (x >= 2) {
                if (first < 0)
                    first = x - 2;
                else
                    uf.join(first, x - 2);
            }
    }
    std::vector<std::pair<int32_t, int32_t>> groups;
    groups.reserve(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        int first = *std::lower_bound(rows[i].begin(), rows[i].end(), 2);
        groups.emplace_back(uf.find(first - 2), i);
    }
    std::sort(groups.begin(), groups.end());
    return groups;
}

py::dict solve(py::array_t<int32_t, py::array::c_style> cells,
               py::array_t<int8_t, py::array::c_style | py::array::forcecast> fixed) {
    if (cells.ndim() != 2 || cells.shape(1) != 8 || fixed.ndim() != 1)
        throw std::invalid_argument("Expected cells[M,8], fixed[P]");
    if (fixed.size() > std::numeric_limits<int32_t>::max() - 2)
        throw std::overflow_error("Too many classes");
    const int32_t *corner_ids = cells.data();
    const int8_t *fixed_signs = fixed.data();
    int num_classes = fixed.size();
    int64_t num_cells = cells.shape(0), forced_cost = 0;

    py::array_t<int8_t> labels(num_classes);
    py::array_t<bool> added(num_cells);
    int8_t *label_data = labels.mutable_data();
    bool *added_data = added.mutable_data();
    int64_t total = 0;
    int largest = 0;
    {
        py::gil_scoped_release release;
        // Nodes 0 and 1 fix positive and negative signs. Free nodes start at 2.
        std::vector<int32_t> node(num_classes), free_classes;
        for (int i = 0; i < num_classes; ++i) {
            if (fixed_signs[i] == 0) {
                node[i] = free_classes.size() + 2;
                free_classes.push_back(i);
            } else if (fixed_signs[i] == 1)
                node[i] = 0;
            else if (fixed_signs[i] == -1)
                node[i] = 1;
            else
                throw std::invalid_argument("Invalid fixed sign");
        }
        std::vector<Row> rows;
        rows.reserve(num_cells);
        for (int64_t i = 0; i < num_cells; ++i) {
            Row r;
            for (int j = 0; j < 8; ++j) {
                int64_t v = corner_ids[8 * i + j];
                if (v < 0 || v >= num_classes)
                    throw std::out_of_range("Corner class");
                r[j] = node[v];
            }
            std::sort(r.begin(), r.end());
            if (r[0] == 0 && std::binary_search(r.begin(), r.end(), 1)) {
                ++forced_cost;
                continue;
            }
            if (r[0] != r[7])
                rows.push_back(r);
        }
        auto weights = merge_duplicate_cells(rows);
        auto groups = group_connected_cells(rows, free_classes.size());
        std::vector<int32_t> local(free_classes.size(), -1);
        std::copy(fixed_signs, fixed_signs + num_classes, label_data);
        for (int v : free_classes)
            label_data[v] = -1;
        total = forced_cost;

        for (size_t begin = 0; begin < groups.size();) {
            size_t end = begin + 1;
            while (end < groups.size() && groups[end].first == groups[begin].first)
                ++end;
            std::vector<int32_t> variables;
            bool positive = false, negative = false;
            int64_t weight_sum = 0;
            for (size_t k = begin; k < end; ++k) {
                int i = groups[k].second;
                weight_sum += weights[i];
                for (int x : rows[i]) {
                    if (x == 0)
                        positive = true;
                    else if (x == 1)
                        negative = true;
                    else if (local[x - 2] < 0) {
                        local[x - 2] = 0;
                        variables.push_back(x - 2);
                    }
                }
            }
            if (!positive || !negative) {
                for (int x : variables) {
                    label_data[free_classes[x]] = positive ? 1 : -1;
                    local[x] = -1;
                }
                begin = end;
                continue;
            }
            // For each cell, its positive corners force a onto the source side
            // and negative corners force b onto the sink side. Cutting a -> b
            // charges the cell exactly once. INF exceeds every feasible cut.
            int64_t num_factors = end - begin;
            if (variables.size() + 2 * num_factors + 2 > INT_MAX)
                throw std::overflow_error("BK node indices exceed int32");
            int n = variables.size();
            int64_t INF = weight_sum + 1;
            largest = std::max(largest, n);
            for (int i = 0; i < n; ++i)
                local[variables[i]] = i;
            BK graph(n + 2 * num_factors, 19 * num_factors);
            for (int k = 0; k < num_factors; ++k) {
                int i = groups[begin + k].second, a = n + 2 * k, b = a + 1, previous = -1;
                graph.edge(a, b, weights[i]);
                for (int x : rows[i]) {
                    if (x == previous)
                        continue;
                    previous = x;
                    if (x == 0)
                        graph.terminal(a, INF, 0);
                    else if (x == 1)
                        graph.terminal(b, 0, INF);
                    else {
                        int v = local[x - 2];
                        graph.edge(v, a, INF);
                        graph.edge(b, v, INF);
                    }
                }
            }
            int64_t flow = graph.maxflow();
            auto positive_side = graph.positive_side();
            for (int i = 0; i < n; ++i)
                label_data[free_classes[variables[i]]] = positive_side[i] ? 1 : -1;
            int64_t score = 0;
            for (size_t k = begin; k < end; ++k) {
                int i = groups[k].second;
                bool plus = false, minus = false;
                for (int x : rows[i]) {
                    int sign = x == 0 ? 1 : x == 1 ? -1 : label_data[free_classes[x - 2]];
                    plus |= sign == 1;
                    minus |= sign == -1;
                }
                if (plus && minus)
                    score += weights[i];
            }
            if (score != flow)
                throw std::runtime_error("Cut/flow mismatch");
            total += flow;
            for (int x : variables)
                local[x] = -1;
            begin = end;
        }
        int64_t active = 0;
        for (int64_t i = 0; i < num_cells; ++i) {
            bool mixed = false;
            for (int j = 1; j < 8; ++j)
                mixed |= label_data[corner_ids[8 * i + j]] != label_data[corner_ids[8 * i]];
            added_data[i] = mixed;
            active += mixed;
        }
        if (active != total)
            throw std::runtime_error("Selected-cell/cut mismatch");
    }
    py::dict result;
    result["labels"] = labels;
    result["added"] = added;
    result["cost"] = total;
    result["largest_graph"] = largest;
    return result;
}

void bind_cell_bk(py::module_ &m) {
    m.def("solve", &solve, py::arg("cells"), py::arg("fixed"));
}
