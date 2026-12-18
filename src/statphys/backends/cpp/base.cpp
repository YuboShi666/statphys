#include "streams.hpp"
#include <pybind11/numpy.h>
#include <array>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <random>
#include <thread>
#include <vector>

namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Size = py::ssize_t;

enum Model { Over, Under, Memory, OU, Ito, Stratonovich };

struct Params {
    double h, drift, damp, noise, bias, linear, cubic, c, s1, s2, bath_std;
    double force(double x) const {
        return cubic == 0 ? bias + linear*x : bias + x*(linear + cubic*x*x);
    }
};

template<Model M>
bool path(const Params& p, uint64_t seed, Size frames, Size stride,
          double* xout, double* vout, double* zout, bool thermal) {
    std::mt19937_64 engine(seed);
    std::normal_distribution<double> normal;
    double x = xout[0], v = vout ? vout[0] : 0, z = zout ? zout[0] : 0;
    if (thermal) zout[0] = z = p.bath_std*normal(engine);
    for (Size i = 1; i < frames; ++i) {
        for (Size k = 0; k < stride; ++k) {
            const double eta = p.noise*normal(engine);
            if constexpr (M == Under || M == Memory) {
                v += p.drift*p.force(x);
                x += 0.5*p.h*v;
                if constexpr (M == Under) {
                    v = p.damp*v + eta;
                } else {
                    const double a = p.c*v + p.s1*z;
                    const double b = p.damp*(p.c*z - p.s2*v) + eta;
                    v = p.c*a + p.s1*b;
                    z = p.c*b - p.s2*a;
                }
                x += 0.5*p.h*v;
                v += p.drift*p.force(x);
            } else if constexpr (M == OU) {
                x += p.drift*(p.bias-x) + eta;
            } else if constexpr (M == Over) {
                x += p.drift*p.force(x) + eta;
            } else {
                const double a = p.h*p.linear + eta;
                x += M == Ito ? x*a : x*a*(1 + 0.5*a);
            }
        }
        if (!std::isfinite(x) || !std::isfinite(v) || !std::isfinite(z)) return false;
        xout[i] = x;
        if (vout) vout[i] = v;
        if (zout) zout[i] = z;
    }
    return true;
}

static py::tuple simulate(int model, Array coefficients, Array x0, Array v0, Array z0,
                          bool thermal, Size frames, Size stride, uint64_t seed, int workers) {
    const Size n = x0.size();
    const bool velocity = model == Under || model == Memory;
    if (model < Over || model > Stratonovich || coefficients.size() != 11 ||
        n < 1 || v0.size() != n || z0.size() != n || frames < 2 || stride < 1 ||
        workers < 1 || workers > 256 || (thermal && model != Memory) ||
        frames > PY_SSIZE_T_MAX / 8 / n)
        throw py::value_error("invalid trajectory parameters");
    const double* a = coefficients.data();
    const Params p{a[0],a[1],a[2],a[3],a[4],a[5],a[6],a[7],a[8],a[9],a[10]};
    Array xs({n, frames}), vs(velocity ? n*frames : 0), zs(model == Memory ? n*frames : 0);
    auto x = xs.mutable_data();
    auto v = vs.mutable_data();
    auto z = zs.mutable_data();
    for (Size i = 0; i < n; ++i) {
        x[i*frames] = x0.data()[i];
        if (velocity) v[i*frames] = v0.data()[i];
        if (model == Memory) z[i*frames] = z0.data()[i];
    }
    constexpr auto kernels = std::array{path<Over>, path<Under>, path<Memory>,
                                        path<OU>, path<Ito>, path<Stratonovich>};
    std::atomic<bool> failed{false};
    {
        py::gil_scoped_release unlock;
        int count = static_cast<int>(std::min<Size>(workers, n));
        auto run = [&](int id) {
            for (Size i = id; i < n && !failed.load(); i += count) {
                Size offset = i*frames;
                if (!kernels[model](p, streams::path_seed(seed, i), frames, stride, x+offset,
                                    velocity ? v+offset : nullptr,
                                    model == Memory ? z+offset : nullptr, thermal))
                    failed = true;
            }
        };
        std::vector<std::thread> pool;
        pool.reserve(count-1);
        try {
            for (int i = 1; i < count; ++i) pool.emplace_back(run, i);
        } catch (...) {
            failed = true;
            for (auto& thread : pool) thread.join();
            throw;
        }
        run(0);
        for (auto& thread : pool) thread.join();
    }
    if (failed) throw std::overflow_error("trajectory diverged; check dt and parameters");
    return py::make_tuple(xs, vs, zs);
}

// NumPy supplies sites and uniforms in the same order as the Python sampler.
static std::pair<int64_t, int64_t> sweep(
        py::array_t<int8_t, py::array::c_style> spins,
        py::array_t<int64_t, py::array::c_style> sites, Array uniforms, Array accept) {
    const Size n = spins.size();
    if (spins.ndim() != 2 || spins.shape(0) < 2 || spins.shape(1) < 2 ||
        sites.size() != n || uniforms.size() != n || accept.size() != 10)
        throw py::value_error("invalid sweep dimensions");
    auto s = spins.mutable_data();
    const Size cols = spins.shape(1);
    int64_t bonds = 0, mag = 0;
    for (Size i = 0; i < n; ++i) {
        const Size k = sites.data()[i];
        if (k < 0 || k >= n) throw py::value_error("invalid site");
        const Size col = k % cols;
        const int neighbors = s[k < cols ? k+n-cols : k-cols]
                            + s[k >= n-cols ? k+cols-n : k+cols]
                            + s[col == 0 ? k+cols-1 : k-1]
                            + s[col == cols-1 ? k-cols+1 : k+1];
        if ((s[k] != 1 && s[k] != -1) || neighbors < -4 || neighbors > 4)
            throw py::value_error("invalid spins");
        const int slot = (s[k] == 1 ? 5 : 0) + (neighbors+4)/2;
        if (uniforms.data()[i] < accept.data()[slot]) {
            mag -= 2*s[k];
            bonds -= 2*s[k]*neighbors;
            s[k] = -s[k];
        }
    }
    return {bonds, mag};
}

// One Wolff cluster per update. Flip on insertion so no visited array is needed.
static py::tuple wolff(py::array_t<int8_t, py::array::c_style> initial,
                       double probability, Size samples, Size burn, Size interval,
                       uint64_t seed) {
    if (initial.ndim() != 2 || initial.shape(0) < 2 || initial.shape(1) < 2 ||
        !(probability >= 0 && probability <= 1) || samples < 2 || burn < 0 ||
        interval < 1 || samples > (PY_SSIZE_T_MAX-burn)/interval ||
        samples > PY_SSIZE_T_MAX/8)
        throw py::value_error("invalid Wolff parameters");
    const Size n = initial.size(), cols = initial.shape(1);
    py::array_t<int8_t> state({initial.shape(0), cols});
    py::array_t<int64_t> bonds(samples), magnet(samples);
    auto s = state.mutable_data();
    auto b = bonds.mutable_data();
    auto m = magnet.mutable_data();
    std::copy_n(initial.data(), n, s);
    int64_t mag = 0, pairs = 0;
    for (Size k = 0; k < n; ++k) {
        if (s[k] != -1 && s[k] != 1) throw py::value_error("expected ±1");
        mag += s[k];
        pairs += s[k]*(s[k%cols == cols-1 ? k-cols+1 : k+1]
                     + s[k >= n-cols ? k-n+cols : k+cols]);
    }
    {
        py::gil_scoped_release release;
        std::mt19937_64 engine(seed);
        std::uniform_int_distribution<Size> site(0, n-1);
        std::uniform_real_distribution<double> uniform(0, 1);
        std::vector<Size> stack;
        stack.reserve(n);
        auto add = [&](Size k) {
            const auto col = k%cols;
            const int sum = s[k < cols ? k+n-cols : k-cols]
                          + s[k >= n-cols ? k-n+cols : k+cols]
                          + s[col == 0 ? k+cols-1 : k-1]
                          + s[col == cols-1 ? k-cols+1 : k+1];
            pairs -= 2*s[k]*sum;
            mag -= 2*s[k];
            s[k] = -s[k];
            stack.push_back(k);
        };
        for (Size step = 0; step < burn + samples*interval; ++step) {
            const Size root = site(engine);
            const int original = s[root];
            add(root);
            while (!stack.empty()) {
                const Size k = stack.back(), col = k%cols;
                stack.pop_back();
                for (Size j : {k < cols ? k+n-cols : k-cols,
                               k >= n-cols ? k-n+cols : k+cols,
                               col == 0 ? k+cols-1 : k-1,
                               col == cols-1 ? k-cols+1 : k+1}) {
                    if (s[j] == original && uniform(engine) < probability) add(j);
                }
            }
            const Size elapsed = step+1-burn;
            if (elapsed > 0 && elapsed%interval == 0) {
                b[elapsed/interval-1] = pairs;
                m[elapsed/interval-1] = mag;
            }
        }
    }
    return py::make_tuple(bonds, magnet, state);
}

void bind_collective(py::module_&);
void bind_sde(py::module_&);
void bind_processes(py::module_&);
void bind_events(py::module_&);
void bind_spins(py::module_&);
void bind_xy(py::module_&);
void bind_coupled(py::module_&);

PYBIND11_MODULE(_native, m) {
    bind_coupled(m);
    bind_xy(m);
    bind_spins(m);
    bind_events(m);
    bind_processes(m);
    bind_sde(m);
    bind_collective(m);
    m.def("wolff", &wolff);
    m.def("sweep", &sweep, py::arg("spins").noconvert(), py::arg("sites"),
          py::arg("uniforms"), py::arg("accept"));
    m.def("simulate", &simulate);
}
