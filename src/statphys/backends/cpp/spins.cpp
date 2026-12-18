#include <pybind11/numpy.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

namespace py = pybind11;
namespace {
using Size = py::ssize_t;
using Spin = int8_t;
using Matrix = py::array_t<Spin, py::array::c_style | py::array::forcecast>;
using Vec = py::array_t<double, py::array::c_style | py::array::forcecast>;
using RNG = std::mt19937_64;

struct Square {
    Size rows, cols, n;
    std::vector<std::array<Size,4>> adj;

    explicit Square(Matrix a) {
        if (a.ndim()!=2 || a.shape(0)<2 || a.shape(1)<2)
            throw py::value_error("expected a rectangular spin array");
        rows = a.shape(0);
        cols = a.shape(1);
        n = a.size();
        adj.reserve(n);
        for (Size k=0; k<n; ++k) {
            if (std::abs(int(a.data()[k]))!=1) throw py::value_error("expected +/-1");
            adj.push_back({(k+cols)%n, k%cols==cols-1 ? k+1-cols : k+1,
                           (k+n-cols)%n, k%cols==0 ? k+cols-1 : k-1});
        }
    }
    int neighbors(const Spin* s, Size k) const {
        auto b = adj[k];
        return s[b[0]]+s[b[1]]+s[b[2]]+s[b[3]];
    }
    int64_t energy(const Spin* s) const {
        int64_t total = 0;
        for (Size k=0; k<n; ++k) total -= s[k]*(s[adj[k][0]]+s[adj[k][1]]);
        return total;
    }
};

double uniform(RNG& rng) { return std::generate_canonical<double,53>(rng); }

Size root(std::vector<Size>& parent, Size k) {
    while (parent[k]!=k) {
        parent[k] = parent[parent[k]];
        k = parent[k];
    }
    return k;
}

void swendsen(const Square& g, Spin* s, double p, RNG& rng,
              std::vector<Size>& parent, std::vector<Spin>& signs) {
    std::iota(parent.begin(), parent.end(), 0);
    for (Size k=0; k<g.n; ++k) {
        for (int d=0; d<2; ++d) {
            Size b = g.adj[k][d];
            if (s[k]==s[b] && uniform(rng)<p) {
                Size a = root(parent,k), c = root(parent,b);
                parent[a] = c;
            }
        }
    }
    for (Size k=0; k<g.n; ++k)
        if (parent[k]==k) signs[k] = uniform(rng)<.5 ? 1 : -1;
    for (Size k=0; k<g.n; ++k) s[k] = signs[root(parent,k)];
}

void local(const Square& g, Spin* s, double beta, double j, double field,
           int algorithm, RNG& rng) {
    std::uniform_int_distribution<Size> site(0,g.n-1);
    for (Size trial=0; trial<g.n; ++trial) {
        Size k = site(rng);
        if (algorithm==1) {
            // Opposite neighbors exchange. Shared bonds do not change.
            Size b = g.adj[k][rng() & 3];
            if (s[k]==s[b]) continue;
            int shared = std::count(g.adj[k].begin(), g.adj[k].end(), b);
            double de = 2*j*(s[k]*g.neighbors(s,k)+s[b]*g.neighbors(s,b)+2*shared);
            if (uniform(rng)<.5*std::exp(-beta*std::max(0.,de))) std::swap(s[k],s[b]);
        } else {
            double de = 2*s[k]*(j*g.neighbors(s,k)+field);
            double p = algorithm==0 ? 1./(1.+std::exp(beta*de))
                                    : .5*std::exp(-beta*std::max(0.,de));
            if (uniform(rng)<p) s[k] = -s[k];
        }
    }
}

// One temperature for fixed-temperature updates, several for replica exchange.
py::tuple spin_run(Matrix initial, Vec betas, double j, double field,
                   Size samples, Size burn, Size interval, int algorithm, uint64_t seed) {
    Square g(initial);
    const Size m = betas.size();
    if (m<1 || samples<1 || burn<0 || interval<1 || samples>(PY_SSIZE_T_MAX-burn)/interval ||
        m>PY_SSIZE_T_MAX/g.n || samples>PY_SSIZE_T_MAX/8/m || algorithm<0 || algorithm>3 ||
        (algorithm==2 && (j<=0 || field!=0)) || (m>1 && algorithm!=3))
        throw py::value_error("invalid Ising run");
    std::vector<double> beta(betas.data(), betas.data()+m);
    for (double x : beta)
        if (!(x>0) || !std::isfinite(x)) throw py::value_error("invalid inverse temperature");
    Vec energy({m,samples});
    py::array_t<int64_t> mag({m,samples}), accepted(m-1), proposed(m-1);
    Matrix final({m,g.rows,g.cols});
    auto states = final.mutable_data();
    auto e = energy.mutable_data();
    auto z = mag.mutable_data();
    auto accept = accepted.mutable_data();
    auto moves = proposed.mutable_data();
    std::fill_n(accept,m-1,0);
    std::fill_n(moves,m-1,0);
    for (Size r=0; r<m; ++r) std::copy_n(initial.data(),g.n,states+r*g.n);
    {
        py::gil_scoped_release unlock;
        RNG rng(seed);
        std::vector<Size> parent(g.n);
        std::vector<Spin> signs(g.n);
        std::vector<double> energies(m);
        std::vector<int64_t> magnet(m);
        for (Size step=0; step<burn+samples*interval; ++step) {
            for (Size r=0; r<m; ++r) {
                Spin* s = states+r*g.n;
                if (algorithm==2)
                    swendsen(g,s,-std::expm1(-2*j*beta[r]),rng,parent,signs);
                else local(g,s,beta[r],j,field,algorithm,rng);
                magnet[r] = std::accumulate(s,s+g.n,int64_t(0));
                energies[r] = j*g.energy(s)-field*magnet[r];
            }
            for (Size r=(m==2 ? 0 : step%2); r+1<m; r+=2) {
                ++moves[r];
                const double log_ratio = (beta[r]-beta[r+1])*(energies[r]-energies[r+1]);
                if (std::log(uniform(rng))<log_ratio) {
                    ++accept[r];
                    std::swap(energies[r],energies[r+1]);
                    std::swap(magnet[r],magnet[r+1]);
                    std::swap_ranges(states+r*g.n,states+(r+1)*g.n,states+(r+1)*g.n);
                }
            }
            const Size elapsed = step+1-burn;
            if (elapsed>0 && elapsed%interval==0) {
                for (Size r=0; r<m; ++r) {
                    Size idx = r*samples+elapsed/interval-1;
                    e[idx] = energies[r];
                    z[idx] = magnet[r];
                }
            }
        }
    }
    return py::make_tuple(energy,mag,final,accepted,proposed);
}

py::tuple wang_landau(Matrix initial, Size limit, Size check, double flatness,
                      double tolerance, uint64_t seed) {
    Square g(initial);
    if (g.rows!=g.cols || g.rows%2 || limit<1 || check<1 ||
        !(flatness>0 && flatness<1 && tolerance>0 && tolerance<1))
        throw py::value_error("expected even square lattice and valid WL parameters");
    // E/J = -2N + 4k. Only the one-bond-pair defects k=1,N-1 are impossible.
    Vec log_g(g.n+1);
    py::array_t<int64_t> histogram(g.n+1);
    auto logdos = log_g.mutable_data();
    auto visits = histogram.mutable_data();
    std::fill_n(logdos,g.n+1,0.);
    std::fill_n(visits,g.n+1,0);
    Size steps = 0;
    double factor = 1.;
    std::vector<Spin> s(initial.data(), initial.data()+g.n);
    {
        py::gil_scoped_release unlock;
        RNG rng(seed);
        std::uniform_int_distribution<Size> site(0,g.n-1);
        Size bin = (g.energy(s.data())+2*g.n)/4;
        Size stage = 0;
        while (steps<limit && factor>tolerance) {
            Size k = site(rng);
            Size dest = bin + s[k]*g.neighbors(s.data(),k)/2;
            if (std::log(uniform(rng)) < logdos[bin]-logdos[dest]) {
                s[k] = -s[k];
                bin = dest;
            }
            logdos[bin] += factor;
            ++visits[bin];
            ++steps;
            if (++stage%check) continue;
            int64_t minimum = visits[0];
            for (Size b=2; b<=g.n; ++b)
                if (b!=g.n-1) minimum = std::min(minimum,visits[b]);
            if (minimum >= flatness*stage/(g.n-1)) {
                factor *= .5;
                if (factor>tolerance && steps<limit) {
                    std::fill_n(visits,g.n+1,0);
                    stage = 0;
                }
            }
        }
    }
    return py::make_tuple(log_g,histogram,steps,factor);
}
} // namespace

void bind_spins(py::module_& m) {
    m.def("spin_run", &spin_run);
    m.def("wang_landau", &wang_landau);
}
