#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>

namespace py = pybind11;
namespace {
using Size = py::ssize_t;
using Real = py::array_t<double, py::array::c_style | py::array::forcecast>;
using States = py::array_t<int64_t, py::array::c_style | py::array::forcecast>;

void check_shape(Size steps, Size paths) {
    if (steps < 0 || paths < 1 || steps >= PY_SSIZE_T_MAX/8/paths)
        throw py::value_error("invalid process dimensions");
}

// Strict upper bound skips zero-probability entries, even at a CDF tie.
States chain(Real cdf, States initial, Size steps, uint64_t seed) {
    if (cdf.ndim()!=2 || cdf.shape(0)<1 || cdf.shape(0)!=cdf.shape(1) ||
        initial.ndim()!=1) throw py::value_error("invalid Markov chain");
    const Size n=cdf.shape(0), p=initial.size();
    check_shape(steps,p);
    const double* rows=cdf.data();
    for (Size i=0; i<n; ++i) {
        double last=0;
        for (Size j=0; j<n; ++j) {
            const double u=rows[i*n+j];
            if (!(u>=last && u<=1.)) throw py::value_error("invalid transition CDF");
            last=u;
        }
        if (last!=1.) throw py::value_error("incomplete transition CDF");
    }
    States out({steps+1,p});
    int64_t* x=out.mutable_data();
    std::copy_n(initial.data(),p,x);
    for (Size k=0; k<p; ++k)
        if (x[k]<0 || x[k]>=n) throw py::value_error("state index out of range");
    {
        py::gil_scoped_release release;
        std::mt19937_64 rng(seed);
        for (Size i=p; i<(steps+1)*p; ++i) {
            const double* row=rows+x[i-p]*n;
            const double u=static_cast<double>(rng() >> 11)*0x1.0p-53;
            x[i]=std::upper_bound(row,row+n,u)-row;
        }
    }
    return out;
}

// Resolve every event within a time bin, then propagate to its right endpoint.
// Reversal paths integrate a signed velocity. Shot paths integrate exponential tails.
Real poisson_grid(bool reversal, Size steps, Size paths, double dt, double rate,
                  double amplitude, double decay, double initial, Size cap, uint64_t seed) {
    check_shape(steps,paths);
    if (!(dt>0) || !(rate>=0) || !(decay>=0) || cap<1 ||
        !std::isfinite(dt) || !std::isfinite(dt*steps) || !std::isfinite(rate) ||
        !std::isfinite(decay) || !std::isfinite(amplitude) || !std::isfinite(initial))
        throw py::value_error("invalid event parameters");
    Real out({steps+1,paths});
    double* x=out.mutable_data();
    {
        py::gil_scoped_release release;
        std::mt19937_64 rng(seed);
        std::exponential_distribution<double> exponential;
        const auto next = [&] {
            return rate==0 ? std::numeric_limits<double>::infinity() : exponential(rng)/rate;
        };
        const double factor=std::exp(-decay*dt);
        for (Size path=0; path<paths; ++path) {
            double value=initial, velocity=(reversal && (rng()&1)) ? -amplitude : amplitude;
            double wait=next();
            Size events=0;
            x[path]=value;
            for (Size i=1; i<=steps; ++i) {
                double remaining=dt;
                while (wait<=remaining) {
                    if (++events>cap) throw std::runtime_error("max_events exceeded on one path");
                    if (reversal) {
                        value+=velocity*wait;
                        velocity=-velocity;
                    } else {
                        value=value*std::exp(-decay*wait)+amplitude;
                    }
                    remaining-=wait;
                    wait=next();
                }
                if (reversal) value+=velocity*remaining;
                else value*=remaining==dt ? factor : std::exp(-decay*remaining);
                wait-=remaining;
                x[i*paths+path]=value;
            }
        }
    }
    return out;
}
} // namespace

void bind_processes(py::module_& m) {
    m.def("markov_chain", &chain);
    m.def("poisson_grid", &poisson_grid);
}
