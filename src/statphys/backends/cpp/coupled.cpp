// Matrix-free ring and directed CSR springs. Inputs are private solver buffers.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace py = pybind11;

namespace {
using D = py::array_t<double, py::array::c_style>;
using I = py::array_t<std::int64_t, py::array::c_style>;
using Size = py::ssize_t;

void advance(D position, D velocity, D noise, D weights, I offsets, I columns,
             double spring, double pin, double drift, double half,
             double decay, double sigma) {
    const Size n = position.size();
    const bool inertial = velocity.size() != 0;
    const bool ring = offsets.size() == 0;
    if (n == 0 || noise.ndim() != 2 || noise.shape(1) != n ||
        (inertial && velocity.size() != n))
        throw py::value_error("Inconsistent state or noise shape");
    const Size rows = ring ? n : offsets.size()-1;
    const auto* ind = columns.data();
    const auto* ptr = offsets.data();
    const auto* w = weights.data();
    if (!ring) {
        if (rows <= 0 || n%rows || columns.size()!=weights.size() ||
            ptr[0]!=0 || ptr[rows]!=weights.size())
            throw py::value_error("Inconsistent CSR shape");
        for (Size i=0; i<rows; ++i)
            if (ptr[i]>ptr[i+1]) throw py::value_error("Invalid CSR offsets");
        for (Size j=0; j<weights.size(); ++j)
            if (ind[j]<0 || ind[j]>=rows) throw py::value_error("Invalid CSR index");
    }
    const Size width = n/rows, steps = noise.shape(0);
    auto* x = position.mutable_data();
    auto* v = velocity.mutable_data();
    const auto* z = noise.data();
    py::gil_scoped_release release;
    std::vector<double> f(n);
    auto force = [&]() {
        if (ring) {
            for (Size i=0; i<n; ++i) {
                const double l = x[i==0 ? n-1 : i-1], r = x[i==n-1 ? 0 : i+1];
                f[i] = spring*((l-x[i])+(r-x[i])) - pin*x[i];
            }
        } else {
            for (Size i=0; i<rows; ++i) {
                for (Size a=0; a<width; ++a) {
                    const Size k = i*width+a;
                    double sum = -pin*x[k];
                    for (auto j=ptr[i]; j<ptr[i+1]; ++j)
                        sum += w[j]*(x[ind[j]*width+a]-x[k]);
                    f[k] = sum;
                }
            }
        }
    };
    if (inertial) force();
    for (Size t=0; t<steps; ++t, z+=n) {
        if (inertial) {
            // BAOAB with an exact Ornstein-Uhlenbeck thermostat.
            for (Size i=0; i<n; ++i) {
                const double u = v[i]+drift*f[i];
                const double mid = x[i]+half*u;
                v[i] = decay*u+sigma*z[i];
                x[i] = mid+half*v[i];
            }
            force();
            for (Size i=0; i<n; ++i) v[i] += drift*f[i];
        } else {
            force();
            for (Size i=0; i<n; ++i) x[i] += drift*f[i]+sigma*z[i];
        }
    }
}
}  // namespace

void bind_coupled(py::module_& m) {
    m.def("coupled_advance", &advance, py::arg("x").noconvert(), py::arg("v").noconvert(),
          py::arg("noise").noconvert(), py::arg("weights").noconvert(),
          py::arg("offsets").noconvert(), py::arg("indices").noconvert(),
          py::arg("spring"), py::arg("pin"), py::arg("drift"), py::arg("half"),
          py::arg("decay"), py::arg("sigma"));
}
