#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace py = pybind11;
namespace {
using Size = py::ssize_t;
using Matrix = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Spin = py::array_t<int8_t, py::array::c_style | py::array::forcecast>;

// With asymmetric couplings the incoming local field defines a rate, not an energy.
Spin kinetic(Spin initial, Matrix j, Matrix field, double kt, Size sweeps,
             Size stride, uint64_t seed) {
    Size n=initial.size();
    if (initial.ndim()!=1 || n<1 || j.ndim()!=2 || j.shape(0)!=n || j.shape(1)!=n ||
        field.size()!=n || sweeps<1 || stride<1 || sweeps%stride || !(kt>0) ||
        sweeps/stride >= PY_SSIZE_T_MAX/n)
        throw py::value_error("invalid kinetic Ising parameters");
    Spin result({sweeps/stride+1,n});
    auto out=result.mutable_data();
    const auto weights=j.data(), bias=field.data();
    std::copy_n(initial.data(),n,out);
    std::vector<int8_t> x(out,out+n);
    {
        py::gil_scoped_release release;
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<Size> site(0,n-1);
        std::uniform_real_distribution<double> uniform;
        for (Size step=0; step<sweeps; ++step) {
            for (Size attempt=0; attempt<n; ++attempt) {
                auto i=site(rng);
                double h=bias[i];
                for (Size k=0; k<n; ++k) h += weights[i*n+k]*x[k];
                x[i] = uniform(rng)<1./(1.+std::exp(-2*h/kt)) ? 1 : -1;
            }
            if ((step+1)%stride==0) std::copy_n(x.data(),n,out+n*((step+1)/stride));
        }
    }
    return result;
}

// Sample the exact conditional distribution of a unit vector in its local field.
Matrix heisenberg(Matrix initial, double j, double kt, Size sweeps, uint64_t seed) {
    if (initial.ndim()!=3 || initial.shape(0)<2 || initial.shape(1)<2 ||
        initial.shape(2)!=3 || !(kt>0) || sweeps<1)
        throw py::value_error("invalid Heisenberg lattice");
    const Size r=initial.shape(0), c=initial.shape(1), n=r*c;
    Matrix result({r,c,Size(3)});
    auto x=result.mutable_data();
    std::copy_n(initial.data(),initial.size(),x);
    {
        py::gil_scoped_release release;
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<Size> site(0,n-1);
        std::uniform_real_distribution<double> uniform;
        for (Size step=0; step<sweeps; ++step) {
            for (Size attempt=0; attempt<n; ++attempt) {
                const Size k=site(rng), col=k%c;
                const Size a=3*((k+c)%n), b=3*((k+n-c)%n);
                const Size d=3*(col ? k-1 : k+c-1), e=3*(col+1==c ? k+1-c : k+1);
                double h[3];
                for (int m=0; m<3; ++m)
                    h[m]=j*(x[a+m]+x[b+m]+x[d+m]+x[e+m]);
                const double rho=std::hypot(h[0],h[1]), norm=std::hypot(rho,h[2]);
                const double ct=norm>0 ? h[2]/norm : 1., st=norm>0 ? rho/norm : 0.;
                const double cp=rho>0 ? h[0]/rho : 1., sp=rho>0 ? h[1]/rho : 0.;
                const double beta=norm/kt, u=uniform(rng);
                const double z=beta==0 ? 1.-2*u : 1.+std::log1p(u*std::expm1(-2*beta))/beta;
                const double radius=std::sqrt(std::max(0.,1-z*z));
                const double phi=6.283185307179586*uniform(rng);
                const double v=radius*std::cos(phi), w=radius*std::sin(phi);
                x[3*k] = cp*(ct*v+st*z)-sp*w;
                x[3*k+1] = sp*(ct*v+st*z)+cp*w;
                x[3*k+2] = ct*z-st*v;
            }
        }
    }
    return result;
}
} // namespace

void bind_collective(py::module_& m) {
    m.def("kinetic", &kinetic);
    m.def("heisenberg", &heisenberg);
}
