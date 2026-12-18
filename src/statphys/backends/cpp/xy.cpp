#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <optional>
#include <random>
#include <cmath>
#include <vector>

namespace py = pybind11;
namespace {
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Size = py::ssize_t;
constexpr double pi = 3.14159265358979323846;
constexpr double tau = 2 * pi;

double wrap(double x) {
    if (x >= -pi && x < pi) return x;
    if (x >= pi && x < 3*pi) return x - tau;
    if (x < -pi && x >= -3*pi) return x + tau;
    double y = std::remainder(x, tau);
    return y == pi ? -pi : y;
}

double angle(double x) {
    if (x>=0 && x<tau) return x;
    if (x<0 && x>=-tau) return x+tau;
    double u = std::fmod(x,tau);
    return u<0 ? u+tau : u;
}

using Bonds = std::array<double,4>;
using Drive = std::array<double,3>;
struct Lattice {
    const Size rows, cols;
    const Bonds bonds;
    const double half_angle;
    const std::optional<double> alpha;
    const Drive drive;
    std::vector<double> x, y;

    void project(const double* a) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(rows*cols >= 32768)
#endif
        for (Size k = 0; k < rows*cols; ++k) {
            x[k] = std::cos(a[k]);
            y[k] = std::sin(a[k]);
        }
    }

    std::array<Size,4> neighbors(Size k) const {
        const Size c=k%cols;
        return {c+1==cols ? k+1-cols : k+1, k<cols ? k+rows*cols-cols : k-cols,
                c==0 ? k+cols-1 : k-1, k+cols>=rows*cols ? c : k+cols};
    }

    bool visible(int d, double theta) const {
        // Inputs are reduced to [0, 2 pi). Symmetric boundary ties stay outside.
        const double diff = std::abs(d*pi/2-theta);
        return half_angle == pi || std::min(diff,tau-diff) < half_angle*(1-1e-15);
    }

    double weight(int d, double theta) const {
        return bonds[d]*(alpha ? std::exp(*alpha*std::cos(d*pi/2-theta))
                               : double(visible(d,theta)));
    }

    double trial(const double* a, Size k, double proposed, int rule) const {
        const auto nbr = neighbors(k);
        const double old = a[k];
        double delta = 0.;
        for (int d=0; d<4; ++d) {
            const double other=a[nbr[d]];
            const double c0=std::cos(old-other), c1=std::cos(proposed-other);
            const double w0=weight(d,old), w1=weight(d,proposed);
            if (rule==0) delta += .5*(w0+w1)*(c0-c1);
            else delta += w0*c0-w1*c1;
            if (rule==2) delta += weight((d+2)%4,other)*(c0-c1);
        }
        return delta;
    }

    // Undriven hard cones have no bond rotations. Keep the four loads
    // contiguous in each row interior and handle the periodic seam separately.
    template<bool Full>
    void static_torque(double* force, const double* a) const {
        const double* const X=x.data();
        const double* const Y=y.data();
        const auto site = [&](Size k, Size east, Size north, Size west, Size south) {
            const double e = Full ? bonds[0] : bonds[0]*double(visible(0,a[k]));
            const double n = Full ? bonds[1] : bonds[1]*double(visible(1,a[k]));
            const double w = Full ? bonds[2] : bonds[2]*double(visible(2,a[k]));
            const double s = Full ? bonds[3] : bonds[3]*double(visible(3,a[k]));
            const double sx=e*X[east]+n*X[north]+w*X[west]+s*X[south];
            const double sy=e*Y[east]+n*Y[north]+w*Y[west]+s*Y[south];
            force[k] = X[k]*sy-Y[k]*sx;
        };
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(rows*cols >= 32768)
#endif
        for (Size r=0; r<rows; ++r) {
            const Size first=r*cols, last=first+cols-1;
            const Size north = r==0 ? (rows-1)*cols : -cols;
            const Size south = r+1==rows ? -(rows-1)*cols : cols;
            site(first,first+1,first+north,last,first+south);
            for (Size k=first+1; k<last; ++k)
                site(k,k+1,k+north,k-1,k+south);
            site(last,first,last+north,last-1,last+south);
        }
    }

    void torque(double* force, const double* a, double time) const {
        if (!alpha && (drive[2]==0 || (drive[0]==0 && drive[1]==0))) {
            if (half_angle==pi) static_torque<true>(force,a);
            else static_torque<false>(force,a);
            return;
        }
        const double phase = std::sin(time*drive[2]);
        const Bonds shifts{drive[0]*phase,drive[1]*phase,-drive[0]*phase,-drive[1]*phase};
        Bonds cs, sn;
        for (int d=0; d<4; ++d) {
            cs[d] = std::cos(shifts[d]);
            sn[d] = std::sin(shifts[d]);
        }
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(rows*cols >= 32768)
#endif
        for (Size k=0; k<rows*cols; ++k) {
            const auto nbr = neighbors(k);
            const Bonds projection{x[k],y[k],-x[k],-y[k]};
            double sx=0, sy=0;
            for (int d=0; d<4; ++d) {
                const Size b=nbr[d];
                const double p=projection[d];
                const double weight_d = bonds[d]*(alpha ? std::exp(*alpha*p)
                                                       : double(visible(d,a[k])));
                sx += weight_d*(cs[d]*x[b]-sn[d]*y[b]);
                sy += weight_d*(sn[d]*x[b]+cs[d]*y[b]);
            }
            force[k] = x[k]*sy-y[k]*sx;
        }
    }

    double measure(int code, const double* a) const {
        const double n = double(rows*cols);
        double v = 0, w = 0;
        if (code == 0) {
            for (Size i = 0; i < rows*cols; ++i) {
                v += x[i];
                w += y[i];
            }
            return std::hypot(v, w)/n;
        }
        if (code == 4) {
            for (Size k=0; k<rows*cols; ++k) {
                auto nbr = neighbors(k);
                for (int d=0; d<4; ++d)
                    v -= weight(d,a[k])*(x[k]*x[nbr[d]]+y[k]*y[nbr[d]]);
            }
            return v;
        }
        if (code==5 || code==6) {
            for (Size k=0; k<rows*cols; k+=cols) v += code==5 ? x[k] : y[k];
            return v/rows;
        }
        for (Size r = 0; r < rows; ++r) {
            const Size north = (r==0 ? rows-1 : r-1)*cols;
            for (Size c = 0; c < cols; ++c) {
                const Size k = r*cols+c;
                const Size right = c+1 == cols ? 0 : c+1;
                const Size e = r*cols+right, u = north+c, ne = north+right;
                if (code == 1) {
                    v += x[k]*(x[e]+x[u])+y[k]*(y[e]+y[u]);
                } else {
                    const double circulation = wrap(a[e]-a[k]) + wrap(a[ne]-a[e])
                                             - wrap(a[ne]-a[u]) - wrap(a[u]-a[k]);
                    v += std::abs(std::round(circulation/tau));
                }
            }
        }
        return code == 1 ? v/(2*n) : v/n;
    }
};

py::tuple advance(Array initial, Array noise, double h, double sigma, double kt,
                  Bonds coupling, double half_angle, Size stride, Size offset,
                  double entropy, const std::vector<int>& codes,
                  std::optional<double> alpha, Drive drive, double dt, Size start, bool heun, bool before) {
    const Size n = initial.size(), m = static_cast<Size>(codes.size());
    bool record = std::find(codes.begin(), codes.end(), 3) != codes.end();
    if (initial.ndim()!=2 || initial.shape(0)<2 || initial.shape(1)<2 ||
        noise.ndim()!=3 || noise.shape(1)!=initial.shape(0) ||
        noise.shape(2)!=initial.shape(1) || stride<1 || offset<0 || offset>=stride ||
        noise.shape(0)>PY_SSIZE_T_MAX-offset || (record && !(kt>0)) || m>7)
        throw py::value_error("invalid XY chunk");
    for (int code : codes)
        if (code<0 || code>6) throw py::value_error("unknown observable");
    const Size steps = noise.shape(0), rows = initial.shape(0), cols = initial.shape(1);
    if (before) offset = offset==0 ? stride-1 : offset-1;
    if (steps>PY_SSIZE_T_MAX-offset) throw py::value_error("stride too large");
    Array result({rows, cols}), values({(offset+steps)/stride, m});
    auto a = result.mutable_data();
    auto out = values.mutable_data();
    const double* z = noise.data();
    std::copy_n(initial.data(), n, a);
    {
        py::gil_scoped_release release;
        Lattice lattice{rows, cols, coupling, half_angle, alpha, drive, std::vector<double>(n),
                        std::vector<double>(n)};
        std::vector<double> f(n), next(n), delta(record ? n : 0);
        std::vector<double> predictor(heun ? n : 0);
        lattice.project(a);
        lattice.torque(f.data(),a,dt*start);
        auto observe = [&] {
            for (int code : codes)
                *out++ = code == 3 ? entropy/kt : lattice.measure(code,a);
            entropy = 0.;
        };
        for (Size step = 0; step < steps; ++step) {
            if (before && offset+1==stride) observe();
            const double end = dt*(double(start)+step+1);
            if (heun) {
#ifdef _OPENMP
                #pragma omp parallel for schedule(static) if(n >= 32768)
#endif
                for (Size k=0; k<n; ++k)
                    predictor[k] = angle(a[k]+h*f[k]+sigma*z[step*n+k]);
                lattice.project(predictor.data());
                lattice.torque(next.data(),predictor.data(),end);
            }
#ifdef _OPENMP
            #pragma omp parallel for schedule(static) if(n >= 32768)
#endif
            for (Size k = 0; k < n; ++k) {
                const double drift = heun ? .5*(f[k]+next[k]) : f[k];
                const double dx = h*drift + sigma*z[step*n+k];
                if (record) delta[k] = dx;
                a[k] = angle(a[k]+dx);
            }
            lattice.project(a);
            lattice.torque(next.data(),a,end);
            if (record) {
                // Log ratio of lifted Gaussian forward and reverse Euler steps.
                double sum = 0;
                for (Size k = 0; k < n; ++k)
                    sum += (f[k]+next[k])*(.5*delta[k]+.25*h*(next[k]-f[k]));
                entropy += sum/n;
            }
            f.swap(next);
            if (++offset == stride) {
                if (!before) observe();
                offset = 0;
            }
        }
    }
    return py::make_tuple(result, values, entropy);
}

py::tuple cone_mc(Array initial, Bonds bonds, double half_angle, std::optional<double> alpha,
                  double kt, double width, Size steps, Size burn, Size stride,
                  int rule, uint64_t seed, bool before) {
    if (initial.ndim()!=2 || initial.shape(0)<2 || initial.shape(1)<2 ||
        !(kt>0) || !(width>0) || stride<1 || steps<1 || steps%stride ||
        burn<0 || steps>PY_SSIZE_T_MAX-burn || steps/stride>PY_SSIZE_T_MAX/32 ||
        rule<0 || rule>2) throw py::value_error("invalid cone MC parameters");
    const Size n=initial.size(), rows=initial.shape(0), cols=initial.shape(1);
    Lattice g{rows,cols,bonds,half_angle,alpha,{},std::vector<double>(n),std::vector<double>(n)};
    Array result({rows,cols}), values({steps/stride, Size(4)});
    auto a=result.mutable_data();
    std::copy_n(initial.data(),n,a);
    auto out=values.mutable_data();
    {
        py::gil_scoped_release release;
        std::mt19937_64 rng(seed);
        std::uniform_int_distribution<Size> site(0,n-1);
        std::uniform_real_distribution<double> turn(-width,width), uniform;
        auto observe = [&] {
            g.project(a);
            for (int code : {0,4,5,6}) *out++=g.measure(code,a);
        };
        for (Size step=0; step<burn+steps; ++step) {
            if (before && step>=burn && (step-burn)%stride==0) observe();
            const Size k=site(rng);
            const double proposed=angle(a[k]+turn(rng));
            const double delta=g.trial(a,k,proposed,rule);
            if (uniform(rng)<1./(1.+std::exp(delta/kt))) a[k]=proposed;
            if (!before && step>=burn && (step-burn+1)%stride==0) observe();
        }
    }
    return py::make_tuple(result,values);
}
} // namespace

void bind_xy(py::module_& m) {
#ifdef _OPENMP
    m.attr("openmp") = true;
#else
    m.attr("openmp") = false;
#endif
    m.def("xy_advance", &advance);
    m.def("cone_mc", &cone_mc);
    m.def("cone_delta", [](Array a, Bonds bonds, double half_angle, std::optional<double> alpha,
                           Size k, double proposed, int rule) {
        if (a.ndim()!=2 || a.shape(0)<2 || a.shape(1)<2 || k<0 || k>=a.size() ||
            rule<0 || rule>2) throw py::value_error("invalid cone proposal");
        Lattice g{a.shape(0),a.shape(1),bonds,half_angle,alpha,{},{},{}};
        return g.trial(a.data(),k,angle(proposed),rule);
    });
}
