#include "streams.hpp"
#include <pybind11/numpy.h>
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace py = pybind11;
namespace {
using Size = py::ssize_t;
using Input = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Output = py::array_t<double, py::array::c_style>;

// All Python arrays and scratch buffers are acquired before releasing the GIL.
// One invocation advances a contiguous range of globally indexed paths.
struct Grid {
    Size paths, steps, stride, frames, d, m;
    const double *initial, *noise;
    double *out, *m2;
    uint64_t seed, offset;

    Grid(const Input& x0, const Input& z, Output& values, Output& sums,
         Size drivers, Size n, Size every, uint64_t key, uint64_t start)
        : steps(n), stride(every), m(drivers), seed(key), offset(start) {
        if (x0.ndim()!=2 || !x0.size() || m<1 || steps<1 || stride<1 ||
            steps%stride || steps==PY_SSIZE_T_MAX)
            throw py::value_error("invalid SDE grid");
        paths=x0.shape(0);
        d=x0.shape(1);
        frames=1+steps/stride;
        if (z.size() && (z.ndim()!=3 || z.shape(0)!=paths ||
                         z.shape(1)!=steps || z.shape(2)!=m))
            throw py::value_error("invalid SDE draws");
        if (values.ndim()!=3 || values.shape(0)!=(sums.size() ? 1 : paths) ||
            values.shape(1)!=frames || values.shape(2)!=d ||
            (sums.size() && (sums.ndim()!=3 || sums.shape(0)!=frames ||
                             sums.shape(1)!=d || sums.shape(2)!=d)))
            throw py::value_error("invalid SDE output buffers");
        initial=x0.data();
        noise=z.size() ? z.data() : nullptr;
        out=values.mutable_data();
        m2=sums.size() ? sums.mutable_data() : nullptr;
    }

    void record(Size p, Size frame, const double* x, double* delta) const {
        for (Size i=0; i<d; ++i)
            if (!std::isfinite(x[i])) throw std::overflow_error("nonfinite SDE state");
        if (!m2) {
            std::copy_n(x,d,out+(p*frames+frame)*d);
            return;
        }
        // Vector Welford update, using the same delta on both axes for symmetry.
        double* mean=out+frame*d;
        double* scatter=m2+frame*d*d;
        if (p==0) {
            std::copy_n(x,d,mean);
            return;
        }
        const double weight=double(p)/(p+1);
        for (Size i=0; i<d; ++i) {
            delta[i]=x[i]-mean[i];
            mean[i]+=delta[i]/(p+1);
        }
        for (Size i=0; i<d; ++i)
            for (Size j=0; j<d; ++j)
                scatter[i*d+j]+=weight*(delta[i]*delta[j]);
    }
};

template<Size D=0, Size M=0>
struct Affine {
    const double *matrix, *shift, *root;
    Size rows, columns;

    void operator()(const double* x, const double* z, double* y) const {
        const Size d=D ? D : rows, m=M ? M : columns;
        for (Size i=0; i<d; ++i) {
            double v=shift[i];
            for (Size j=0; j<d; ++j) v+=matrix[i*d+j]*x[j];
            for (Size j=0; j<m; ++j) v+=root[i*m+j]*z[j];
            y[i]=v;
        }
    }
};

struct Polynomial {
    const double *a, *b;
    Size na, nb;
    double h, sqrt_h;
    int method;

    static double eval(const double* c, Size n, double x) {
        double v=c[n-1];
        for (Size i=n-1; i>0; --i) v=v*x+c[i-1];
        return v;
    }
    void operator()(const double* x, const double* z, double* y) const {
        const double dw=sqrt_h*z[0], g=eval(b,nb,x[0]);
        double dx=h*eval(a,na,x[0])+dw*g;
        if (method==1) {
            const double pred=x[0]+dx;
            dx=0.5*(dx+h*eval(a,na,pred)+dw*eval(b,nb,pred));
        } else if (method==2) {
            double dg=0.;
            for (Size i=nb-1; i>0; --i) dg=dg*x[0]+i*b[i];
            dx+=0.5*g*dg*(dw*dw-h);
        }
        y[0]=x[0]+dx;
    }
};

// Marsaglia and Tsang, J. Stat. Softw. 5(8), 2000, doi:10.18637/jss.v005.i08.
// Equal-area strips under the unnormalized Gaussian bell. The bottom strip
// also covers the tail. Index, sign and magnitude use disjoint engine bits.
class Normal {
    static constexpr double cutoff=3.442619855899;
    double width[128], inner[128], density[128];

    static double uniform(std::mt19937_64& engine) {
        return static_cast<double>(engine() >> 11)*0x1.0p-53;
    }

public:
    Normal() {
        width[127]=cutoff;
        density[127]=std::exp(-.5*cutoff*cutoff);
        const double area=cutoff*density[127]+
            std::sqrt(.5*std::acos(-1.))*std::erfc(cutoff/std::sqrt(2.));
        width[0]=area/density[127];
        inner[0]=cutoff;
        density[0]=1.;
        for (int i=127; i>1; --i) {
            density[i-1]=density[i]+area/width[i];
            inner[i]=width[i-1]=std::sqrt(-2.*std::log(density[i-1]));
        }
        inner[1]=0.;
    }

    double operator()(std::mt19937_64& engine) const {
        for (;;) {
            const uint64_t bits=engine();
            const unsigned i=bits & 127u;
            const double sign=(bits & 128u) ? -1. : 1.;
            const double x=static_cast<double>(bits >> 11)*0x1.0p-53*width[i];
            if (x<inner[i]) return sign*x;
            if (!i) {
                // Reject from a shifted exponential. Log arguments are in (0,1].
                double t;
                do {
                    t=-std::log(1.-uniform(engine))/cutoff;
                } while (-2.*std::log(1.-uniform(engine))<t*t);
                return sign*(cutoff+t);
            }
            const double y=density[i]+uniform(engine)*(density[i-1]-density[i]);
            if (y<std::exp(-.5*x*x)) return sign*x;
        }
    }
};

template<class Step>
void simulate(const Grid& grid, Step advance) {
    std::vector<double> x(grid.d), y(grid.d), delta(grid.d), draws(grid.m);
    static const Normal normal;
    py::gil_scoped_release release;
    for (Size p=0; p<grid.paths; ++p) {
        std::copy_n(grid.initial+p*grid.d,grid.d,x.data());
        std::mt19937_64 engine(streams::path_seed(grid.seed,grid.offset+p));
        grid.record(p,0,x.data(),delta.data());
        Size tick=0;
        for (Size frame=1; frame<grid.frames; ++frame) {
            for (Size k=0; k<grid.stride; ++k, ++tick) {
                const double* z=draws.data();
                if (grid.noise) z=grid.noise+(p*grid.steps+tick)*grid.m;
                else for (auto& value : draws) value=normal(engine);
                advance(x.data(),z,y.data());
                x.swap(y);
            }
            grid.record(p,frame,x.data(),delta.data());
        }
    }
}

void integrate(Input x0, Input z, Output values, Output sums, Size steps, Size stride,
               uint64_t seed, uint64_t start, Input a, Input b, Input shift, double dt, int method) {
    if (method==-1) {
        if (a.ndim()!=2 || b.ndim()!=2 || a.shape(0)!=a.shape(1) ||
            a.shape(0)!=b.shape(0) || shift.size()!=a.shape(0))
            throw py::value_error("invalid affine map");
        Grid g(x0,z,values,sums,b.shape(1),steps,stride,seed,start);
        if (g.d!=a.shape(0)) throw py::value_error("inconsistent state dimension");
        // The two-coordinate case includes coupled OU and inertial systems.
        if (g.d==2 && g.m==2)
            simulate(g,Affine<2,2>{a.data(),shift.data(),b.data(),g.d,g.m});
        else
            simulate(g,Affine<>{a.data(),shift.data(),b.data(),g.d,g.m});
    } else {
        Grid g(x0,z,values,sums,1,steps,stride,seed,start);
        if (g.d!=1 || !a.size() || !b.size() || method<0 || method>2 ||
            !(dt>0.) || !std::isfinite(dt))
            throw py::value_error("invalid polynomial equation");
        simulate(g,Polynomial{a.data(),b.data(),a.size(),b.size(),dt,std::sqrt(dt),method});
    }
}
} // namespace

void bind_sde(py::module_& m) {
    m.def("sde_block", &integrate, py::arg("x0"), py::arg("noise"),
          py::arg("values").noconvert(), py::arg("scatter").noconvert(),
          py::arg("steps"), py::arg("stride"), py::arg("seed"), py::arg("start"),
          py::arg("a"), py::arg("b"), py::arg("shift"), py::arg("dt"), py::arg("method"));
}
